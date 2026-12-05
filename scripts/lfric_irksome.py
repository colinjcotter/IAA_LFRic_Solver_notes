"""Run the nonlinear dry compressible Euler equations with Irksome.

Advance the total fields (u, rho, theta, exner) from a warm bubble on a
hydrostatic background (rho*, theta*, exner*). Use the vector-invariant momentum
equation and weak equation of state of Melvin et al. (2019,
doi:10.1002/qj.3501, sections 2 and 4.4), with centred facet fluxes in a
semi-discrete finite element residual. A stiffly accurate Runge–Kutta
method enforces the nonlinear equation of state at the end of each step.
Newton's method applies the exact stage Jacobian matrix-free. GMRES is
preconditioned by the Jacobian at the resting hydrostatic background, either
by a Schur complement factorization in which multigrid solves for the Exner
pressure, or by an LU factorization. Newton stops on the dual norm of the stage
residual in the background energy inner product, so the stopping test is the
same whatever units the fields are stored in. Maynard et al. (2020, doi:10.1002/qj.3880,
section 3.3) linearise about a resting reference state in the same way.
They differ in two ways. They use that operator as the Newton matrix itself
(a quasi-Newton method), and they update the reference state every time step.

With Firedrake and Irksome installed, run these commands from the directory
containing this script. The Cartesian case puts a warm perturbation in a
periodic channel. The spherical case puts it on a radially extruded cubed
sphere.

    python lfric_irksome.py -geometry cartesian -cells 6 -width 1000
    python lfric_irksome.py -geometry sphere -refinement 1 -radius 6371220

Both accept -layers, -height, -dt, -steps and -amplitude. -cells and
-refinement set the finest mesh, and -levels (default 1) sets how many times
multigrid coarsens it horizontally; the layers are not coarsened.
Select -preconditioner schur (default), which preconditions the Exner pressure
Schur complement by multigrid on the LFRic Helmholtz operator, or lu, which
factorizes the Jacobian at rest.
The background potential temperature has a constant buoyancy frequency
set by -brunt_vaisala in 1/s (default 0.01); 0 gives an isentropic background.
Add -nondimensional to solve for variables divided by reference scales:
the domain width or sphere radius for length, the background potential
temperature, the speed sqrt(cp * theta_background) and the density
reference_pressure / (gas_constant * theta_background). Inputs and printed
output stay in SI units.
Select -method radau (default), alexander or backward_euler.
For Radau IIA, -stages sets the number of stages (default 1).
Set -amplitude 0 for a state at rest. Set -rotation to a comma-separated
vector in rad/s. The physical options are -gravity, -cp, -gas_constant,
-reference_pressure and -theta_background. Add -pvd to write the
total fields to output/lfric_irksome.pvd, using the simulation's
mesh and field scales and recording time in seconds. Prefix solver
options with -lfric_, for example -lfric_ksp_monitor. The Newton
tolerance -lfric_snes_atol is relative to the background energy norm.
"""

import math
from functools import partial

import numpy
from firedrake import *
from irksome import Alexander, BackwardEuler, Dt, RadauIIA, TimeStepper
from irksome.stage_value import StageValueTimeStepper
from irksome.tableaux.ButcherTableaux import ButcherTableau
from irksome.tools import IA
from ufl import BaseForm, Form, ZeroBaseForm
from ufl import FunctionSpace as UFLFunctionSpace
from ufl.core.expr import Expr


class AtmosphereParameters:
    """Store the physical parameters as assignable Firedrake constants.

    Parameters
    ----------
    gravity : float
        Gravitational acceleration in metres per second squared.
    cp : float
        Specific heat at constant pressure in joules per kilogram per kelvin.
    gas_constant : float
        Specific gas constant for dry air in joules per kilogram per kelvin.
    reference_pressure : float
        Reference pressure in pascals.
    theta_background : float
        Background potential temperature in kelvin.
    """

    def __init__(
        self,
        gravity: float = 9.80665,
        cp: float = 1004.5,
        gas_constant: float = 287.0,
        reference_pressure: float = 1.0e5,
        theta_background: float = 300.0,
    ) -> None:
        self.gravity = Constant(gravity)
        self.cp = Constant(cp)
        self.gas_constant = Constant(gas_constant)
        self.reference_pressure = Constant(reference_pressure)
        self.theta_background = Constant(theta_background)

    @property
    def exner_exponent(self) -> Expr:
        """Return the ratio of isochoric heat capacity to the gas constant."""
        return (self.cp - self.gas_constant) / self.gas_constant


class ReferenceScales:
    """Store the reference scales of the prognostic variables and the mesh.

    Each scaled variable is its physical value divided by its scale. For
    example, the scaled velocity is the physical velocity divided by `speed`,
    and the mesh coordinates are physical positions divided by `length`. The
    default scales of one keep the equations in SI units. The Exner pressure
    has no scale because it is already dimensionless.

    Parameters
    ----------
    parameters : AtmosphereParameters
        Physical constants for the dry atmosphere.
    length : float
        Length scale in metres.
    temperature : float
        Potential temperature scale in kelvin.
    speed : float
        Velocity scale in metres per second.
    density : float
        Density scale in kilograms per cubic metre.
    """

    def __init__(
        self,
        parameters: AtmosphereParameters,
        length: float = 1.0,
        temperature: float = 1.0,
        speed: float = 1.0,
        density: float = 1.0,
    ) -> None:
        self.parameters = parameters
        self.length = Constant(length)
        self.temperature = Constant(temperature)
        self.speed = Constant(speed)
        self.density = Constant(density)

    @classmethod
    def dimensionless(cls, parameters: AtmosphereParameters, length: float) -> "ReferenceScales":
        """Return scales that make the equations dimensionless.

        The temperature scale is the background potential temperature
        :math:`\\theta_0`. The speed scale :math:`\\sqrt{c_p \\theta_0}`
        makes the scaled :math:`c_p` one. The density scale
        :math:`p_0 / (R \\theta_0)` makes the scaled :math:`R`
        one.

        Parameters
        ----------
        parameters : AtmosphereParameters
            Physical constants for the dry atmosphere.
        length : float
            Length scale in metres, for example the domain width or the sphere radius.

        Returns
        -------
        ReferenceScales
            Scales from the current values of the physical constants.
        """
        temperature = float(parameters.theta_background)
        speed = float(sqrt(parameters.cp * temperature))
        density = float(parameters.reference_pressure / (parameters.gas_constant * temperature))
        return cls(parameters, length, temperature, speed, density)

    @property
    def time(self) -> Expr:
        """Return the time scale in seconds, which is the length scale divided by the speed scale."""
        return self.length / self.speed

    @property
    def scaled_cp(self) -> Expr:
        """Return the specific heat :math:`c_p` in scaled units, :math:`c_p \\Theta / U^2`.

        Here :math:`\\Theta` is the temperature scale and :math:`U` is the
        speed scale. It multiplies the pressure gradient and is one when the
        equations are dimensionless.
        """
        return self.parameters.cp * self.temperature / self.speed**2

    @property
    def scaled_gas_constant(self) -> Expr:
        """Return the gas constant :math:`R` in scaled units, :math:`R \\rho_s \\Theta / p_0`.

        It multiplies the equation of state and is one when the equations are dimensionless.

        Here :math:`R` is the gas constant, :math:`\\rho_s` is the density
        scale, :math:`\\Theta` is the temperature scale and :math:`p_0` is the
        reference pressure.
        """
        parameters = self.parameters
        return parameters.gas_constant * self.density * self.temperature / parameters.reference_pressure


def lfric_space(mesh: MeshGeometry) -> UFLFunctionSpace:
    """Create the mixed space on a mesh with extruded quadrilateral columns.

    Parameters
    ----------
    mesh : firedrake.mesh.MeshGeometry
        Horizontally periodic Cartesian mesh or closed spherical shell.

    Returns
    -------
    ufl.FunctionSpace
        Product space V * Q * T * Q for velocity, density, potential
        temperature and Exner pressure.
    """
    V = FunctionSpace(mesh, "NCF", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    T = FunctionSpace(mesh, "DG", 0, vfamily="CG", vdegree=1)
    return V * Q * T * Q


def hydrostatic_profile(
    height: Expr,
    scales: ReferenceScales,
    buoyancy_frequency: float,
) -> tuple[Expr, Expr]:
    """Return the potential temperature and Exner pressure of a resting hydrostatic state.

    The state has constant buoyancy frequency and satisfies
    :math:`c_p \\theta \\partial_z \\Pi = -g` exactly.

    Parameters
    ----------
    height : ufl.core.expr.Expr
        Height above the lower boundary in units of the length scale.
    scales : ReferenceScales
        Reference scales and the physical constants for the dry atmosphere.
    buoyancy_frequency : float
        Brunt–Väisälä frequency in 1/s. Zero gives an isentropic profile.

    Returns
    -------
    tuple[ufl.core.expr.Expr, ufl.core.expr.Expr]
        Potential temperature in units of `scales` and the Exner pressure.
    """
    parameters = scales.parameters
    gravity = parameters.gravity
    cp = parameters.cp
    theta_surface = parameters.theta_background
    z = height * scales.length
    if buoyancy_frequency > 0:
        n_sq = Constant(buoyancy_frequency**2)
        theta_expr = theta_surface * exp(n_sq * z / gravity)
        exner_expr = 1 + gravity**2 / (cp * theta_surface * n_sq) * (exp(-n_sq * z / gravity) - 1)
    else:
        theta_expr = theta_surface
        exner_expr = 1 - gravity * z / (cp * theta_surface)
    return theta_expr / scales.temperature, exner_expr


def hydrostatic_background(
    space: UFLFunctionSpace,
    height: Expr,
    scales: ReferenceScales,
    buoyancy_frequency: float,
) -> tuple[Function, Function, Function]:
    """Return a resting hydrostatic background with constant buoyancy frequency.

    Parameters
    ----------
    space : ufl.FunctionSpace
        Space returned by :func:`lfric_space`.
    height : ufl.core.expr.Expr
        Height above the lower boundary in units of the length scale.
    scales : ReferenceScales
        Reference scales and the physical constants for the dry atmosphere.
    buoyancy_frequency : float
        Brunt–Väisälä frequency in 1/s. Zero gives an isentropic background.

    Returns
    -------
    tuple[firedrake.Function, firedrake.Function, firedrake.Function]
        Background density, potential temperature and Exner pressure, in units of `scales`.
    """
    parameters = scales.parameters
    theta_expr, exner_expr = hydrostatic_profile(height, scales, buoyancy_frequency)
    Q = space.sub(1).collapse()
    T = space.sub(2).collapse()
    rho_b = Function(Q, name="background_density")
    theta_b = Function(T, name="background_potential_temperature")
    exner_b = Function(Q, name="background_exner")
    theta_b.interpolate(theta_expr)
    exner_b.interpolate(exner_expr)
    # The cell mean of theta makes the background satisfy the weak equation of state.
    theta_mean = project(theta_b, Q)
    rho_b.interpolate(exner_b**parameters.exner_exponent / (scales.scaled_gas_constant * theta_mean))
    return rho_b, theta_b, exner_b


def lfric_forms(
    state: Function,
    background: tuple[Function, Function, Function],
    scales: ReferenceScales,
    rotation: tuple[float, float, float],
) -> tuple[Form, Form]:
    """Return the nonlinear residual and a form for its preconditioner.

    The second form `Jp` is affine in the state. Its Jacobian equals the
    Jacobian of `F` at the resting hydrostatic background
    (0, rho_b, theta_b, exner_b). Only that Jacobian is used, so the value of
    `Jp` itself is meaningless: it does not vanish at the background.
    Linearising about zero velocity removes the velocity advection and the
    transport of density and potential temperature perturbations.

    Parameters
    ----------
    state : firedrake.Function
        Total fields on the space returned by :func:`lfric_space`, in units of `scales`.
    background : tuple[firedrake.Function, firedrake.Function, firedrake.Function]
        Background density, potential temperature and Exner pressure from
        :func:`hydrostatic_background`.
    scales : ReferenceScales
        Reference scales and the physical constants for the dry atmosphere.
    rotation : tuple[float, float, float]
        Rotation vector in radians per second.

    Returns
    -------
    tuple[ufl.Form, ufl.Form]
        The one-forms F and Jp passed to Irksome. Both include the equation
        of state as an algebraic constraint. Irksome differentiates the
        stage form of Jp to assemble the preconditioning matrix. Each
        equation is tested with the plain test functions of `space`, so a
        source term is added to F as an ordinary one-form.
    """
    space = state.function_space()
    mesh = space.mesh()
    u, rho, theta, exner = split(state)
    v, q, w, sigma = TestFunctions(space)
    rho_b, theta_b, exner_b = background
    normal = FacetNormal(mesh)
    dS_vh = dS_v + dS_h
    cp = scales.scaled_cp
    # 2 Omega in units of the inverse time scale.
    coriolis_vector = 2 * scales.time * as_vector(rotation)

    F_time = (inner(Dt(u), v) + inner(Dt(rho), q) + inner(Dt(theta), w)) * dx
    # use dx(mesh) to avoid 0*dx
    F_coriolis = inner(cross(coriolis_vector, u), v) * dx(domain=mesh)

    def F_pressure(temperature, pressure):
        # The facet term vanishes across layer interfaces where theta is continuous.
        return cp * (
            -inner(pressure, div(temperature * v)) * dx
            + inner(avg(pressure), jump(temperature * v, normal)) * dS_v
        )

    def F_continuity(density):
        return (
            -inner(density * u, grad(q)) * dx
            + inner(avg(density) * avg(u), jump(q, normal)) * dS_vh
        )

    def F_theta_advection(temperature):
        return (
            -inner(temperature, div(w * u)) * dx
            + inner(avg(temperature), jump(w * u, normal)) * dS_vh
        )

    # Use the cell curl with its centred tangential jump correction for
    # vorticity, and integrate the kinetic energy gradient by parts.
    circulation_test = cross(u, v)
    F_momentum_advection = (
        (inner(curl(u), circulation_test) - 0.5 * inner(u, u) * div(v)) * dx
        - inner(cross(normal('+'), jump(u)), avg(circulation_test)) * dS_vh
    )

    # Use the weak equation of state Pi**a = (R/p0) rho theta. Subtract
    # the reference equation and scale by Pi_b**a, which is cellwise constant.
    exponent = scales.parameters.exner_exponent
    exner_power_b = exner_b**exponent
    eos_weight = scales.scaled_gas_constant / exner_power_b
    F_eos = inner(
        (exner**exponent - exner_power_b) / exner_power_b
        - eos_weight * (rho * theta - rho_b * theta_b),
        sigma,
    ) * dx
    Jp_eos = inner(
        exponent * exner / exner_b - eos_weight * (rho_b * theta + rho * theta_b),
        sigma,
    ) * dx

    # Subtract the discrete background pressure force to balance gravity
    # exactly at the hydrostatic equilibrium.
    F = (
        F_time
        + F_coriolis
        + F_pressure(theta, exner)
        - F_pressure(theta_b, exner_b)
        + F_continuity(rho)
        + F_theta_advection(theta)
        + F_momentum_advection
        + F_eos
    )
    # Each term is the derivative of the matching term of F at the background,
    # written as an affine form. Its Jacobian does not depend on the state.
    Jp = (
        F_time
        + F_coriolis
        + F_pressure(theta_b, exner)
        + F_pressure(theta, exner_b)
        + F_continuity(rho_b)
        + F_theta_advection(theta_b)
        + Jp_eos
    )
    return F, Jp


class EnergyNormConvergence:
    """SNES convergence test on the energy dual norm of the Runge–Kutta stage residual.

    The stage residual of each field is weighted by the background energy
    density per unit squared change in that field:

    - velocity: rho_b, from the kinetic energy;
    - density: c_s**2 / rho_b, from the acoustic energy;
    - potential temperature: rho_b * cp * exner_b / theta_b, from the
      thermal energy at fixed pressure;
    - equation of state: gamma * p_b / dt**2. A residual r of the equation of
      state is a pressure mismatch gamma * p_b * r, and its stage row
      carries a factor dt.

    Here p_b = kappa * cp * rho_b * exner_b * theta_b is the background
    pressure and c_s**2 = gamma * p_b / rho_b. The dual norm replaces each
    mass matrix by its diagonal, which is spectrally equivalent to it
    independently of the mesh size, so ``||R||**2 = sum_i w_i R_i**2 / m_i**2``,
    where w_i and m_i are the diagonals of the weighted and unweighted mass
    matrices. The norm is in
    units of the square root of energy, so its relative decrease does not
    depend on the units of the fields.

    Newton converges when the norm falls below ``snes_rtol`` times its
    initial value, or below ``snes_atol`` times the square root of the
    background energy ``gamma * p_b`` integrated over the domain.

    The stage residual holds each stage's fields in the order of `space`, so
    the weights of the stage residual repeat the weights of `space` once per stage.

    Parameters
    ----------
    space : ufl.FunctionSpace
        Space returned by :func:`lfric_space`.
    background : tuple[firedrake.Function, firedrake.Function, firedrake.Function]
        Background density, potential temperature and Exner pressure.
    scales : ReferenceScales
        Units of the fields and the physical constants for the dry atmosphere.
    dt : firedrake.Constant
        Step size in units of the time scale. The weights use its value at construction.
    """

    def __init__(
        self,
        space: UFLFunctionSpace,
        background: tuple[Function, Function, Function],
        scales: ReferenceScales,
        dt: Constant,
    ) -> None:
        rho_b, theta_b, exner_b = background
        exponent = scales.parameters.exner_exponent
        kappa = 1 / (1 + exponent)
        gamma = (1 + exponent) / exponent
        cp = scales.scaled_cp
        pressure_b = kappa * cp * rho_b * exner_b * theta_b
        weights = (
            rho_b,
            gamma * pressure_b / rho_b**2,
            rho_b * cp * exner_b / theta_b,
            gamma * pressure_b / dt**2,
        )
        trials = TrialFunctions(space)
        tests = TestFunctions(space)
        mass = assemble(sum(inner(u, v) for u, v in zip(trials, tests)) * dx, diagonal=True)
        weighted_mass = assemble(
            sum(weight * inner(u, v) for weight, u, v in zip(weights, trials, tests)) * dx,
            diagonal=True,
        )
        field_weight = Function(space)
        for target, m, mw in zip(field_weight.subfunctions, mass.subfunctions, weighted_mass.subfunctions):
            target.dat.data_wo[...] = mw.dat.data_ro / m.dat.data_ro**2
        with field_weight.dat.vec_ro as vec:
            self.field_weight = vec.array_r.copy()
        self.weight = None
        self.reference = math.sqrt(assemble(gamma * pressure_b * dx))
        self.initial = None

    def norm(self, residual: PETSc.Vec) -> float:
        """Return the energy dual norm of a stage residual vector."""
        if self.weight is None:
            num_stages, remainder = divmod(residual.getLocalSize(), self.field_weight.size)
            assert remainder == 0, "The residual does not hold whole stages of the space."
            self.weight = residual.duplicate()
            self.weight.setArray(numpy.tile(self.field_weight, num_stages))
        squared = residual.copy()
        squared.pointwiseMult(residual, residual)
        return math.sqrt(squared.dot(self.weight))

    def __call__(self, snes: PETSc.SNES, iteration: int, norms: tuple[float, float, float]) -> int:
        reasons = PETSc.SNES.ConvergedReason
        energy = self.norm(snes.getFunction()[0])
        if not math.isfinite(energy):
            return reasons.DIVERGED_FNORM_NAN
        rtol, atol, _, _ = snes.getTolerances()
        if iteration == 0:
            self.initial = energy
        if energy <= atol * self.reference:
            return reasons.CONVERGED_FNORM_ABS
        if iteration > 0 and energy <= rtol * self.initial:
            return reasons.CONVERGED_FNORM_RELATIVE
        return reasons.CONVERGED_ITERATING


def block(J: Form, rows: tuple[int, ...], columns: tuple[int, ...]) -> BaseForm:
    """Return the block of `J` in the fields `rows` and `columns`, on the whole stage space.

    Fields are numbered as in :func:`lfric_space`, so that field i of the
    stage space is field i % 4: 0 velocity, 1 density, 2 potential
    temperature and 3 Exner pressure. The block is zero outside these fields.
    """
    v, w = J.arguments()
    restricted = {
        a: as_vector([
            part[k] if i % 4 in fields else 0
            for i, part in enumerate(split(a)) for k in numpy.ndindex(part.ufl_shape)
        ])
        for a, fields in ((v, rows), (w, columns))
    }
    J_block = replace(J, restricted)
    return ZeroBaseForm(J.arguments()) if J_block.empty() else J_block


def lfric_schur_complement(J_stage: Form, bcs: list[DirichletBC]) -> BaseForm:
    """Return `J_stage` with the Helmholtz operator H of LFRic in its Exner pressure block.

    The fields are velocity u, T = (density, potential temperature) and
    Exner pressure P. The T block is lumped by row sums and the reduced
    velocity block is approximated by its diagonal. PCFIELDSPLIT
    with ``pc_fieldsplit_schur_precondition a11`` preconditions the Schur
    complement of P by H, and multigrid rediscretizes H on each level
    (Maynard et al. 2020, doi:10.1002/qj.3880, section 3.3).
    """
    u, T, P = (0,), (1, 2), (3,)
    J = {(X, Y): block(J_stage, X, Y) for X in (u, T, P) for Y in (u, T, P)}
    D = partial(DiagonalInverseMatrix, bcs=bcs, lumped=True)

    J1_uu = J[u, u] - J[u, T] @ D(J[T, T]) @ J[T, u]
    J1_uP = J[u, P] - J[u, T] @ D(J[T, T]) @ J[T, P]
    J1_Pu = J[P, u] - J[P, T] @ D(J[T, T]) @ J[T, u]
    J1_PP = J[P, P] - J[P, T] @ D(J[T, T]) @ J[T, P]
    # Use the true diagonal. On the thin spherical shell, horizontal-vertical
    # entries of the Piola metric can dominate the vertical velocity row sums
    # and make them negative. The sign of det J cancels in the mass matrix.
    H = J1_PP - J1_Pu @ DiagonalInverseMatrix(J1_uu, bcs=bcs) @ J1_uP
    return J_stage - J[P, P] + H


# Newton with the exact Jacobian applied matrix-free, preconditioned by an LU
# factorization of the Jacobian of Jp. The tolerances are for EnergyNormConvergence.
lfric_solver_parameters = {
    "mat_type": "matfree",
    "pmat_type": "aij",
    "snes_type": "newtonls",
    # Accept roundoff relative to the background energy at equilibrium.
    "snes_atol": 1e-14,
    "snes_converged_reason": None,
    # The Jacobian of Jp is constant at a fixed timestep, so factorize it once per run.
    "snes_lag_preconditioner": -2,
    "snes_lag_preconditioner_persists": True,
    "ksp_type": "gmres",
    "ksp_converged_reason": None,
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}


def lfric_schur_solver_parameters(num_stages: int) -> dict:
    """Return solver options that precondition the Exner pressure Schur complement by multigrid.

    Newton applies the exact stage Jacobian matrix-free. GMRES is
    preconditioned by a Schur complement factorization that splits the
    Exner pressure of every stage from the other fields. The preconditioning
    operator is from :func:`lfric_schur_complement`, so the Schur complement
    is preconditioned by the Helmholtz operator H. One multigrid V-cycle
    approximates the inverse of H. It uses H, rediscretized on the horizontally
    coarsened meshes, on every level, and smooths with vertical line
    relaxation: each patch is one column of cells. The other fields are
    preconditioned by an incomplete LU factorization of their block of the
    Jacobian at rest.

    Parameters
    ----------
    num_stages : int
        Number of Runge–Kutta stages.

    Returns
    -------
    dict
        PETSc options for the stage solver. The tolerances are for :class:`EnergyNormConvergence`.
    """
    fields = range(4 * num_stages)
    other = ",".join(str(i) for i in fields if i % 4 != 3)
    exner = ",".join(str(i) for i in fields if i % 4 == 3)
    return {
        "mat_type": "matfree",
        "pmat_type": "aij",
        "snes_type": "newtonls",
        "snes_atol": 1e-14,
        "snes_converged_reason": None,
        "snes_lag_preconditioner": -2,
        "snes_lag_preconditioner_persists": True,
        "ksp_type": "gmres",
        "ksp_converged_reason": None,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "full",
        "pc_fieldsplit_schur_precondition": "a11",
        "pc_fieldsplit_0_fields": other,
        "pc_fieldsplit_1_fields": exner,
        "fieldsplit_0": {
            "ksp_type": "preonly",
            "pc_type": "bjacobi",
            "sub_pc_type": "ilu",
        },
        "fieldsplit_1": {
            "ksp_type": "preonly",
            "pc_type": "mg",
            # Use H, not the Exner pressure block of the Jacobian, on every level.
            "pc_use_amat": False,
            "mg_levels": {
                "ksp_type": "chebyshev",
                "ksp_max_it": 2,
                "pc_type": "python",
                "pc_python_type": "firedrake.ASMLinesmoothPC",
                "pc_linesmooth_codims": "0",
            },
            "mg_coarse": {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            },
        },
    }


class CubedSphereTransferManager(TransferManager):
    """Transfer between adjacent levels using nested cubical shells."""

    def __init__(self, hierarchy):
        super().__init__()
        self.cube_meshes = {}
        for mesh in hierarchy:
            x = SpatialCoordinate(mesh)
            # At each vertex, the largest absolute component on the cube
            # equals the spherical radius of that layer. This puts fine and
            # coarse cells in the same shell between planar cube faces.
            max_component = max_value(max_value(abs(x[0]), abs(x[1])), abs(x[2]))
            coordinates = Function(mesh.coordinates.function_space())
            coordinates.interpolate(x * sqrt(inner(x, x)) / max_component)
            self.cube_meshes[mesh] = Mesh(coordinates)

    def _on_cube(self, field):
        space = field.function_space()
        if len(space) > 1:
            return field  # TransferManager recurses into mixed subfunctions.
        mesh = self.cube_meshes.get(space.mesh())
        if mesh is None:
            return field
        # The meshes share their topology and dof layout. Assembly and output
        # continue to use the original spherical coordinates.
        return Function(space.collapse().reconstruct(mesh=mesh), val=field.dat)

    def op(self, source, target, transfer_op):
        super().op(self._on_cube(source), self._on_cube(target), transfer_op)

    def restrict(self, source, target):
        super().restrict(self._on_cube(source), self._on_cube(target))


def lfric_stepper(
    state: Function,
    F: Form,
    Jp: Form,
    t: Constant,
    dt: Constant,
    tableau: ButcherTableau,
    bcs: list[DirichletBC],
    solver_parameters: dict,
    convergence_test: EnergyNormConvergence,
    schur_complement: bool = False,
) -> StageValueTimeStepper:
    """Create a stage-value Runge–Kutta stepper whose Newton solver stops on `convergence_test`.

    Parameters
    ----------
    state : firedrake.Function
        Initial fields to update in place.
    F : ufl.Form
        Semi-discrete residual, for example from :func:`lfric_forms` with any
        source terms added.
    Jp : ufl.Form
        Form whose Jacobian preconditions the stage Jacobian.
    t : firedrake.Constant
        Time at the start of a step.
    dt : firedrake.Constant
        Step size. Keep it fixed: the preconditioner and the stopping test
        use its initial value.
    tableau : irksome.tableaux.ButcherTableaux.ButcherTableau
        Stiffly accurate Runge–Kutta tableau.
    bcs : list[firedrake.DirichletBC]
        Boundary conditions on `state`.
    solver_parameters : dict
        PETSc options for the stage solver, for example :data:`lfric_solver_parameters`.
    convergence_test : EnergyNormConvergence
        SNES convergence test for Newton's method.
    schur_complement : bool
        Whether to precondition with :func:`lfric_schur_complement` of the
        stage Jacobian of `Jp`, for example with the options from
        :func:`lfric_schur_solver_parameters`.

    Returns
    -------
    irksome.stage_value.StageValueTimeStepper
        Stepper configured with PETSc options under the `lfric_` prefix.
    """
    if not tableau.is_stiffly_accurate:
        raise ValueError("The Runge–Kutta method must be stiffly accurate to enforce the endpoint constraints.")
    # The polynomial terms are at most quadratic in the state. Allow extra
    # quadrature for the non-affine spherical cells and the Exner power law.
    degree = state.function_space().sub(0).ufl_element().embedded_superdegree
    max_quadrature_degree = 3 * degree + 3
    # Stage values with IA coupling keep the nonlinear spatial terms local to
    # each stage. Stiff accuracy carries the last stage's constraints to the endpoint.
    stepper = TimeStepper(
        F, tableau, t, dt, state, stage_type="value", splitting=IA, bcs=bcs, Jp=Jp,
        options_prefix="lfric_", solver_parameters=solver_parameters,
        form_compiler_parameters={"max_quadrature_degree": max_quadrature_degree},
    )
    if schur_complement:
        # The Schur complement is formed from the stage Jacobian, which
        # Irksome builds, so the stage problem is solved with a new preconditioner.
        problem = stepper.problem
        stepper.problem = NonlinearVariationalProblem(
            problem.F, problem.u, bcs=problem.bcs, J=problem.J,
            Jp=lfric_schur_complement(problem.Jp, problem.bcs),
            form_compiler_parameters=problem.form_compiler_parameters,
        )
        stepper.solver = NonlinearVariationalSolver(
            stepper.problem, solver_parameters=solver_parameters, options_prefix="lfric_",
            appctx=stepper.appctx,
        )
    stepper.solver.snes.setConvergenceTest(convergence_test)
    return stepper


def lfric_boundary_conditions(space: UFLFunctionSpace) -> list[DirichletBC]:
    """Return impermeable conditions on the velocity at the lower and upper boundaries.

    Parameters
    ----------
    space : ufl.FunctionSpace
        Space returned by :func:`lfric_space`.

    Returns
    -------
    list[firedrake.DirichletBC]
        Zero normal velocity on the bottom and top of the extruded mesh.
    """
    return [DirichletBC(space.sub(0), 0, lid) for lid in ("bottom", "top")]


def set_initial_condition(
    state: Function,
    background: tuple[Function, Function, Function],
    distance: Expr,
    scales: ReferenceScales,
    amplitude: float,
) -> None:
    """Initialise total fields with a warm bubble at rest and hydrostatic Exner pressure.

    Parameters
    ----------
    state : firedrake.Function
        Total fields to initialise in units of `scales`.
    background : tuple[firedrake.Function, firedrake.Function, firedrake.Function]
        Background density, potential temperature and Exner pressure.
    distance : ufl.core.expr.Expr
        Distance from the perturbation centre in units of its radius.
    scales : ReferenceScales
        Reference scales and the physical constants for the dry atmosphere.
    amplitude : float
        Half the peak potential temperature perturbation in kelvin.
    """
    velocity, rho, theta, exner = state.subfunctions
    rho_b, theta_b, exner_b = background
    velocity.assign(0.0)
    exner.assign(exner_b)
    if amplitude == 0.0:
        rho.assign(rho_b)
        theta.assign(theta_b)
        return

    bubble = conditional(distance <= 1.0, amplitude * (1.0 + cos(pi * distance)), 0.0)
    theta.interpolate(theta_b + bubble / scales.temperature)

    # At fixed Exner pressure the weak equation of state determines the
    # cellwise density from the mean of the total potential temperature.
    theta_mean = project(theta, rho.function_space())
    rho.interpolate(exner_b**scales.parameters.exner_exponent / (scales.scaled_gas_constant * theta_mean))


def main() -> None:
    """Run the atmospheric example using options from the PETSc database."""
    options = PETSc.Options()
    geometry = options.getString("geometry", "cartesian")
    layers = options.getInt("layers", 8)
    depth = options.getReal("height", 1500.0)
    timestep = options.getReal("dt", 2.0)
    steps = options.getInt("steps", 5)
    method = options.getString("method", "radau")
    preconditioner = options.getString("preconditioner", "schur")
    amplitude = options.getReal("amplitude", 0.25)
    buoyancy_frequency = options.getReal("brunt_vaisala", 0.01)
    parameters = AtmosphereParameters()
    parameters.gravity.assign(options.getReal("gravity", float(parameters.gravity)))
    parameters.cp.assign(options.getReal("cp", float(parameters.cp)))
    parameters.gas_constant.assign(options.getReal("gas_constant", float(parameters.gas_constant)))
    parameters.reference_pressure.assign(options.getReal("reference_pressure", float(parameters.reference_pressure)))
    parameters.theta_background.assign(options.getReal("theta_background", float(parameters.theta_background)))
    rotation = tuple(options.getRealArray("rotation", (0.0, 0.0, 0.0)))

    if len(rotation) != 3:
        raise ValueError("Supply three comma-separated components for -rotation.")
    if buoyancy_frequency < 0:
        raise ValueError("The buoyancy frequency must be nonnegative.")
    gravity = float(parameters.gravity)
    cp_theta = float(parameters.cp) * float(parameters.theta_background)
    if buoyancy_frequency > 0:
        n_sq = buoyancy_frequency**2
        top_exner = 1 + gravity**2 / (cp_theta * n_sq) * (exp(-n_sq * depth / gravity) - 1)
    else:
        top_exner = 1 - gravity * depth / cp_theta
    if top_exner <= 0:
        raise ValueError("The hydrostatic Exner pressure must stay positive throughout the domain.")

    if method == "radau":
        tableau = RadauIIA(options.getInt("stages", 1))
    elif method == "alexander":
        tableau = Alexander()
    elif method == "backward_euler":
        tableau = BackwardEuler()
    else:
        raise ValueError(f"Unknown -method {method!r}. Choose radau, alexander or backward_euler.")

    if geometry == "cartesian":
        domain_size = options.getReal("width", 1000.0)
    elif geometry == "sphere":
        domain_size = options.getReal("radius", 6.37122e6)
    else:
        raise ValueError(f"Unknown -geometry {geometry!r}. Choose cartesian or sphere.")

    # The default scales of one keep the mesh and the state in SI units.
    if options.getBool("nondimensional", False):
        scales = ReferenceScales.dimensionless(parameters, domain_size)
    else:
        scales = ReferenceScales(parameters)
    length_scale = float(scales.length)
    scaled_depth = depth / length_scale

    # Multigrid coarsens the base mesh, and keeps the layers.
    levels = options.getInt("levels", 1)
    if levels < 0:
        raise ValueError("The number of multigrid levels must be nonnegative.")
    if geometry == "cartesian":
        cells = options.getInt("cells", 6)
        if cells % 2**levels:
            raise ValueError(f"-cells must be divisible by 2**levels = {2**levels}.")
        width = domain_size / length_scale
        base = PeriodicRectangleMesh(cells // 2**levels, cells // 2**levels, width, width, quadrilateral=True)
        hierarchy = ExtrudedMeshHierarchy(
            MeshHierarchy(base, levels), scaled_depth, base_layer=layers, refinement_ratio=1,
        )
        mesh = hierarchy[-1]
        coordinates = SpatialCoordinate(mesh)
        height = coordinates[2]
        horizontal_distance_sq = (
            (coordinates[0] - width / 2)**2 + (coordinates[1] - width / 2)**2
        ) / (width / 4)**2
    else:
        refinement = options.getInt("refinement", 1)
        if refinement < levels:
            raise ValueError("-refinement must be at least -levels.")
        radius = domain_size / length_scale
        base = CubedSphereMesh(radius, refinement_level=refinement - levels)
        hierarchy = ExtrudedMeshHierarchy(
            MeshHierarchy(base, levels), scaled_depth, base_layer=layers, refinement_ratio=1,
            extrusion_type="radial",
        )
        mesh = hierarchy[-1]
        coordinates = SpatialCoordinate(mesh)
        radial_distance = sqrt(inner(coordinates, coordinates))
        # Use layer heights at the vertices so the lower boundary is at zero height.
        height_space = FunctionSpace(mesh, "CG", 1)
        height = Function(height_space)
        height.interpolate(radial_distance - radius)
        # Centre the warm cap on the positive x axis with an angular radius of about 41 degrees.
        horizontal_distance_sq = 4 * (1 - coordinates[0] / radial_distance)

    distance = sqrt(horizontal_distance_sq + ((height - 7 * scaled_depth / 30) / (scaled_depth / 6))**2)
    space = lfric_space(mesh)
    background = hydrostatic_background(space, height, scales, buoyancy_frequency)
    state = Function(space)
    set_initial_condition(state, background, distance, scales, amplitude)
    time_scale = float(scales.time)
    speed_scale = float(scales.speed)
    t = Constant(0.0)
    dt = Constant(timestep / time_scale)
    F, Jp = lfric_forms(state, background, scales, rotation)
    convergence_test = EnergyNormConvergence(space, background, scales, dt)
    if preconditioner == "schur":
        solver_parameters = lfric_schur_solver_parameters(tableau.num_stages)
    elif preconditioner == "lu":
        solver_parameters = lfric_solver_parameters
    else:
        raise ValueError(f"Unknown -preconditioner {preconditioner!r}. Choose schur or lu.")
    stepper = lfric_stepper(
        state, F, Jp, t, dt, tableau, lfric_boundary_conditions(space),
        solver_parameters, convergence_test, schur_complement=preconditioner == "schur",
    )
    if geometry == "sphere" and preconditioner == "schur" and levels:
        stepper.solver.set_transfer_manager(CubedSphereTransferManager(hierarchy))
    fields = state.subfunctions
    u, rho = fields[:2]
    output = None
    if options.getBool("pvd", False):
        names = ("velocity", "density", "potential_temperature", "exner")
        for field, name in zip(fields, names):
            field.rename(name)
        output = VTKFile("output/lfric_irksome.pvd", comm=mesh.comm)
        output.write(*fields, time=0.0)
    volume = assemble(Constant(1.0) * dx(domain=mesh))
    initial_mass = assemble(rho * dx)
    PETSc.Sys.Print(
        f"{geometry} geometry, {layers} layers, {type(tableau).__name__} with {tableau.num_stages} stages, "
        f"time scale {time_scale:g} s",
        comm=mesh.comm,
    )
    for step in range(1, steps + 1):
        stepper.advance()
        time_seconds = step * timestep
        t.assign(time_seconds / time_scale)
        if output is not None:
            output.write(*fields, time=time_seconds)
        relative_mass_change = (assemble(rho * dx) - initial_mass) / initial_mass
        rms_speed = speed_scale * norm(u) / volume**0.5
        PETSc.Sys.Print(
            f"t = {time_seconds:g} s   RMS speed = {rms_speed:.6e} m/s   "
            f"relative mass change = {relative_mass_change:+.2e}",
            comm=mesh.comm,
        )


if __name__ == "__main__":
    main()
