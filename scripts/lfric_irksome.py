"""Run the nonlinear dry compressible Euler equations with Irksome.

Advance the total fields (u, rho, theta, exner) from a warm bubble on a
hydrostatic background (rho*, theta*, exner*). Use the vector-invariant momentum
equation and weak equation of state of Melvin et al. (2019,
doi:10.1002/qj.3501, sections 2 and 4.4), with centred facet fluxes in a
semi-discrete finite element residual. A stiffly accurate Runge–Kutta
method enforces the nonlinear equation of state at the end of each step.
Irksome uses a frozen hydrostatic linearisation to precondition the stage
Jacobian, following the reference-state approximation in Maynard et al.
(2020, doi:10.1002/qj.3880, section 3.3).

With Firedrake and Irksome installed, run these commands from the directory
containing this script. The Cartesian case puts a warm perturbation in a
periodic channel. The spherical case puts it on a radially extruded cubed
sphere.

    python lfric_irksome.py -geometry cartesian -cells 6 -width 1000
    python lfric_irksome.py -geometry sphere -refinement 1 -radius 6371220

Both accept -layers, -height, -dt, -steps and -amplitude.
The background potential temperature has a constant buoyancy frequency
set by -brunt_vaisala in 1/s (default 0.01); 0 gives an isentropic background.
Add -nondimensional to solve for variables divided by reference scales:
the domain width or sphere radius for length, the background potential
temperature, the speed sqrt(cp * theta_background) and the density
reference_pressure / (gas_constant * theta_background). Inputs and printed
output stay in SI units. The solver balances the equation residuals using
the reference scales in either case.
Select -method radau (default), alexander or backward_euler.
For Radau IIA, -stages sets the number of stages (default 1).
Set -amplitude 0 for a state at rest. Set -rotation to a comma-separated
vector in rad/s. The physical options are -gravity, -cp, -gas_constant,
-reference_pressure and -theta_background. Add -pvd to write the
total fields to output/lfric_irksome.pvd, using the simulation's
mesh and field scales and recording time in seconds. Prefix solver
options with -lfric_, for example -lfric_ksp_monitor.
"""

from firedrake import *
from irksome import Alexander, BackwardEuler, Dt, RadauIIA, TimeStepper
from irksome.stage_value import StageValueTimeStepper
from irksome.tableaux.ButcherTableaux import ButcherTableau
from irksome.tools import IA
from ufl import Form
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

    Q = space.sub(1).collapse()
    T = space.sub(2).collapse()
    rho_b = Function(Q, name="background_density")
    theta_b = Function(T, name="background_potential_temperature")
    exner_b = Function(Q, name="background_exner")
    theta_b.interpolate(theta_expr / scales.temperature)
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
    reference_scales: ReferenceScales,
) -> tuple[Form, Form]:
    """Return the nonlinear residual and its frozen hydrostatic linearisation.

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
    reference_scales : ReferenceScales
        Characteristic scales used to weight the Runge–Kutta residuals.

    Returns
    -------
    tuple[ufl.Form, ufl.Form]
        The one-forms F and Jp passed to Irksome. Both include the equation
        of state as an algebraic constraint.
    """
    space = state.function_space()
    mesh = space.mesh()
    u, rho, theta, exner = split(state)
    # Scale the stage residuals to reference units. The H(div) test basis
    # carries an inverse area factor, and the algebraic row carries a timestep.
    length_ratio = float(scales.length / reference_scales.length)
    speed_ratio = float(scales.speed / reference_scales.speed)
    density_ratio = float(scales.density / reference_scales.density)
    temperature_ratio = float(scales.temperature / reference_scales.temperature)
    weights = (
        length_ratio * speed_ratio,
        length_ratio**3 * density_ratio,
        length_ratio**3 * temperature_ratio,
        length_ratio**4 / speed_ratio,
    )
    v, q, w, sigma = (Constant(weight) * test for weight, test in zip(weights, TestFunctions(space)))
    rho_b, theta_b, exner_b = background
    normal = FacetNormal(mesh)
    dS_vh = dS_v + dS_h
    cp = scales.scaled_cp
    # 2 Omega in units of the inverse time scale.
    coriolis_vector = 2 * scales.time * as_vector(rotation)

    time_and_rotation = (
        inner(Dt(u), v)
        + inner(Dt(rho), q)
        + inner(Dt(theta), w)
        + inner(cross(coriolis_vector, u), v)
    ) * dx

    def pressure_gradient(temperature, pressure):
        # The facet term vanishes across layer interfaces where theta is continuous.
        return cp * (
            -inner(pressure, div(temperature * v)) * dx
            + inner(avg(pressure), jump(temperature * v, normal)) * dS_v
        )

    def density_transport(density):
        return (
            -inner(density * u, grad(q)) * dx
            + inner(avg(density) * avg(u), jump(q, normal)) * dS_vh
        )

    def temperature_transport(temperature):
        return (
            -inner(temperature, div(w * u)) * dx
            + inner(avg(temperature), jump(w * u, normal)) * dS_vh
        )

    # Use the cell curl with its centred tangential jump correction for
    # vorticity, and integrate the kinetic energy gradient by parts.
    circulation_test = cross(u, v)
    velocity_advection = (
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
        time_and_rotation
        + pressure_gradient(theta, exner)
        - pressure_gradient(theta_b, exner_b)
        + density_transport(rho)
        + temperature_transport(theta)
        + velocity_advection
        + F_eos
    )
    # Irksome differentiates this form with respect to the stage unknowns.
    # The resulting operator uses the fixed hydrostatic coefficients.
    Jp = (
        time_and_rotation
        + pressure_gradient(theta_b, exner)
        + pressure_gradient(theta, exner_b)
        + density_transport(rho_b)
        + temperature_transport(theta_b)
        + Jp_eos
    )
    return F, Jp


def lfric_stepper(
    state: Function,
    background: tuple[Function, Function, Function],
    scales: ReferenceScales,
    rotation: tuple[float, float, float],
    t: Constant,
    dt: Constant,
    tableau: ButcherTableau,
    reference_scales: ReferenceScales,
) -> StageValueTimeStepper:
    """Create a Runge–Kutta stepper with impermeable upper and lower boundaries.

    Parameters
    ----------
    state : firedrake.Function
        Initial total fields to update in place, in units of `scales`.
    background : tuple[firedrake.Function, firedrake.Function, firedrake.Function]
        Background density, potential temperature and Exner pressure.
    scales : ReferenceScales
        Reference scales and the physical constants for the dry atmosphere.
    rotation : tuple[float, float, float]
        Rotation vector in radians per second.
    t : firedrake.Constant
        Time at the start of a step, in units of the time scale.
    dt : firedrake.Constant
        Step size in units of the time scale.
    tableau : irksome.tableaux.ButcherTableaux.ButcherTableau
        Stiffly accurate Runge–Kutta tableau.
    reference_scales : ReferenceScales
        Characteristic scales used to weight the Runge–Kutta residuals.

    Returns
    -------
    irksome.stage_value.StageValueTimeStepper
        Stepper configured with PETSc options under the `lfric_` prefix.
    """
    if not tableau.is_stiffly_accurate:
        raise ValueError("The Runge–Kutta method must be stiffly accurate to enforce the endpoint constraints.")
    V = state.function_space().sub(0)
    bcs = [DirichletBC(V, 0, lid) for lid in ("bottom", "top")]
    # The polynomial terms are at most quadratic in the state. Allow extra
    # quadrature for the non-affine spherical cells and the Exner power law.
    degree = V.ufl_element().embedded_superdegree
    max_quadrature_degree = 3 * degree + 3
    F, Jp = lfric_forms(state, background, scales, rotation, reference_scales)
    solver_parameters = {
        "mat_type": "matfree",
        "pmat_type": "aij",
        "snes_type": "newtonls",
        # Accept roundoff in the reference-scaled residual at equilibrium.
        "snes_atol": 1e-16,
        "snes_converged_reason": None,
        # The fixed background and timestep allow one factorization per run.
        "snes_lag_preconditioner": -2,
        "snes_lag_preconditioner_persists": True,
        "ksp_type": "gmres",
        "ksp_converged_reason": None,
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    # Stage values with IA coupling keep the nonlinear spatial terms local to
    # each stage. Stiff accuracy carries the last stage's constraints to the endpoint.
    return TimeStepper(
        F, tableau, t, dt, state, stage_type="value", splitting=IA, bcs=bcs, Jp=Jp,
        options_prefix="lfric_", solver_parameters=solver_parameters,
        form_compiler_parameters={"max_quadrature_degree": max_quadrature_degree},
    )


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
    reference_scales = ReferenceScales.dimensionless(parameters, domain_size)
    if options.getBool("nondimensional", False):
        scales = reference_scales
    else:
        scales = ReferenceScales(parameters)
    length_scale = float(scales.length)
    scaled_depth = depth / length_scale

    if geometry == "cartesian":
        cells = options.getInt("cells", 6)
        width = domain_size / length_scale
        base = PeriodicRectangleMesh(cells, cells, width, width, quadrilateral=True)
        mesh = ExtrudedMesh(base, layers, layer_height=scaled_depth / layers)
        coordinates = SpatialCoordinate(mesh)
        height = coordinates[2]
        horizontal_distance_sq = (
            (coordinates[0] - width / 2)**2 + (coordinates[1] - width / 2)**2
        ) / (width / 4)**2
    else:
        refinement = options.getInt("refinement", 1)
        radius = domain_size / length_scale
        base = CubedSphereMesh(radius, refinement_level=refinement)
        mesh = ExtrudedMesh(base, layers, layer_height=scaled_depth / layers, extrusion_type="radial")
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
    stepper = lfric_stepper(state, background, scales, rotation, t, dt, tableau, reference_scales)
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
