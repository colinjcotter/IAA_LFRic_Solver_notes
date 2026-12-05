"""Test the LFRic residual, its preconditioner and its convergence.

Run with pytest from the directory containing this file.
"""

import math
import subprocess
import sys
from pathlib import Path

import pytest
import ufl
from firedrake import *
from irksome import RadauIIA
from ufl.algorithms.map_integrands import map_integrand_dags
from ufl.corealg.multifunction import MultiFunction

from lfric_irksome import (
    AtmosphereParameters,
    EnergyNormConvergence,
    ReferenceScales,
    hydrostatic_background,
    hydrostatic_profile,
    lfric_boundary_conditions,
    lfric_forms,
    lfric_schur_solver_parameters,
    lfric_solver_parameters,
    lfric_space,
    lfric_stepper,
    set_initial_condition,
)


class DropTimeDerivatives(MultiFunction):
    """UFL transformer that replaces every Irksome time derivative with zero."""

    expr = MultiFunction.reuse_if_untouched

    def time_derivative(self, o, *operands):
        return ufl.zero(o.ufl_shape)


def drop_time_derivatives(form):
    return map_integrand_dags(DropTimeDerivatives(), form)


@pytest.mark.parametrize("geometry", ["cartesian", "sphere"])
@pytest.mark.parametrize("nondimensional", [False, True])
@pytest.mark.parametrize("buoyancy_frequency", [0.0, 0.01])
def test_preconditioner_is_jacobian_at_rest(geometry, nondimensional, buoyancy_frequency):
    """The Jacobian of Jp equals the Jacobian of F at the hydrostatic background.

    The time derivative terms are identical in both forms, so they are dropped.
    """
    parameters = AtmosphereParameters()
    domain_size = 1000.0 if geometry == "cartesian" else 6.37122e6
    scales = ReferenceScales.dimensionless(parameters, domain_size) if nondimensional else ReferenceScales(parameters)
    length = float(scales.length)
    depth = 1500.0 / length
    layers = 3

    if geometry == "cartesian":
        width = domain_size / length
        base = PeriodicRectangleMesh(3, 3, width, width, quadrilateral=True)
        mesh = ExtrudedMesh(base, layers, layer_height=depth / layers)
        height = SpatialCoordinate(mesh)[2]
    else:
        radius = domain_size / length
        base = CubedSphereMesh(radius, refinement_level=0)
        mesh = ExtrudedMesh(base, layers, layer_height=depth / layers, extrusion_type="radial")
        x = SpatialCoordinate(mesh)
        height = Function(FunctionSpace(mesh, "CG", 1)).interpolate(sqrt(inner(x, x)) - radius)

    space = lfric_space(mesh)
    background = hydrostatic_background(space, height, scales, buoyancy_frequency)
    state = Function(space)
    _, rho, theta, exner = state.subfunctions
    rho.assign(background[0])
    theta.assign(background[1])
    exner.assign(background[2])

    rotation = (0.0, 0.0, 7.292e-5)
    F, Jp = lfric_forms(state, background, scales, rotation)
    trial = TrialFunction(space)
    J_F = assemble(derivative(drop_time_derivatives(F), state, trial)).petscmat
    J_Jp = assemble(derivative(drop_time_derivatives(Jp), state, trial)).petscmat

    difference = J_F.copy()
    difference.axpy(-1.0, J_Jp)
    assert difference.norm() <= 1e-12 * J_F.norm()


# Physical parameters of the manufactured solution in SI units.
MMS_WIDTH = 10000.0
MMS_BUOYANCY_FREQUENCY = 0.01
MMS_ROTATION = (0.0, 5e-3, 1e-2)
MMS_PERIOD = 20.0
MMS_FINAL_TIME = 2.5


def manufactured_solution(x, t, scales):
    """Return a smooth solution of the forced equations in units of `scales`.

    The fields are periodic in x, independent of y, and have zero vertical
    velocity at the top and bottom of a cube of side `MMS_WIDTH`. The
    perturbations from a hydrostatic background vary in time as cos(omega t),
    and the Exner pressure satisfies the equation of state exactly.

    Returns
    -------
    tuple
        The exact (u, rho, theta, exner), the time derivatives of u, rho and
        theta, and the analytic background potential temperature and Exner pressure.
    """
    side = MMS_WIDTH / scales.length
    X = 2 * pi * x[0] / side
    Z = pi * x[2] / side
    omega = 2 * pi * scales.time / MMS_PERIOD
    a = cos(omega * t)
    da = -omega * sin(omega * t)

    theta_b, exner_b = hydrostatic_profile(x[2], scales, MMS_BUOYANCY_FREQUENCY)
    gas_constant = scales.scaled_gas_constant
    exponent = scales.parameters.exner_exponent
    rho_b = exner_b**exponent / (gas_constant * theta_b)

    speed = 20.0 / scales.speed
    u_shape = speed * as_vector([cos(X) * cos(Z), 0.5 * sin(X) * cos(Z), sin(X) * sin(Z)])
    theta_shape = 3.0 / scales.temperature * cos(X) * sin(Z)
    rho_shape = 0.02 * rho_b * sin(X) * cos(Z)

    u = 0.5 * speed * as_vector([1, 0, 0]) + 0.5 * (1 + a) * u_shape
    rho = rho_b + a * rho_shape
    theta = theta_b + a * theta_shape
    exner = (gas_constant * rho * theta)**(1 / exponent)
    rates = (0.5 * da * u_shape, da * rho_shape, da * theta_shape)
    return (u, rho, theta, exner), rates, (theta_b, exner_b)


def manufactured_forcing(x, t, scales):
    """Return the sources that make :func:`manufactured_solution` exact.

    Each source is the strong form of the equation that `lfric_forms`
    discretizes. Gravity enters through the background pressure force.
    """
    (u, rho, theta, exner), (du, drho, dtheta), (theta_b, exner_b) = manufactured_solution(x, t, scales)
    coriolis = 2 * scales.time * as_vector(MMS_ROTATION)
    force_u = (
        du + cross(curl(u), u) + grad(0.5 * inner(u, u)) + cross(coriolis, u)
        + scales.scaled_cp * (theta * grad(exner) - theta_b * grad(exner_b))
    )
    force_rho = drho + div(rho * u)
    force_theta = dtheta + inner(u, grad(theta))
    return force_u, force_rho, force_theta


def manufactured_errors(cells, nondimensional):
    """Advance the manufactured solution and return L2 errors in each field.

    Returns the error against the exact solution, the error against its L2
    projection onto the discrete space, and the numbers of Newton and
    linear iterations. The projection error removes the best approximation
    error, which hides mistakes in the dynamics.
    """
    parameters = AtmosphereParameters()
    scales = ReferenceScales.dimensionless(parameters, MMS_WIDTH) if nondimensional else ReferenceScales(parameters)
    side = MMS_WIDTH / float(scales.length)
    # The solution is independent of y, so only x and z are refined.
    base = PeriodicRectangleMesh(cells, 3, side, side, quadrilateral=True)
    mesh = ExtrudedMesh(base, cells, layer_height=side / cells)
    x = SpatialCoordinate(mesh)
    space = lfric_space(mesh)
    background = hydrostatic_background(space, x[2], scales, MMS_BUOYANCY_FREQUENCY)

    t = Constant(0.0)
    steps = cells // 2
    final_time = MMS_FINAL_TIME / float(scales.time)
    dt = Constant(final_time / steps)
    exact, _, _ = manufactured_solution(x, t, scales)
    state = Function(space)
    velocity, rho, theta, exner = state.subfunctions
    velocity.project(exact[0])
    rho.project(exact[1])
    theta.interpolate(exact[2])
    exner.project(exact[3])

    # Radau IIA with two stages is third order, so the spatial error dominates.
    F, Jp = lfric_forms(state, background, scales, MMS_ROTATION)
    force_u, force_rho, force_theta = manufactured_forcing(x, t, scales)
    v, q, w, _ = TestFunctions(space)
    F -= (inner(force_u, v) + inner(force_rho, q) + inner(force_theta, w)) * dx
    convergence_test = EnergyNormConvergence(space, background, scales, dt)
    stepper = lfric_stepper(
        state, F, Jp, t, dt, RadauIIA(2), lfric_boundary_conditions(space),
        lfric_solver_parameters, convergence_test,
    )
    for step in range(1, steps + 1):
        stepper.advance()
        t.assign(step * float(dt))

    quadrature = {"quadrature_degree": 6}
    total, projected = [], []
    for field, field_exact in zip(state.subfunctions, exact):
        best = Function(field.function_space()).project(field_exact, form_compiler_parameters=quadrature)
        total.append(math.sqrt(assemble(inner(field - field_exact, field - field_exact) * dx(degree=6))))
        projected.append(norm(field - best))
    _, newton_iterations, linear_iterations = stepper.solver_stats()
    return total, projected, (newton_iterations, linear_iterations)


@pytest.mark.parametrize("nondimensional", [False, True])
def test_manufactured_solution_convergence(nondimensional):
    """The forced nonlinear solution converges at the expected rates.

    The lowest-order spaces give first-order total errors. The centred
    fluxes on a uniform mesh make the error against the L2 projection
    second order.
    """
    levels = (4, 8, 16)
    errors = [manufactured_errors(cells, nondimensional)[:2] for cells in levels]
    (coarse_total, coarse_projected), (fine_total, fine_projected) = errors[-2:]
    names = ("velocity", "density", "potential temperature", "Exner pressure")
    for name, coarse, fine in zip(names, coarse_total, fine_total):
        assert math.log2(coarse / fine) > 0.9, f"{name}: total error rate"
    for name, coarse, fine in zip(names, coarse_projected, fine_projected):
        assert math.log2(coarse / fine) > 1.8, f"{name}: rate of the error against the projection"


def test_manufactured_solution_unit_invariance():
    """SI and dimensionless fields take the same Newton iterations and give the same errors.

    The Newton test uses the energy norm, so its decisions do not depend on
    the units of the fields. GMRES stops on the preconditioned residual,
    which is in units of the unknowns, so its iteration count may differ.
    """
    si_total, _, (si_newton, _) = manufactured_errors(4, nondimensional=False)
    nd_total, _, (nd_newton, _) = manufactured_errors(4, nondimensional=True)
    assert si_newton == nd_newton
    # Convert the dimensionless velocity, density and temperature errors to SI.
    parameters = AtmosphereParameters()
    scales = ReferenceScales.dimensionless(parameters, MMS_WIDTH)
    volume = float(scales.length)**3
    units = (float(scales.speed), float(scales.density), float(scales.temperature), 1.0)
    for si, nd, unit in zip(si_total, nd_total, units):
        assert si == pytest.approx(nd * unit * math.sqrt(volume), rel=1e-6)


@pytest.mark.parametrize("stages", [1, 2])
def test_schur_complement_preconditioner_gives_lu_solution(stages):
    """A step preconditioned by multigrid on the Helmholtz operator matches a step preconditioned by LU.

    The preconditioner changes only the Krylov iterations, so both
    steps solve the same stage equations to the Newton tolerance.
    """
    parameters = AtmosphereParameters()
    scales = ReferenceScales(parameters)
    width = 1000.0
    depth = 1500.0
    hierarchy = ExtrudedMeshHierarchy(
        MeshHierarchy(PeriodicRectangleMesh(2, 2, width, width, quadrilateral=True), 1),
        depth, base_layer=4, refinement_ratio=1,
    )
    mesh = hierarchy[-1]
    x = SpatialCoordinate(mesh)
    space = lfric_space(mesh)
    background = hydrostatic_background(space, x[2], scales, 0.01)
    distance = sqrt(((x[0] - width / 2)**2 + (x[1] - width / 2)**2) / (width / 4)**2
                    + ((x[2] - depth / 3) / (depth / 6))**2)
    rotation = (0.0, 0.0, 7.292e-5)
    dt = Constant(5.0)
    states = []
    for schur_complement in (True, False):
        t = Constant(0.0)
        state = Function(space)
        set_initial_condition(state, background, distance, scales, 1.0)
        F, Jp = lfric_forms(state, background, scales, rotation)
        solver_parameters = lfric_schur_solver_parameters(stages) if schur_complement else lfric_solver_parameters
        solver_parameters = {**solver_parameters, "snes_rtol": 1e-12}
        stepper = lfric_stepper(
            state, F, Jp, t, dt, RadauIIA(stages), lfric_boundary_conditions(space),
            solver_parameters, EnergyNormConvergence(space, background, scales, dt),
            schur_complement=schur_complement,
        )
        stepper.advance()
        states.append(state)

    schur, lu = states
    for field_schur, field_lu in zip(schur.subfunctions, lu.subfunctions):
        assert errornorm(field_lu, field_schur) <= 1e-8 * norm(field_lu)


def test_spherical_multigrid_step(tmp_path):
    script = Path(__file__).with_name("lfric_irksome.py").resolve()
    result = subprocess.run(
        [sys.executable, str(script), "-geometry", "sphere", "-refinement", "3", "-steps", "1",
         "-lfric_ksp_max_it", "50"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "t = 2 s" in result.stdout
