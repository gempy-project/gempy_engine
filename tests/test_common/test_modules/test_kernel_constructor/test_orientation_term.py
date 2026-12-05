"""The orientation-orientation term h_u h_v (C'' - C'/r) / r^2 of the gradient covariance.

Every kernel used to divide by r^2 + 1e-5. That is harmless for the cubic, whose term vanishes
at r = 0, but it breaks kernels that are smooth at the origin: Matern 5/2 and the exponential
(which consumes d^2, so it divided by d^4 + 1e-5) gave negative eigenvalues with close orientations.
"""
import numpy as np
import pytest

from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.core.data import InterpolationOptions, Orientations, SurfacePoints, TensorsStructure
from gempy_engine.core.data.internal_structs import SolverInput
from gempy_engine.core.data.kernel_classes.kernel_functions import AvailableKernelFunctions, cubic_orientation_denominator
from gempy_engine.modules.data_preprocess._input_preparation import orientations_preprocess, surface_points_preprocess
from gempy_engine.modules.kernel_constructor._covariance_assembler import _get_cov_grad
from gempy_engine.modules.kernel_constructor._kernels_assembler import _compute_all_distance_matrices, _compute_all_kernel_terms
from gempy_engine.modules.kernel_constructor._vectors_preparation import cov_vectors_preparation
from gempy_engine.modules.kernel_constructor.kernel_constructor_interface import yield_covariance
from tests.fixtures.simple_models import simple_model_2_factory

SMOOTH_KERNELS = [AvailableKernelFunctions.exponential, AvailableKernelFunctions.matern_5_2]


@pytest.fixture
def float64_numpy(restore_backend):
    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=False, dtype='float64')


def _dense_orientations_model(seed=0, n=40, offsets=(1e-2, 3e-3, 1e-3, 1e-4)):
    """Many orientations, twelve of them within 1e-2 to 1e-4 of another one."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.8, size=(n, 3))
    near = [base[i] + offset * rng.normal(size=3) / np.sqrt(3) for i, offset in enumerate(offsets * 3)]
    positions = np.vstack([base] + near)
    gradients = np.column_stack((0.3 * np.sin(3 * positions[:, 0]), 0.2 * positions[:, 1], np.ones(len(positions))))
    gradients /= np.linalg.norm(gradients, axis=1, keepdims=True)
    xy = rng.uniform(0.25, 0.75, size=(12, 2))
    sp = np.vstack((np.column_stack((xy[:6], np.full(6, 0.4))), np.column_stack((xy[6:], np.full(6, 0.6)))))
    surface_points = surface_points_preprocess(SurfacePoints(sp, 1e-8), TensorsStructure(np.array([6, 6])))
    orientations = orientations_preprocess(Orientations(positions, gradients, 0.0))
    return SolverInput(surface_points, orientations, None, None)


def _drift_free_eigenvalues(kernel, range_, seed=0):
    """Eigenvalues of the covariance restricted to the null space of the drift block."""
    options = InterpolationOptions.from_args(range_, range_ ** 2 / 14, 1, number_dimensions=3, kernel_function=kernel)
    cov = np.asarray(yield_covariance(_dense_orientations_model(seed), options.kernel_options), dtype=np.float64)
    n_drift = options.kernel_options.n_uni_eq
    assert np.all(cov[-n_drift:, -n_drift:] == 0)
    k, u = cov[:-n_drift, :-n_drift], cov[:-n_drift, -n_drift:]
    q, _ = np.linalg.qr(u, mode='complete')
    z = q[:, n_drift:]  # orthonormal basis of the drift-free space
    return np.linalg.eigvalsh(z.T @ k @ z)


@pytest.mark.parametrize('seed', [0, 1])
@pytest.mark.parametrize('range_', [0.3, 0.6, 1.2])
@pytest.mark.parametrize('kernel', SMOOTH_KERNELS, ids=lambda k: k.name)
def test_dense_orientations_have_no_negative_drift_free_eigenvalue(float64_numpy, kernel, range_, seed):
    eigenvalues = _drift_free_eigenvalues(kernel, range_, seed)
    # The exponential sits at -2e-11 relative from rounding alone; the old term gave -1e-6 to -0.9.
    assert eigenvalues.min() > -1e-9 * eigenvalues.max()


@pytest.mark.parametrize('kernel', SMOOTH_KERNELS, ids=lambda k: k.name)
def test_old_denominator_gives_negative_drift_free_eigenvalues(float64_numpy, monkeypatch, kernel):
    """The cubic's r^2 + 1e-5 on a smooth kernel: the system above is no longer positive semidefinite."""
    monkeypatch.setattr(kernel.value, 'orientation_denominator', cubic_orientation_denominator)
    eigenvalues = _drift_free_eigenvalues(kernel, 0.6)
    assert eigenvalues.min() < -1e-7 * eigenvalues.max()


@pytest.mark.parametrize('kernel', SMOOTH_KERNELS, ids=lambda k: k.name)
def test_orientation_term_is_finite_at_zero_distance(float64_numpy, kernel):
    """(C'' - C'/r) / r^2 tends to a constant: 25 / (3 a^4) for Matern 5/2, 1 / a^4 for the exponential."""
    f = kernel.value
    a = 0.7
    d = np.array([0., 1e-8, 1e-6, 1e-4, 1e-3])
    r = d ** 2 if f.consume_sq_distance else np.sqrt(d ** 2 + 1e-10)  # as _compute_distances_generic
    term = (f.second_derivative(r, a) - f.derivative_div_r(r, a)) / f.orientation_denominator(r)
    limit = 1 / a ** 4 if f.consume_sq_distance else 25 / (3 * a ** 4)
    assert np.all(np.isfinite(term))
    # Bounded all the way to d = 0 (where the h_u h_v factor is 0 anyway). Below d ~ 1e-5 the
    # 1e-10 regularisation pulls the exponential's term towards 0, which is harmless for the same reason.
    assert np.all((term >= 0) & (term <= limit * (1 + 1e-9)))
    np.testing.assert_allclose(term[-2:], limit, rtol=2e-2)


def test_cubic_orientation_term_is_bit_identical_to_the_old_formula(float64_numpy):
    # Built here, after the switch to NumPy: the session fixture simple_model_2 holds torch tensors when the suite
    # runs on the PyTorch backend.
    surface_points, orientations, options, descriptor = simple_model_2_factory()
    kernel_options = options.kernel_options
    assert kernel_options.kernel_function is AvailableKernelFunctions.cubic
    cubic = kernel_options.kernel_function.value
    solver_input = SolverInput(surface_points_preprocess(surface_points, descriptor.tensors_structure),
                               orientations_preprocess(orientations), None, None)
    ki = cov_vectors_preparation(solver_input, kernel_options)
    dm = _compute_all_distance_matrices(ki.cartesian_selector, ki.ori_sp_matrices,
                                        square_distance=cubic.consume_sq_distance, is_gradient=False)
    k_a, k_p_ref, *_ = _compute_all_kernel_terms(kernel_options.range, cubic, dm.r_ref_ref, dm.r_ref_rest,
                                                 dm.r_rest_ref, dm.r_rest_rest)
    # Zero nugget: adding 0. leaves the bits alone, so only the term itself is compared.
    new = _get_cov_grad(dm, k_a, k_p_ref, cubic.orientation_denominator, np.zeros_like(ki.nugget_grad),
                        kernel_options.nugget_implementation)
    # The formula before the per-kernel denominator, verbatim.
    old = dm.hu * dm.hv / (dm.r_ref_ref ** 2 + 1e-5) * (- k_p_ref + k_a) - k_p_ref * dm.perp_matrix
    assert np.array_equal(new, old)
    r = np.concatenate(([0.], np.geomspace(1e-12, 10., 200)))
    assert np.array_equal(cubic.orientation_denominator(r), r ** 2 + 1e-5)
