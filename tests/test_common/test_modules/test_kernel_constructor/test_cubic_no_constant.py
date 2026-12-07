"""The cubic kernel is computed without its constant 1.

The constant cancels in every place the kernel value enters: the surface-point block of the
covariance takes k_rest_rest - k_rest_ref - k_ref_rest + k_ref_ref, and the scalar evaluation takes
k_rest_rest - k_ref_ref. The derivatives never see it. Dropping it keeps the values small near
r = 0, so float32 does not lose them to cancellation against 1.
"""
import numpy as np
import pytest

from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.core.data import InterpolationOptions, Orientations, SurfacePoints, TensorsStructure
from gempy_engine.core.data.internal_structs import SolverInput
from gempy_engine.core.data.kernel_classes.kernel_functions import AvailableKernelFunctions, cubic_function
from gempy_engine.core.data.options import KernelOptions
from gempy_engine.modules.data_preprocess._input_preparation import orientations_preprocess, surface_points_preprocess
from gempy_engine.modules.kernel_constructor.kernel_constructor_interface import yield_covariance, yield_evaluation_kernel


def _cubic_with_constant(r, a):
    """The formula as it was, with the constant."""
    a = float(a)
    return 1 - 7 * (r / a) ** 2 + 35 * r ** 3 / (4 * a ** 3) - 7 * r ** 5 / (2 * a ** 5) + 3 * r ** 7 / (4 * a ** 7)


@pytest.fixture
def float64_numpy(restore_backend):
    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=False, dtype='float64')


def _solver_input(seed=0):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.2, 0.8, size=(8, 3))
    gradients = np.column_stack((0.3 * np.sin(3 * positions[:, 0]), 0.2 * positions[:, 1], np.ones(len(positions))))
    gradients /= np.linalg.norm(gradients, axis=1, keepdims=True)
    xy = rng.uniform(0.25, 0.75, size=(12, 2))
    sp = np.vstack((np.column_stack((xy[:6], np.full(6, 0.4))), np.column_stack((xy[6:], np.full(6, 0.6)))))
    sp[:, 2] += 0.02 * rng.normal(size=12)
    grid = rng.uniform(0.0, 1.0, size=(50, 3))
    surface_points = surface_points_preprocess(SurfacePoints(sp, 1e-6), TensorsStructure(np.array([6, 6])))
    orientations = orientations_preprocess(Orientations(positions, gradients, 1e-2))
    return SolverInput(surface_points, orientations, xyz_to_interpolate=grid, fault_internal=None)


def test_cubic_function_drops_only_the_constant():
    a = 2.5
    r = np.concatenate(([0.], np.geomspace(1e-8, a, 400)))
    assert cubic_function(0., a) == 0.
    assert AvailableKernelFunctions.cubic.value.base_function is cubic_function
    np.testing.assert_allclose(cubic_function(r, a), _cubic_with_constant(r, a) - 1, rtol=0, atol=1e-15)


@pytest.mark.parametrize('range_', [0.5, 1.7, 50.])
@pytest.mark.parametrize('uni_degree', [0, 1])
def test_cubic_covariance_and_evaluation_match_the_formula_with_constant(float64_numpy, monkeypatch, range_, uni_degree):
    options = InterpolationOptions.from_args(range_, range_ ** 2 / 14 / 3, uni_degree, number_dimensions=3,
                                             kernel_function=AvailableKernelFunctions.cubic).kernel_options
    solver_input = _solver_input()
    cubic = AvailableKernelFunctions.cubic.value

    def kernels():
        cov = BackendTensor.t.to_numpy(yield_covariance(solver_input, options))
        evaluation = BackendTensor.t.to_numpy(yield_evaluation_kernel(solver_input, options))
        return np.array(cov), np.array(evaluation)

    cov_new, eval_new = kernels()
    monkeypatch.setattr(cubic, 'base_function', _cubic_with_constant)
    cov_old, eval_old = kernels()

    # The constant only shifts round-off: the differences are of the size of eps times the dropped 1.
    np.testing.assert_allclose(cov_new, cov_old, rtol=0, atol=1e-12 * np.abs(cov_old).max())
    np.testing.assert_allclose(eval_new, eval_old, rtol=0, atol=1e-12 * np.abs(eval_old).max())


def test_cubic_is_the_default_kernel():
    assert KernelOptions(range=1, c_o=1).kernel_function is AvailableKernelFunctions.cubic
    assert InterpolationOptions.from_args(range=1, c_o=1).kernel_options.kernel_function is AvailableKernelFunctions.cubic
