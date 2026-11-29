"""Kernels cut at the range: cubic_cut and wendland_c4.

cubic_cut is the cubic without its constant (as AvailableKernelFunctions.cubic) for r < a and its
value at r = a, -1, beyond, with zero derivatives there. The uncut cubic polynomial grows again past
the range and is not a covariance once the range is below the data distances.

wendland_c4 is the Wendland C4 covariance (1-z)^6 (35 z^2 + 18 z + 3) / 3, 0 beyond the range, with
the exact orientation term (like Matern 5/2).
"""
import numpy as np
import pytest

from gempy_engine.API.model.model_api import compute_model
from gempy_engine.config import AvailableBackends, is_pykeops_installed, is_pytorch_installed
from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.core.data import InterpolationOptions, Orientations, SurfacePoints, TensorsStructure
from gempy_engine.core.data.engine_grid import EngineGrid
from gempy_engine.core.data.input_data_descriptor import InputDataDescriptor
from gempy_engine.core.data.interpolation_input import InterpolationInput
from gempy_engine.core.data.kernel_classes.kernel_functions import AvailableKernelFunctions, cubic_orientation_denominator
from gempy_engine.core.data.options import KernelOptions
from gempy_engine.core.data.regular_grid import RegularGrid
from gempy_engine.core.data.stack_relation_type import StackRelationType
from gempy_engine.core.data.stacks_structure import StacksStructure
from gempy_engine.modules.kernel_constructor.kernel_constructor_interface import yield_covariance
from .test_orientation_term import _drift_free_eigenvalues, _dense_orientations_model
from ....conftest import Requirements, REQUIREMENT_LEVEL

CUT_KERNELS = [AvailableKernelFunctions.cubic_cut, AvailableKernelFunctions.wendland_c4]
# Value, C'(r)/r and C''(r) beyond the range.
BEYOND = {AvailableKernelFunctions.cubic_cut: (-1., 0., 0.), AvailableKernelFunctions.wendland_c4: (0., 0., 0.)}


@pytest.fixture
def float64_numpy(restore_backend):
    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=False, dtype='float64')


@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_kernel_options_take_the_name(kernel):
    assert KernelOptions._deserialize_kernel_function_from_name(kernel.name) is kernel
    options = InterpolationOptions.from_args(0.5, 0.1, kernel_function=kernel)
    restored = InterpolationOptions.model_validate_json(options.model_dump_json())
    assert restored.kernel_options.kernel_function is kernel
    assert f'"kernel_function":"{kernel.name}"' in options.model_dump_json().replace(' ', '')


@pytest.mark.parametrize('a', [0.4, 2.5])
@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_derivatives_match_finite_differences(kernel, a):
    f = kernel.value
    h = 1e-6 * a
    r = a * np.concatenate((np.linspace(0.02, 0.98, 49), np.linspace(1.02, 1.6, 12)))
    first = f.derivative_div_r(r, a) * r
    fd_first = (f.base_function(r + h, a) - f.base_function(r - h, a)) / (2 * h)
    fd_second = (f.derivative_div_r(r + h, a) * (r + h) - f.derivative_div_r(r - h, a) * (r - h)) / (2 * h)
    np.testing.assert_allclose(first, fd_first, rtol=0, atol=1e-8 * np.abs(fd_first).max())
    np.testing.assert_allclose(f.second_derivative(r, a), fd_second, rtol=0, atol=1e-7 * np.abs(fd_second).max())


@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_constant_beyond_the_range_and_continuous_at_it(kernel):
    f = kernel.value
    a = 0.7
    beyond = a * np.array([1., 1. + 1e-12, 1.3, 7., 1e6])
    for term, expected in zip((f.base_function, f.derivative_div_r, f.second_derivative), BEYOND[kernel]):
        assert np.all(term(beyond, a) == expected)  # exactly, so nothing beyond the range moves the model
        # Left of the range the term approaches its z = 1 value at least like (1 - z)^2.
        gap = np.array([1e-1, 1e-2, 1e-3])
        below = np.abs(term(a * (1 - gap), a) - expected)
        scale = max(abs(term(np.array([0.3 * a]), a)[0]), 1. / a ** 2)
        assert below[-1] <= 1e-3 * scale
        assert below[1] <= 0.02 * below[0] and below[2] <= 0.02 * below[1]


def test_cubic_cut_is_the_cubic_inside_the_range():
    cut, cubic = AvailableKernelFunctions.cubic_cut.value, AvailableKernelFunctions.cubic.value
    a = 1.3
    r = a * np.concatenate(([0.], np.geomspace(1e-6, 0.999, 300)))
    for name in ('base_function', 'derivative_div_r', 'second_derivative'):
        new, old = getattr(cut, name)(r, a), getattr(cubic, name)(r, a)
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-13 * np.abs(old).max())
    assert cut.orientation_denominator is cubic.orientation_denominator
    assert cut.consume_sq_distance is False


@pytest.mark.parametrize('seed', [0, 1])
@pytest.mark.parametrize('range_', [0.3, 0.6, 1.2, 3.0])
@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_dense_orientations_have_no_negative_drift_free_eigenvalue(float64_numpy, kernel, range_, seed):
    eigenvalues = _drift_free_eigenvalues(kernel, range_, seed)
    assert eigenvalues.min() > -1e-9 * eigenvalues.max()


def test_uncut_cubic_is_indefinite_below_the_data_distances(float64_numpy):
    """Control for the test above: the same system with the stored cubic at range 0.3."""
    eigenvalues = _drift_free_eigenvalues(AvailableKernelFunctions.cubic, 0.3)
    assert eigenvalues.min() < -1e-2 * eigenvalues.max()


def test_wendland_c4_value_and_orientation_term():
    f = AvailableKernelFunctions.wendland_c4.value
    a = 0.8
    z = np.linspace(0, 1, 101)
    # Expanded: 1 - 28/3 z^2 + 70 z^4 - 448/3 z^5 + 140 z^6 - 64 z^7 + 35/3 z^8.
    expanded = 1 - 28 / 3 * z ** 2 + 70 * z ** 4 - 448 / 3 * z ** 5 + 140 * z ** 6 - 64 * z ** 7 + 35 / 3 * z ** 8
    np.testing.assert_allclose(f.base_function(a * z, a), expanded, rtol=0, atol=1e-13)  # expanded form cancels near z = 1
    assert f.base_function(np.array([0.]), a)[0] == 1.
    assert f.consume_sq_distance is False
    # (C'' - C'/r) / r^2 = 560 (1 - z)^4 / a^4, finite at r = 0, where r = sqrt(d^2 + 1e-10).
    d = np.concatenate(([0., 1e-8, 1e-6, 1e-4], np.linspace(1e-3, 1.2 * a, 60)))
    r = np.sqrt(d ** 2 + 1e-10)
    term = (f.second_derivative(r, a) - f.derivative_div_r(r, a)) / f.orientation_denominator(r)
    np.testing.assert_allclose(term, 560 * np.clip(1 - r / a, 0, 1) ** 4 / a ** 4, rtol=1e-7, atol=1e-9 / a ** 4)  # numerator cancels at r ~ 1e-5
    assert np.array_equal(f.orientation_denominator(r), r ** 2)


def test_wendland_c4_needs_the_exact_orientation_term(float64_numpy, monkeypatch):
    """Control: with the cubic's r^2 + 1e-5 the dense orientations make Wendland indefinite."""
    kernel = AvailableKernelFunctions.wendland_c4
    monkeypatch.setattr(kernel.value, 'orientation_denominator', cubic_orientation_denominator)
    eigenvalues = _drift_free_eigenvalues(kernel, 0.6)
    assert eigenvalues.min() < -1e-7 * eigenvalues.max()


def _small_model(kernel, range_, resolution=12):
    """Two horizons and 10 orientations in the unit cube, one octree level on a regular grid."""
    rng = np.random.default_rng(3)
    positions = rng.uniform(0.2, 0.8, size=(10, 3))
    gradients = np.column_stack((0.3 * np.sin(3 * positions[:, 0]), 0.2 * positions[:, 1], np.ones(len(positions))))
    gradients /= np.linalg.norm(gradients, axis=1, keepdims=True)
    xy = rng.uniform(0.25, 0.75, size=(12, 2))
    sp = np.vstack((np.column_stack((xy[:6], np.full(6, 0.4))), np.column_stack((xy[6:], np.full(6, 0.6)))))
    sp[:, 2] += 0.03 * np.sin(4 * sp[:, 0])
    grid = EngineGrid(octree_grid=RegularGrid([0, 1, 0, 1, 0, 1], [resolution] * 3))
    interpolation_input = InterpolationInput(SurfacePoints(sp, 1e-6), Orientations(positions, gradients, 1e-3),
                                             grid, np.array([1, 2, 3]))
    options = InterpolationOptions.from_args(range_, range_ ** 2 / 14, 1, number_dimensions=3, kernel_function=kernel)
    options.number_octree_levels = 1
    options.evaluation_options.mesh_extraction = False
    options.cache_mode = InterpolationOptions.CacheMode.NO_CACHE
    structure = InputDataDescriptor(TensorsStructure(np.array([6, 6])),
                                    StacksStructure(number_of_points_per_stack=np.array([12]),
                                                    number_of_orientations_per_stack=np.array([len(positions)]),
                                                    number_of_surfaces_per_stack=np.array([2]),
                                                    masking_descriptor=[StackRelationType.ERODE]))
    return interpolation_input, options, structure


def _field_and_ids(kernel, range_):
    solutions = compute_model(*_small_model(kernel, range_))
    output = solutions.octrees_output[0]
    exported = output.outputs_centers[0].exported_fields
    to_numpy = BackendTensor.t.to_numpy
    return (np.asarray(to_numpy(exported.scalar_field), dtype=np.float64),
            np.asarray(to_numpy(exported.scalar_field_at_surface_points), dtype=np.float64),
            np.asarray(to_numpy(output.last_output_center.ids_block)))


@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_small_model_end_to_end(float64_numpy, kernel):
    field, at_points, ids = _field_and_ids(kernel, 0.5)
    assert np.all(np.isfinite(field)) and len(np.unique(ids)) == 3
    # The two isovalues are separated: the units are where the data put them.
    assert abs(at_points[0] - at_points[1]) > 1e-3 * np.ptp(field)


def test_cubic_cut_equals_the_cubic_when_the_range_exceeds_all_distances(float64_numpy):
    """Range 5 on the unit cube: no pair of points is a range apart, so the cut never acts."""
    cut_field, cut_points, cut_ids = _field_and_ids(AvailableKernelFunctions.cubic_cut, 5.)
    field, points, ids = _field_and_ids(AvailableKernelFunctions.cubic, 5.)
    np.testing.assert_allclose(cut_field, field, rtol=0, atol=1e-9 * np.ptp(field))
    np.testing.assert_allclose(cut_points, points, rtol=0, atol=1e-9 * np.ptp(field))
    assert np.array_equal(cut_ids, ids)


def test_cubic_cut_changes_the_model_below_the_data_distances(float64_numpy):
    cut_field, _, cut_ids = _field_and_ids(AvailableKernelFunctions.cubic_cut, 0.5)
    field, _, ids = _field_and_ids(AvailableKernelFunctions.cubic, 0.5)
    assert np.abs(cut_field - field).max() > 1e-3 * np.ptp(field)


@pytest.mark.skipif(not is_pytorch_installed, reason="PyTorch is not installed")
@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_torch_matches_numpy(restore_backend, kernel):
    def run():
        options = InterpolationOptions.from_args(0.5, 0.5 ** 2 / 14, 1, number_dimensions=3, kernel_function=kernel)
        cov = BackendTensor.t.to_numpy(yield_covariance(_dense_orientations_model(0), options.kernel_options))
        return (np.asarray(cov, dtype=np.float64),) + _field_and_ids(kernel, 0.5)

    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=False, dtype='float64')
    expected = run()
    BackendTensor._change_backend(AvailableBackends.PYTORCH, use_pykeops=False, dtype='float64')
    cov, field, points, ids = run()
    np.testing.assert_allclose(cov, expected[0], rtol=0, atol=1e-14 * np.abs(expected[0]).max())
    # The solve differs between the backends: the cubic's fields too differ by ~1e-7 of their spread.
    np.testing.assert_allclose(field, expected[1], rtol=0, atol=1e-6 * np.ptp(expected[1]))
    np.testing.assert_allclose(points, expected[2], rtol=0, atol=1e-6 * np.ptp(expected[1]))
    assert np.array_equal(ids, expected[3])


@pytest.mark.skipif(REQUIREMENT_LEVEL.value < Requirements.OPTIONAL.value or not is_pykeops_installed,
                    reason="Needs pykeops, which compiles the kernel")
@pytest.mark.parametrize('kernel', CUT_KERNELS, ids=lambda k: k.name)
def test_pykeops_symbolic_matches_dense(restore_backend, kernel):
    from gempy_engine.modules.kernel_constructor._kernels_assembler import create_cov_kernel
    from gempy_engine.modules.kernel_constructor._vectors_preparation import cov_vectors_preparation
    from gempy_engine.modules.kernel_constructor.execution_mode import KernelExecutionMode
    options = InterpolationOptions.from_args(0.5, 0.5 ** 2 / 14, 1, number_dimensions=3, kernel_function=kernel).kernel_options
    solver_input = _dense_orientations_model(0)
    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=False, dtype='float64')
    dense = np.asarray(create_cov_kernel(cov_vectors_preparation(solver_input, options), options))
    BackendTensor._change_backend(AvailableBackends.numpy, use_pykeops=True, dtype='float64')
    ki = cov_vectors_preparation(solver_input, options).upgrade_tensors()
    symbolic = create_cov_kernel(ki, options, execution_mode=KernelExecutionMode.SYMBOLIC)
    assert type(symbolic).__name__ == 'LazyTensor'
    v = np.random.default_rng(0).normal(size=(dense.shape[0], 1))
    np.testing.assert_allclose(np.asarray(symbolic @ v), dense @ v, rtol=0, atol=1e-12 * np.abs(dense @ v).max())
