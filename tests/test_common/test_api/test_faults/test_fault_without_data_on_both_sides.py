"""Faults that no surface has points on both sides of, but that keep their fault relation.

These are faults between the surfaces of a stack, finite faults, and older faults that
a younger one ends at (see ``test_one_sided_fault_relations.py`` for the relations that
are dropped). Their drift column in the covariance matrix is empty: the data say nothing
about the offset. Every surface still has to go through its points. Layers continue
across the fault as they do without it, and younger faults end at it.

Gently folded layers in a 1 km cube, computed in GemPy's unit-cube coordinates.
"""
import numpy as np
import pytest

from gempy_engine import compute_model
from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor as BT
from gempy_engine.core.data import InterpolationOptions, Orientations, SurfacePoints, TensorsStructure
from gempy_engine.core.data.engine_grid import EngineGrid, RegularGrid
from gempy_engine.core.data.finite_fault import FiniteFault
from gempy_engine.core.data.input_data_descriptor import InputDataDescriptor
from gempy_engine.core.data.internal_structs import SolverInput
from gempy_engine.core.data.interpolation_input import InterpolationInput
from gempy_engine.core.data.kernel_classes.faults import FaultsData
from gempy_engine.core.data.stack_relation_type import StackRelationType
from gempy_engine.core.data.stacks_structure import StacksStructure
from gempy_engine.modules.data_preprocess.data_preprocess_interface import orientations_preprocess, surface_points_preprocess
from gempy_engine.modules.kernel_constructor._kernels_assembler import create_cov_kernel
from gempy_engine.modules.kernel_constructor._vectors_preparation import cov_vectors_preparation
from gempy_engine.modules.kernel_constructor.execution_mode import KernelExecutionMode

SIZE = 1000.  # m
MAX_MISFIT = .5  # m
LAYERS = (650., 500.)
BELOW = 50.  # Height of a flat fault under all layer points
BETWEEN = 570., 580.  # Heights of flat faults that have one layer above and one below them
FINITE_BELOW = FiniteFault(center=(0., 0., BELOW / SIZE - .5), strike_radius=.2, dip_radius=.2)
NO_WEIGHT = 1e-5  # The weight of a fault with an offset is larger than .05


@pytest.fixture(params=['numpy', 'torch', 'torch_float32_keops'])
def backend(request):
    if request.param == 'numpy':
        BT._change_backend(AvailableBackends.numpy, use_gpu=False, use_pykeops=False, dtype='float64', grads=False)
        return
    pytest.importorskip('torch')
    keops = request.param == 'torch_float32_keops'
    if keops:
        pytest.importorskip('pykeops')
    BT._change_backend(AvailableBackends.PYTORCH, use_gpu=False, use_pykeops=keops,
                       dtype='float32' if keops else 'float64', grads=False)


def _layer_points(throw=0.) -> list[np.ndarray]:
    """One array per layer. ``throw`` lifts the points at x > 500."""
    x, y = (c.ravel() for c in np.meshgrid((100, 250, 400, 600, 750, 900), (150, 500, 850), indexing='ij'))
    fold = 60 * np.sin(x / 160) * np.cos(y / 400) + throw * (x > 500)
    return [np.column_stack([x, y, z + fold]) for z in LAYERS]


def _flat_fault(z):
    points = np.array([(x, y, z) for x in (100, 500, 900) for y in (100, 500, 900)])
    return points, (500, 500, z), (0, 0, 1)


def _vertical_fault():
    points = np.array([(500, y, z) for y in (100, 500, 900) for z in (100, 500, 900)])
    return points, (500, 500, 500), (1, 0, 0)


def _compute(faults=(), throw=0., **kernel_options):
    """Signed misfit (m) at the layer points, and the solved weights of the layers."""
    output, sizes = _compute_output(faults, throw, **kernel_options)
    return _misfit(output, sizes, [-2, -1]), np.asarray(BT.t.to_numpy(output.weights)).ravel()


def _compute_output(faults=(), throw=0., stack=-1, resolution=(4, 4, 4), faults_on_faults=False,
                    finite_fault=None, **kernel_options):
    """Output of one stack, and the number of points of every surface. ``finite_fault`` limits the first fault."""
    layers = _layer_points(throw)
    n_faults, n_layer_points = len(faults), sum(map(len, layers))
    surfaces = [points for points, _, _ in faults] + layers
    positions = [position for _, position, _ in faults] + [(250, 500, 650), (750, 500, 500)]
    gradients = [gradient for _, _, gradient in faults] + [(0, 0, 1)] * 2

    relations = np.zeros((n_faults + 1, n_faults + 1), dtype=bool)
    relations[:n_faults, -1] = True
    if faults_on_faults:
        relations |= np.triu(np.ones_like(relations), k=1)
    structure = InputDataDescriptor(
        tensors_structure=TensorsStructure(np.array([len(s) for s in surfaces])),
        stack_structure=StacksStructure(
            number_of_points_per_stack=np.array([len(s) for s in surfaces[:n_faults]] + [n_layer_points]),
            number_of_orientations_per_stack=np.array([1] * n_faults + [2]),
            number_of_surfaces_per_stack=np.array([1] * n_faults + [2]),
            masking_descriptor=[StackRelationType.FAULT] * n_faults + [StackRelationType.ERODE],
            faults_relations=relations if n_faults else None,
            faults_input_data=[FaultsData.from_user_input(None, finite_fault)] + [None] * n_faults if finite_fault else None,
        ),
    )

    def scaled(coordinates):
        return np.asarray(coordinates, dtype=float) / SIZE - .5

    interpolation_input = InterpolationInput(
        surface_points=SurfacePoints(scaled(np.vstack(surfaces))),
        orientations=Orientations(scaled(positions), np.array(gradients, dtype=float)),
        grid=EngineGrid(octree_grid=RegularGrid(np.array([-.5, .5] * 3), list(resolution))),
        unit_values=np.arange(1, len(surfaces) + 2),
    )
    options = InterpolationOptions.from_args(1.7, 10.)
    options.cache_mode = InterpolationOptions.CacheMode.NO_CACHE
    options.evaluation_options.number_octree_levels = 1
    options.evaluation_options.mesh_extraction = False
    options.evaluation_options.compute_scalar_gradient = True
    options.kernel_options.update_options(**kernel_options)

    output = compute_model(interpolation_input, options, structure).octrees_output[-1].outputs[stack]
    return output, [len(s) for s in surfaces]


def _misfit(output, sizes, surfaces):
    """Distance (m) of the surfaces' points to the isosurface of their surface's first point."""
    fields = output.exported_fields

    def at_points(values):
        on_points = np.asarray(BT.t.to_numpy(values))[fields._grid_size:]
        split = np.split(on_points, np.cumsum(sizes)[:-1])
        return np.stack([split[s] for s in surfaces])

    scalar = at_points(fields.scalar_field_everywhere)
    slope = np.sqrt(sum(at_points(g) ** 2 for g in
                        (fields.gx_field_everywhere, fields.gy_field_everywhere, fields.gz_field_everywhere)))
    return (scalar - scalar[:, :1]) / slope * SIZE


def test_layers_without_fault_honour_their_points(backend):
    misfit, _ = _compute()
    assert np.abs(misfit).max() < MAX_MISFIT


@pytest.mark.parametrize('kernel_options', [
    dict(),
    dict(symmetric_equilibration_method='ruiz'),
    dict(fault_drift_equilibration=False, fault_drift_regularization=0.),
    dict(fault_drift_regularization=1.),
], ids=['default', 'ruiz', 'unstabilized', 'strongly_regularized'])
def test_fault_between_the_layers_does_not_move_them(backend, kernel_options):
    misfit, weights = _compute([_flat_fault(BETWEEN[0])], **kernel_options)
    _, weights_without_fault = _compute()

    assert np.abs(misfit).max() < MAX_MISFIT
    assert abs(weights[-1]) < NO_WEIGHT  # No data, no offset
    np.testing.assert_allclose(weights[:-1], weights_without_fault, rtol=1e-2, atol=1e-2 * np.abs(weights).max())


def test_several_faults_between_the_layers(backend):
    misfit, weights = _compute([_flat_fault(z) for z in BETWEEN],
                               fault_drift_equilibration=False, fault_drift_regularization=0.)
    assert np.abs(misfit).max() < MAX_MISFIT
    assert np.abs(weights[-2:]).max() < NO_WEIGHT


def test_finite_fault_away_from_the_layers_does_not_move_them(backend):
    misfit, weights = _compute([_flat_fault(BELOW)], finite_fault=FINITE_BELOW)
    assert np.abs(misfit).max() < MAX_MISFIT
    assert abs(weights[-1]) < NO_WEIGHT


def test_splitting_fault_keeps_its_offset_next_to_one_that_does_not(backend):
    misfit, weights = _compute([_vertical_fault()], throw=80.)
    misfit_both, weights_both = _compute([_flat_fault(BELOW), _vertical_fault()], throw=80., finite_fault=FINITE_BELOW)

    assert abs(weights[-1]) > .05
    assert np.abs(misfit).max() < MAX_MISFIT
    assert np.abs(misfit_both).max() < MAX_MISFIT
    assert abs(weights_both[-2]) < NO_WEIGHT
    np.testing.assert_allclose(weights_both[-1], weights[-1], rtol=1e-3)


@pytest.mark.parametrize('mirror', [1, -1])
def test_fault_ends_at_an_older_fault_it_has_points_on_one_side_of(backend, mirror):
    """A curved antithetic fault west (``mirror`` -1: east) of the main fault, which it meets at depth."""
    def mirrored(points, position, gradient):
        flip = np.array([mirror, 1, 1])
        center = np.array([500, 0, 0])
        return (points - center) * flip + center, (np.array(position) - center) * flip + center, np.array(gradient) * flip

    heights = (500, 650, 850)
    main = np.array([(650 + .4 * (z - 500), y, z) for y in (100, 500, 900) for z in (200, 500, 800)])
    antithetic = np.array([(350 - .4 * (z - 500) + 30 * np.sin(y / 160 + z / 300), y, z)
                           for y in (100, 500, 900) for z in heights])
    faults = [mirrored(main, (650, 500, 500), (.93, 0, -.37)), mirrored(antithetic, (350, 500, 500), (.93, 0, .37))]
    output, sizes = _compute_output(faults, stack=1, resolution=(20, 2, 20), faults_on_faults=True)

    assert np.abs(_misfit(output, sizes, [1])).max() < MAX_MISFIT

    block = np.rint(np.asarray(BT.t.to_numpy(output.values_block)).ravel()[:800]).reshape(20, 2, 20)[:, 0]
    x, z = np.meshgrid(*[(np.arange(20) + .5) * SIZE / 20] * 2, indexing='ij')
    beyond_main_fault = mirror * (x - 500) > 150 + .4 * (z - 500) + 50
    assert len(np.unique(block[~beyond_main_fault])) == 2
    assert len(np.unique(block[beyond_main_fault])) == 1


@pytest.mark.parametrize('symbolic', [False, True], ids=['dense', 'pykeops'])
def test_fault_drift_block_of_the_covariance(backend, symbolic):
    """Two faults, of which only the second separates points of the same surface."""
    if symbolic:
        pytest.importorskip('pykeops')
    points = np.vstack(_layer_points()) / SIZE - .5
    side = (points[:, 0] > 0).astype(float)
    on_points = np.vstack([np.ones_like(side), side])
    surface_points = surface_points_preprocess(SurfacePoints(BT.t.array(points, dtype=BT.dtype_obj)), TensorsStructure(np.array([18, 18])))
    reference, rest = np.repeat([0, 18], 17), np.r_[1:18, 19:36]
    solver_input = SolverInput(
        surface_points,
        orientations_preprocess(Orientations(BT.t.array(np.zeros((1, 3)), dtype=BT.dtype_obj),
                                             BT.t.array(np.array([[0., 0., 1.]]), dtype=BT.dtype_obj))),
    )
    solver_input.fault_internal = FaultsData(
        fault_values_on_sp=BT.t.array(on_points, dtype=BT.dtype_obj),
        fault_values_ref=BT.t.array(on_points[:, reference], dtype=BT.dtype_obj),
        fault_values_rest=BT.t.array(on_points[:, rest], dtype=BT.dtype_obj),
    )
    options = InterpolationOptions.from_args(1.7, 10.).kernel_options
    kernel_input = cov_vectors_preparation(solver_input, options)

    if symbolic:
        matrix = create_cov_kernel(kernel_input.upgrade_tensors(), options, KernelExecutionMode.SYMBOLIC)
        columns = matrix @ BT.t.eye(matrix.shape[0], dtype=BT.dtype_obj)[:, -2:]
    else:
        columns = create_cov_kernel(kernel_input, options)[:, -2:]

    columns = np.asarray(BT.t.to_numpy(columns))
    undetermined, determined = np.zeros(len(columns)), np.zeros(len(columns))
    undetermined[-2] = -1  # Only a pivot
    determined[3:3 + 34] = side[reference] - side[rest]
    np.testing.assert_array_equal(columns[:, 0], undetermined)
    np.testing.assert_allclose(columns[:, 1], determined, atol=2e-8)
