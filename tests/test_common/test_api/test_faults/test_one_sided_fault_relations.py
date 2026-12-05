"""A fault that leaves all of a stack's surface points on one side does not act on that stack.

Its fault-drift column would hold only the 1e-8 fill, which ends the layers at the
fault through a drift weight of about 1/1e-8 (c_o dependent, unstable in float32).
``compute_model`` drops such relations, warns ``fault_one_sided: ...``, and gives
exactly the model with the relation removed by hand.
"""
import warnings

import numpy as np
import pytest

from gempy_engine import compute_model, prepare_field_evaluator
from gempy_engine.API.interp_single._aux_faults_ops import (FAULT_SIDE_REFERENCE_SLOPE, FAULT_SIDE_TOLERANCE,
                                                            fault_side_tolerance, one_sided_fault_rows)
from gempy_engine.core.data import InterpolationOptions, Orientations, SurfacePoints, TensorsStructure
from gempy_engine.core.data.engine_grid import EngineGrid
from gempy_engine.core.data.finite_fault import FiniteFault
from gempy_engine.core.data.kernel_classes.faults import FaultsData
from gempy_engine.core.data.micro_points import MicroPoints
from gempy_engine.core.data.input_data_descriptor import InputDataDescriptor
from gempy_engine.core.data.interpolation_input import InterpolationInput
from gempy_engine.core.data.options import MeshExtractionMaskingOptions
from gempy_engine.core.data.regular_grid import RegularGrid
from gempy_engine.core.data.stack_relation_type import StackRelationType
from gempy_engine.core.data.stacks_structure import StacksStructure

FAULT_X = .6
RELATIONS = [[False, True], [False, False]]


def _layer_points(xs_per_surface, throw=0.):
    """Two horizontal surfaces (z = .4 and .6); points right of the fault drop by ``throw``."""
    points = []
    for z, xs in zip((.4, .6), xs_per_surface):
        for x in xs:
            for y in (.3, .7):
                points.append((x, y, z - throw*(x > FAULT_X)))
    return np.array(points)


def _model(xs_per_surface, relations=RELATIONS, throw=0., overlap=None, micro=None, finite_fault=None):
    fault = np.array([(FAULT_X, y, z) for y in (.2, .8) for z in (.2, .8)])
    layers = _layer_points(xs_per_surface, throw)
    per_surface = [2*len(xs) for xs in xs_per_surface]
    inputs = InterpolationInput(
        SurfacePoints(np.vstack([fault, layers])),
        Orientations(np.array([[FAULT_X, .5, .5], [.3, .5, .5]]), np.array([[1., 0, 0], [0, 0, 1.]])),
        EngineGrid(octree_grid=RegularGrid([0., 1., 0., 1., 0., 1.], [4, 4, 4])),
        unit_values=np.array([1, 2, 3, 4]), micro_points=micro)
    descriptor = InputDataDescriptor(
        TensorsStructure(np.array([len(fault)] + per_surface)),
        StacksStructure(np.array([len(fault), len(layers)]), np.array([1, 1]), np.array([1, 2]),
                        [StackRelationType.FAULT, StackRelationType.ERODE],
                        faults_relations=np.array(relations, dtype=bool),
                        faults_input_data=[None if finite_fault is None else FaultsData.from_user_input(None, finite_fault),
                                           None]))
    options = InterpolationOptions.from_args(range=3., c_o=1., uni_degree=1)
    evaluation = options.evaluation_options
    evaluation.number_octree_levels = evaluation.number_octree_levels_surface = 3
    evaluation.mesh_extraction_masking_options = MeshExtractionMaskingOptions.INTERSECT
    if overlap is not None:
        evaluation.mesh_extraction_overlap = overlap
    options.cache_mode = InterpolationOptions.CacheMode.NO_CACHE
    options.micro_options.enabled = micro is not None
    return inputs, options, descriptor


def _compute(model):
    inputs, options, descriptor = model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solutions = compute_model(inputs, options, descriptor)
    messages = [str(w.message) for w in caught if str(w.message).startswith("fault_one_sided")]
    return solutions, messages


def _assert_same(a, b):
    for level_a, level_b in zip(a.octrees_output, b.octrees_output):
        for out_a, out_b in zip(level_a.outputs, level_b.outputs):
            np.testing.assert_array_equal(out_a.exported_fields.scalar_field, out_b.exported_fields.scalar_field)
            np.testing.assert_array_equal(out_a.values_block, out_b.values_block)
    np.testing.assert_array_equal(a.raw_arrays.lith_block, b.raw_arrays.lith_block)
    assert len(a.dc_meshes) == len(b.dc_meshes) > 0
    for mesh_a, mesh_b in zip(a.dc_meshes, b.dc_meshes):
        np.testing.assert_array_equal(mesh_a.vertices, mesh_b.vertices)
        np.testing.assert_array_equal(mesh_a.edges, mesh_b.edges)


ONE_SIDED = [(.1, .25, .4, .5), (.15, .3, .45)]
CUT = [(.1, .3, .8, .9), (.2, .4, .75, .95)]


def test_fault_that_cuts_the_data_is_kept():
    model = _model(CUT, throw=.1)
    solutions, messages = _compute(model)
    assert messages == []
    hand = _model(CUT, relations=[[False, False], [False, False]], throw=.1)
    unfaulted, _ = _compute(hand)
    # The relation still acts: the layers are offset at the fault.
    assert not np.array_equal(solutions.raw_arrays.lith_block, unfaulted.raw_arrays.lith_block)


@pytest.mark.parametrize("overlap", [None, "joint_contacts"])
def test_one_sided_fault_is_dropped(overlap):
    model = _model(ONE_SIDED, overlap=overlap)
    caller_relations = model[2].stack_structure.faults_relations.copy()
    solutions, messages = _compute(model)
    assert messages == ["fault_one_sided: fault stack 0 does not separate the data of stack 1: all its surface "
                        "points lie on one side of the fault, so the relation is dropped and the fault no longer "
                        "offsets or ends the layers of stack 1"]
    # The caller's matrix is not changed.
    np.testing.assert_array_equal(model[2].stack_structure.faults_relations, caller_relations)
    hand, hand_messages = _compute(_model(ONE_SIDED, relations=[[False, False], [False, False]], overlap=overlap))
    assert hand_messages == []
    _assert_same(solutions, hand)


def test_field_evaluator_uses_the_relations_of_the_solve():
    """``prepare_field_evaluator`` takes the caller's descriptor; it must evaluate the solve's (reduced) relations."""
    inputs, options, descriptor = _model(ONE_SIDED)
    solutions, _ = _compute((inputs, options, descriptor))
    evaluator = prepare_field_evaluator(solutions, inputs, descriptor, options)
    assert evaluator.affected_by == {0: (), 1: ()}
    points = np.asarray(solutions.octrees_output[-1].grid.values)
    for stack, output in enumerate(solutions.octrees_output[-1].outputs):
        np.testing.assert_allclose(evaluator(points)[stack], np.asarray(output.exported_fields.scalar_field)[:len(points)],
                                   rtol=0, atol=1e-10)


def test_one_sided_drop_is_repeatable():
    """A second computation on the same input drops the relation again (the decision is per computation)."""
    model = _model(ONE_SIDED)
    first, first_messages = _compute(model)
    second, second_messages = _compute(model)
    assert first_messages == second_messages != []
    _assert_same(first, second)


def test_point_on_the_fault_does_not_keep_the_relation():
    """A stack point on the fault surface is on neither side; it cannot keep a one-sided relation."""
    on_fault = [(.1, .25, .4, FAULT_X), (.15, .3, .45)]
    solutions, messages = _compute(_model(on_fault))
    assert len(messages) == 1
    hand, _ = _compute(_model(on_fault, relations=[[False, False], [False, False]]))
    _assert_same(solutions, hand)


def test_surfaces_on_different_sides_keep_the_relation():
    """Each surface on one side, but the two surfaces on different sides: the stack's data lie on both sides.

    The rule drops only faults that leave all of the stack's data on one side, so this
    relation stays, with its fault column all fill (rows are reference minus rest per surface).
    """
    mixed = [(.1, .25, .4), (.75, .85, .95)]
    solutions, messages = _compute(_model(mixed))
    assert messages == []
    hand, _ = _compute(_model(mixed, relations=[[False, False], [False, False]]))
    assert not np.array_equal(solutions.raw_arrays.lith_block, hand.raw_arrays.lith_block)


def test_micro_points_do_not_keep_the_relation():
    """The decision uses the surface points only: micro points never enter the coarse fault-drift column."""
    far = np.array([[.8, .5, .4], [.85, .5, .6]])
    micro = MicroPoints(far, np.repeat(np.eye(3)[None]*3, 2, axis=0), np.zeros(2), np.array([1, 2]))
    solutions, messages = _compute(_model(ONE_SIDED, micro=micro))
    assert len(messages) == 1
    micro = MicroPoints(far.copy(), np.repeat(np.eye(3)[None]*3, 2, axis=0), np.zeros(2), np.array([1, 2]))
    hand, _ = _compute(_model(ONE_SIDED, relations=[[False, False], [False, False]], micro=micro))
    _assert_same(solutions, hand)


def test_finite_faults_are_kept():
    """Tapered values are not a side, so a finite fault keeps its relation."""
    finite = FiniteFault(center=(FAULT_X, .5, .5), strike_radius=.6, dip_radius=.6)
    solutions, messages = _compute(_model(ONE_SIDED, finite_fault=finite, overlap="joint_contacts"))
    assert messages == []


def _fault_on_fault(relations):
    """Fault x = .6, a second fault y = .5 entirely left of it (it ends there), and the layers."""
    first = np.array([(FAULT_X, y, z) for y in (.2, .8) for z in (.2, .8)])
    second = np.array([(x, .5, z) for x in (.1, .4) for z in (.2, .8)])
    layers = _layer_points(CUT)
    inputs = InterpolationInput(
        SurfacePoints(np.vstack([first, second, layers])),
        Orientations(np.array([[FAULT_X, .5, .5], [.25, .5, .5], [.3, .5, .5]]),
                     np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])),
        EngineGrid(octree_grid=RegularGrid([0., 1., 0., 1., 0., 1.], [4, 4, 4])),
        unit_values=np.array([1, 2, 3, 4, 5]))
    descriptor = InputDataDescriptor(
        TensorsStructure(np.array([4, 4, 8, 8])),
        StacksStructure(np.array([4, 4, 16]), np.array([1, 1, 1]), np.array([1, 1, 2]),
                        [StackRelationType.FAULT, StackRelationType.FAULT, StackRelationType.ERODE],
                        faults_relations=np.array(relations, dtype=bool)))
    options = InterpolationOptions.from_args(range=3., c_o=1., uni_degree=1)
    options.evaluation_options.number_octree_levels = options.evaluation_options.number_octree_levels_surface = 3
    options.cache_mode = InterpolationOptions.CacheMode.NO_CACHE
    return inputs, options, descriptor


def test_fault_on_one_side_of_another_fault_keeps_the_relation():
    """A fault that ends at an older fault has all its data on one side by construction; the rule checks layer
    stacks only, so that relation (the abutment, which meshing also crops with) stays."""
    solutions, messages = _compute(_fault_on_fault([[False, True, True], [False, False, True], [False] * 3]))
    assert messages == []
    removed, _ = _compute(_fault_on_fault([[False, False, True], [False, False, True], [False] * 3]))
    # The second fault's field still carries the first fault's drift.
    assert not np.allclose(solutions.octrees_output[-1].outputs[1].exported_fields.scalar_field,
                           removed.octrees_output[-1].outputs[1].exported_fields.scalar_field)


def test_one_sided_fault_rows():
    t = FAULT_SIDE_TOLERANCE
    values = np.array([
        [0., 0., 1., 1.],          # both sides: kept
        [0., 0., 0., 0.],          # low side only
        [1., 1., 1., 1.],          # high side only
        [0., .5, 0., 0.],          # one point on the fault: still one-sided
        [.5, .5, .5, .5],          # all on the fault
        [0., t/2, 1-t/2, 1.],      # inside the bands: both sides
        [0., 2*t, 1-2*t, 0.],      # outside the bands: on the fault
        [0., .5, .5, .5],          # shift on the fault surface, the rest one step up: one-sided
    ])
    jumps = np.ones(len(values))
    np.testing.assert_array_equal(one_sided_fault_rows(values, jumps),
                                  [False, True, True, True, True, False, True, True])
    # A fault with no jump has no far side.
    np.testing.assert_array_equal(one_sided_fault_rows(np.zeros((1, 3)), [0.]), [True])
    # The bands scale with the jump.
    np.testing.assert_array_equal(one_sided_fault_rows(np.array([[0., 2.]]), [2.]), [False])


def test_private_relations_do_not_share_a_torch_matrix():
    """The drop works on a clone: copy.copy of a torch tensor would share the caller's storage."""
    torch = pytest.importorskip("torch")
    from gempy_engine.API.model.model_api import _private_fault_relations
    _, _, descriptor = _model(ONE_SIDED)
    caller = torch.tensor(RELATIONS, dtype=torch.bool)
    descriptor.stack_structure.faults_relations = caller
    private = _private_fault_relations(descriptor)
    private.stack_structure.faults_relations[0, 1] = False
    assert bool(caller[0, 1])


def test_relations_column_is_read_on_the_host():
    """A torch relations column (on any device) is read without np.asarray on the tensor."""
    torch = pytest.importorskip("torch")
    from gempy_engine.API.interp_single._aux_faults_ops import _host_bool
    device = "cuda" if torch.cuda.is_available() else "cpu"
    column = torch.tensor([True, False, True], device=device)
    np.testing.assert_array_equal(_host_bool(column), [True, False, True])
    np.testing.assert_array_equal(_host_bool(np.array([0, 1])), [False, True])


NEAR = [(.55, .58, .62, .65), (.56, .64)]


@pytest.mark.parametrize("slope", [10, 50, 500, 5000])
def test_soft_fault_block_keeps_a_fault_that_cuts_the_data(slope):
    """A soft block gives points near the fault fractional values; they still count on their side."""
    inputs, options, descriptor = _model(NEAR)
    options.sigmoid_slope = slope
    _, messages = _compute((inputs, options, descriptor))
    assert messages == []


@pytest.mark.parametrize("slope", [10, 50, 500, 5000])
def test_soft_fault_block_drops_a_one_sided_fault(slope):
    inputs, options, descriptor = _model(ONE_SIDED)
    options.sigmoid_slope = slope
    _, messages = _compute((inputs, options, descriptor))
    assert len(messages) == 1


def test_fault_side_tolerance():
    # The reference slope and steeper keep the saturated band.
    assert fault_side_tolerance(FAULT_SIDE_REFERENCE_SLOPE) == FAULT_SIDE_TOLERANCE
    assert fault_side_tolerance(10*FAULT_SIDE_REFERENCE_SLOPE) == FAULT_SIDE_TOLERANCE
    # Same scalar distance as the reference band: J sigmoid(-ln(1/t - 1) m/m_ref).
    m = FAULT_SIDE_REFERENCE_SLOPE/10
    expected = 1/(1 + np.exp(np.log(1/FAULT_SIDE_TOLERANCE - 1)/10))
    np.testing.assert_allclose(fault_side_tolerance(m), expected)
    # Softer blocks narrow the band of the fault surface towards the midpoint.
    assert .4999 < fault_side_tolerance(50) < .5
    assert fault_side_tolerance(np.array([50., FAULT_SIDE_REFERENCE_SLOPE])) == fault_side_tolerance(50)
    assert fault_side_tolerance(0) == FAULT_SIDE_TOLERANCE
    # A per-fault tolerance broadcasts over the rows.
    values = np.array([[0., .3, .7, .3], [0., .3, .7, .3]])  # the only far-side point is near the fault
    np.testing.assert_array_equal(one_sided_fault_rows(values, [1., 1.], [FAULT_SIDE_TOLERANCE, .49]),
                                  [True, False])
