"""LEGACY nuggets: every orientation row gets its own nugget, not the stack's first one."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import gempy_engine
from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.core.data.options import NuggetImplementation
from gempy_engine.modules.kernel_constructor._covariance_assembler import _get_cov_grad_legacy
from gempy_engine.modules.kernel_constructor.execution_mode import KernelExecutionMode
from tests.fixtures.simple_models import unconformity_complex_factory

# unconformity_complex has 2, 1 and 6 orientations per stack; rows 3..8 are the last stack.
LAST_STACK = slice(3, 9)


def _model(nuggets=None, duplicate=None):
    """The unconformity model, optionally with ``duplicate = (row, gradients, nugget)``.

    The copies sit at the position of ``row`` and replace it, one copy per gradient.
    """
    inputs, options, descriptor = unconformity_complex_factory()
    options.kernel_options.nugget_implementation = NuggetImplementation.LEGACY
    # One level keeps the grid fixed, so fields of different models compare cell by cell.
    options.evaluation_options.number_octree_levels = 1
    options.evaluation_options.mesh_extraction = False
    orientations = inputs.orientations
    positions = np.array(BackendTensor.t.to_numpy(orientations.dip_positions))
    gradients = np.array(BackendTensor.t.to_numpy(orientations.dip_gradients))
    nugget = np.full(len(positions), 0.01) if nuggets is None else np.asarray(nuggets, dtype=float)
    if duplicate is not None:
        row, copies, copy_nugget = duplicate
        copies = np.atleast_2d(copies)
        positions = np.concatenate((positions[:row], np.repeat(positions[row:row + 1], len(copies), 0), positions[row + 1:]))
        gradients = np.concatenate((gradients[:row], copies, gradients[row + 1:]))
        nugget = np.concatenate((nugget[:row], np.full(len(copies), copy_nugget), nugget[row + 1:]))
        counts = descriptor.stack_structure.number_of_orientations_per_stack.copy()
        counts[-1] += len(copies) - 1
        # The cumulative counts are derived on construction, so the structure is rebuilt.
        stack_structure = dataclasses.replace(descriptor.stack_structure, number_of_orientations_per_stack=counts)
        descriptor = dataclasses.replace(descriptor, stack_structure=stack_structure)
    orientations.dip_positions = BackendTensor.t.array(positions, dtype=BackendTensor.dtype_obj)
    orientations.dip_gradients = BackendTensor.t.array(gradients, dtype=BackendTensor.dtype_obj)
    orientations.nugget_effect_grad = BackendTensor.t.array(nugget, dtype=BackendTensor.dtype_obj)
    return inputs, options, descriptor


def _fields(model):
    solution = gempy_engine.compute_model(*model)
    return [np.asarray(BackendTensor.t.to_numpy(output.exported_fields.scalar_field))
            for output in solution.octrees_output[0].outputs_centers]


def _gradients():
    inputs, _, _ = unconformity_complex_factory()
    return np.array(BackendTensor.t.to_numpy(inputs.orientations.dip_gradients))


def test_a_later_orientation_nugget_changes_the_field():
    if BackendTensor.dtype != "float64":
        pytest.skip("float64 comparison")
    nuggets = np.full(9, 0.01)
    before = _fields(_model(nuggets))
    nuggets[5] = 1.0  # third orientation of the last stack
    after = _fields(_model(nuggets))

    for stack in range(2):
        np.testing.assert_array_equal(before[stack], after[stack])
    assert np.abs(before[2] - after[2]).max() > 1e-4


@pytest.mark.parametrize("k", [2, 3])
def test_k_coincident_copies_equal_one_copy_with_the_nugget_over_k(k):
    if BackendTensor.dtype != "float64":
        pytest.skip("float64 comparison")
    row, nugget = 5, 0.02
    gradients = _gradients()
    # Copies that disagree; one orientation with their mean gradient (not renormalised) is the same model.
    rotations = [np.roll(gradients[row], i) * (1 + .1 * i) for i in range(k)]
    copies = _fields(_model(duplicate=(row, np.array(rotations), nugget)))
    merged = _fields(_model(duplicate=(row, np.mean(rotations, axis=0), nugget / k)))

    for stack in range(3):
        np.testing.assert_allclose(copies[stack], merged[stack], rtol=0, atol=1e-10)
    # With the stack's first nugget used for every row, the copies would weigh k times too much.
    single = _fields(_model(duplicate=(row, np.mean(rotations, axis=0), nugget)))
    assert np.abs(single[2] - merged[2]).max() > 1e-6


@pytest.mark.parametrize("dimensions", [2, 3])
def test_legacy_gradient_nugget_is_per_row_and_unchanged_for_equal_nuggets(dimensions):
    n_orientations, n_rest = 4, 5
    size = n_orientations * dimensions + n_rest
    rng = np.random.default_rng(1)
    component = np.concatenate((np.repeat(np.arange(dimensions), n_orientations), np.full(n_rest, -1)))
    perp = ((component[:, None] == component[None, :]) & (component[:, None] >= 0)).astype("int8")
    dm = SimpleNamespace(hu=np.zeros((size, size)), perp_matrix=perp)
    cov_grad = BackendTensor.t.array(rng.standard_normal((size, size)), dtype=BackendTensor.dtype_obj)
    eye = np.eye(size)

    # Equal nuggets: exactly what the stack's first nugget on every gradient row gave before.
    equal = BackendTensor.t.array(np.full(n_orientations * dimensions, 0.03), dtype=BackendTensor.dtype_obj)
    old = cov_grad + BackendTensor.t.array(eye * perp * 0.03, dtype=BackendTensor.dtype_obj)
    new = _get_cov_grad_legacy(cov_grad + 0, dm, equal, KernelExecutionMode.DENSE)
    np.testing.assert_array_equal(BackendTensor.t.to_numpy(new), BackendTensor.t.to_numpy(old))

    # Unequal nuggets, tiled as orientations_preprocess does: all G_x rows, then all G_y, ...
    per_orientation = np.array([0.1, 0.2, 0.3, 0.4])
    tiled = BackendTensor.t.array(np.tile(per_orientation, dimensions), dtype=BackendTensor.dtype_obj)
    delta = BackendTensor.t.to_numpy(_get_cov_grad_legacy(cov_grad + 0, dm, tiled, KernelExecutionMode.DENSE) - cov_grad)
    expected = np.diag(np.concatenate((np.tile(per_orientation, dimensions), np.zeros(n_rest))))
    np.testing.assert_allclose(delta, expected, rtol=1e-6, atol=1e-7)


def test_legacy_orientation_nuggets_receive_pytorch_gradients(simple_model_2):
    from gempy_engine.config import AvailableBackends
    if BackendTensor.engine_backend is not AvailableBackends.PYTORCH:
        pytest.skip("PyTorch-only autograd test")
    import torch
    from copy import deepcopy
    from gempy_engine.core.data.internal_structs import SolverInput
    from gempy_engine.modules.data_preprocess._input_preparation import orientations_preprocess, surface_points_preprocess
    from gempy_engine.modules.kernel_constructor.kernel_constructor_interface import yield_covariance

    surface_points, orientations, options, descriptor = deepcopy(simple_model_2)
    options.kernel_options.nugget_implementation = NuggetImplementation.LEGACY
    with torch.enable_grad():
        orientation_nuggets = torch.tensor([0.25, 0.5], dtype=BackendTensor.dtype_obj, requires_grad=True)
        orientations.nugget_effect_grad = orientation_nuggets
        covariance = yield_covariance(
            SolverInput(surface_points_preprocess(surface_points, descriptor.tensors_structure),
                        orientations_preprocess(orientations)),
            options.kernel_options,
        )
        covariance.sum().backward()

    # Each orientation's nugget sits on its own gradient rows, one per dimension.
    np.testing.assert_allclose(BackendTensor.t.to_numpy(orientation_nuggets.grad),
                               options.kernel_options.c_o * orientations.n_dimensions * np.ones(2))
