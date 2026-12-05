import warnings

import numpy as np

from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.config import include_raw_scalar_fields
from gempy_engine.core.data.kernel_classes.faults import FaultsData
from gempy_engine.core.data.options import InterpolationOptions
from gempy_engine.core.data.scalar_field_output import ScalarFieldOutput
from gempy_engine.core.data.stack_relation_type import StackRelationType
from gempy_engine.modules.faults.finite_faults import project_points_onto_surface


#: A point is on the low side of a fault when its fault value is at most this share of the fault's jump, on the high
#: side when it is at least (1 - this share) of it; in between it lies on the fault surface and does not count.
#: gempy_native uses the same rule (``gempy_native.stacks.FAULT_SIDE_TOLERANCE``).
FAULT_SIDE_TOLERANCE = 1e-3

#: The sigmoid slope ``FAULT_SIDE_TOLERANCE`` is defined at: the ``InterpolationOptions`` default.
FAULT_SIDE_REFERENCE_SLOPE = 5_000_000


def fault_side_tolerance(sigmoid_slope) -> float:
    """``FAULT_SIDE_TOLERANCE`` for a fault block segmented with ``sigmoid_slope``.

    The activator gives a point at scalar distance d from the fault the value
    J sigmoid(m d / J) (slope m, jump J). The band is the scalar distance whose value is
    ``FAULT_SIDE_TOLERANCE`` at the reference slope, so at slope m the tolerance is
    1 / (1 + (1/t - 1)^(m / m_ref)). A softer block (lower m) narrows the band of the
    fault surface towards the midpoint J/2, so points near the fault still count on
    their side; at the reference slope and steeper it is ``FAULT_SIDE_TOLERANCE``.
    A non-scalar slope uses its smallest value.
    """
    if hasattr(sigmoid_slope, "detach"):
        sigmoid_slope = sigmoid_slope.detach().cpu().numpy()
    slope = float(np.min(np.asarray(sigmoid_slope, dtype=np.float64)))
    if not np.isfinite(slope) or slope <= 0:
        return FAULT_SIDE_TOLERANCE
    exponent = np.log1p(1 / FAULT_SIDE_TOLERANCE - 2) * slope / FAULT_SIDE_REFERENCE_SLOPE
    return max(FAULT_SIDE_TOLERANCE, float(1 / (1 + np.exp(min(exponent, 700.)))))


def one_sided_fault_rows(fault_values_on_sp, jumps, tolerance=FAULT_SIDE_TOLERANCE) -> np.ndarray:
    """Per fault row: whether no surface point lies on one of the fault's two sides.

    ``fault_values_on_sp`` (faults, points) are the stack's fault values, shifted so
    the fault's minimum over its reference points is 0; ``jumps`` (faults,) is the
    difference of the fault's two unit values, the step of its block. Points on the
    fault surface (values between the two bands) are ignored, so they cannot keep or
    drop a relation, even when no reference point lies on the far side and the shift
    sits on the fault surface. A fault with no jump, or a stack whose points all lie
    on the fault, is one-sided. ``tolerance`` is a scalar or one per fault
    (``fault_side_tolerance`` of each fault's slope).
    """
    values = np.asarray(fault_values_on_sp, dtype=np.float64)
    jumps = np.asarray(jumps, dtype=np.float64).reshape(-1, 1)
    tolerance = np.asarray(tolerance, dtype=np.float64).reshape(-1, 1)
    low = values <= tolerance*jumps
    high = values >= (1-tolerance)*jumps
    return (jumps[:, 0] <= 0) | ~(low.any(axis=1) & high.any(axis=1))


def _host_bool(values) -> np.ndarray:
    """A host NumPy bool copy of ``values``, which may be a (CUDA) torch tensor whatever the active backend."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=bool)


def _side_fault_jump(stack_structure, fault: int, unit_values) -> float | None:
    """Step of a plain single-surface fault's block (its two unit values), or None when the rule does not apply.

    Finite faults are excluded (their tapered values are not a side), and so are
    multi-surface fault stacks and faults with an external or custom segmentation.
    """
    if stack_structure.number_of_surfaces_per_stack[fault] != 1 or stack_structure.null_space_flags[fault]:
        return None
    finite = stack_structure.faults_input_data
    if finite is not None and finite[fault] is not None and finite[fault].finite_fault_defined:
        return None
    for custom in (stack_structure.interp_functions_per_stack, stack_structure.segmentation_functions_per_stack):
        if custom is not None and custom[fault] is not None:
            return None
    first = int(stack_structure.unit_offsets[fault])
    ids = np.asarray(unit_values[first:first + 2], dtype=np.float64)
    return float(abs(ids[-1] - ids[0])) if len(ids) == 2 else None


def _drop_one_sided_relations(all_stack_values_block, interpolation_input_i, stack_structure, grid_size: int,
                              unit_values, sigmoid_slope=FAULT_SIDE_REFERENCE_SLOPE):
    """Clear the relations of faults that leave all of the active stack's surface points on one side.

    Their fault-drift column holds only the 1e-8 fill: it ends the layers at the
    fault through a drift weight of about 1/1e-8, which depends on c_o and fails in
    float32. Without the relation the stack continues across the fault, exactly as
    with the relation removed by hand. Only layer stacks are checked: a fault stack
    keeps the relations of the faults it ends at. Each stack is checked once per computation
    (``fault_side_checks``, set up by ``compute_model``; None disables the check) on
    its macro surface points: micro points never enter the fault-drift column. The
    relation is cleared in ``faults_relations`` so every later reader (octree levels,
    dual contouring, fixed-weight meshing) sees the same set.
    """
    checked = stack_structure.fault_side_checks
    stack = stack_structure.stack_number
    if checked is None or stack in checked or stack_structure.faults_relations is None:
        return
    checked.add(stack)
    if stack_structure.masking_descriptor[stack] is StackRelationType.FAULT:
        # A fault that ends at an older fault has all its data on one side by construction; that relation is the
        # abutment (meshing crops the younger fault with it), so fault stacks keep their relations.
        return
    parents = [int(j) for j in np.flatnonzero(_host_bool(stack_structure.faults_relations[:, stack]))]
    jumps = {j: _side_fault_jump(stack_structure, j, unit_values) for j in parents}
    parents = [j for j in parents if jumps[j] is not None]
    if not parents:
        return
    rows = np.asarray(BackendTensor.t.to_numpy(all_stack_values_block[parents]), dtype=np.float64)
    on_sp = rows[:, grid_size:interpolation_input_i.macro_reference_size][:, interpolation_input_i.slice_feature]
    if on_sp.shape[1] == 0:
        return
    per_stack = stack_structure.interpolation_options_per_stack
    tolerances = [fault_side_tolerance(per_stack[j].sigmoid_slope if per_stack is not None and per_stack[j] is not None
                                       else sigmoid_slope) for j in parents]
    for fault, drop in zip(parents, one_sided_fault_rows(on_sp, [jumps[j] for j in parents], tolerances)):
        if not drop:
            continue
        stack_structure.faults_relations[fault, stack] = False
        warnings.warn(f"fault_one_sided: fault stack {fault} does not separate the data of stack {stack}: all its "
                      f"surface points lie on one side of the fault, so the relation is dropped and the fault no "
                      f"longer offsets or ends the layers of stack {stack}", UserWarning, stacklevel=2)


def _grab_stack_fault_data(_all_stack_values_block, _interpolation_input_i, _stack_structure, grid_size:int,
                           drop_one_sided: bool = False, unit_values=None,
                           sigmoid_slope=FAULT_SIDE_REFERENCE_SLOPE) -> FaultsData:
    """The active stack's fault values.

    ``drop_one_sided`` (solve paths, with the root input's ``unit_values``) first
    clears the relations of faults that leave all of the stack's data on one side;
    ``sigmoid_slope`` is the slope the fault blocks were segmented with, unless a fault
    stack has its own options.
    """
    if drop_one_sided:
        _drop_one_sided_relations(_all_stack_values_block, _interpolation_input_i, _stack_structure, grid_size,
                                  unit_values, sigmoid_slope)
    fault_data = _interpolation_input_i.fault_values or FaultsData()
    fault_data.fault_values_everywhere = _all_stack_values_block[_stack_structure.active_faults_relations]
    fv_on_all_sp = fault_data.fault_values_everywhere[:, grid_size:_interpolation_input_i.macro_reference_size]
    fault_data.fault_values_on_sp = fv_on_all_sp[:, _interpolation_input_i.slice_feature]
    return fault_data

def _options_with_finite_fault_gradients(
        options: InterpolationOptions,
        fault_input: FaultsData | None,
) -> InterpolationOptions:
    if fault_input is None or not fault_input.finite_fault_defined or options.evaluation_options.compute_scalar_gradient:
        return options

    options_copy = options.model_copy(deep=True)
    options_copy.evaluation_options.compute_scalar_gradient = True
    return options_copy


def _modify_faults_values_output(
        fault_input: FaultsData,
        output: ScalarFieldOutput,
        xyz_to_interpolate: np.ndarray,
) -> np.ndarray:
    values_on_all_xyz = output.values_on_all_xyz
    reference_size = output.exported_fields._macro_reference_size or len(xyz_to_interpolate)
    val_min = BackendTensor.t.min(values_on_all_xyz[:, :reference_size], axis=1).reshape(-1, 1)
    shifted_vals = (values_on_all_xyz - val_min)  # * Shift values between 0 and 1... hopefully
    if not fault_input.finite_fault_defined:
        return shifted_vals

    exported_fields = output.exported_fields
    gradients = (
        exported_fields.gx_field_everywhere,
        exported_fields.gy_field_everywhere,
        exported_fields.gz_field_everywhere,
    )
    if any(gradient is None for gradient in gradients):
        raise ValueError("Finite-fault projection requires scalar gradients")

    to_numpy = BackendTensor.t.to_numpy
    target_values = np.asarray(to_numpy(output.scalar_field_at_sp)).reshape(-1)
    if target_values.size != 1:
        raise ValueError("Finite-fault projection requires exactly one fault surface isovalue")

    finite_fault_scalar_np, _ = finite_fault_taper(
        finite_fault=fault_input.finite_fault,
        points=np.asarray(to_numpy(xyz_to_interpolate)),
        scalar_field_values=np.asarray(to_numpy(exported_fields.scalar_field_everywhere)),
        gradient_fields=tuple(np.asarray(to_numpy(gradient)) for gradient in gradients),
        target_scalar_value=float(target_values[0]),
        frame_indices=finite_fault_frame_indices(exported_fields, reference_size),
    )
    if isinstance(shifted_vals, np.ndarray):
        finite_fault_scalar = finite_fault_scalar_np.astype(shifted_vals.dtype, copy=False)
    else:
        finite_fault_scalar = BackendTensor.t.array(
            finite_fault_scalar_np,
            dtype=shifted_vals.dtype,
        )
    if include_raw_scalar_fields():
        output.finite_fault_scalar = finite_fault_scalar
    return shifted_vals * finite_fault_scalar


def finite_fault_frame_indices(exported_fields, reference_size: int) -> np.ndarray:
    """Indices of the points that may set a finite fault's slip frame.

    These are the fault's own surface points: they do not depend on the grid,
    so every octree level picks the same frame. Without surface points in the
    evaluated points, the whole reference set (grid included) is used.
    """
    grid_size = exported_fields._grid_size
    if grid_size is not None and grid_size < reference_size:
        sp_indices = np.arange(grid_size, reference_size)[exported_fields.slice_feature or slice(None)]
        if len(sp_indices):
            return sp_indices
    return np.arange(reference_size)


def finite_fault_taper(finite_fault, points, scalar_field_values, gradient_fields, target_scalar_value,
                       frame_indices=None, normal=None):
    """Slip multiplier of ``points`` (host NumPy) and the slip-frame normal used.

    Points are projected onto the fault surface with their own scalar and
    gradient. Without ``normal`` the frame normal is the gradient at the
    ``frame_indices`` point (default: all points) whose projection lies
    nearest the fault center.
    """
    projected_points = project_points_onto_surface(
        points=points,
        scalar_field_values=scalar_field_values,
        gradient_fields=gradient_fields,
        target_scalar_value=target_scalar_value,
    )
    if normal is None:
        frame_indices = np.arange(len(points)) if frame_indices is None else np.asarray(frame_indices)
        gradient_matrix = np.stack(gradient_fields, axis=-1)[frame_indices]
        valid_gradient = np.linalg.norm(gradient_matrix, axis=1) > 1e-12
        if not np.any(valid_gradient):
            raise ValueError("Cannot determine finite-fault frame from near-zero gradients")

        center = np.asarray(finite_fault.center)
        distances_to_center = np.linalg.norm(projected_points[frame_indices] - center, axis=1)
        center_index = np.argmin(np.where(valid_gradient, distances_to_center, np.inf))
        normal = gradient_matrix[center_index]
    return finite_fault.calculate_slip(points=projected_points, normal=normal), normal
