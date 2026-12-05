import copy
import time
from dataclasses import replace
from typing import Optional, Any

import numpy as np

from ..dual_contouring.multi_scalar_dual_contouring import dual_contouring_multi_scalar
from ..dual_contouring import multi_scalar_dual_contouring as dc_dispatch
from ..interp_single.interp_features import interpolate_n_octree_levels, OctreeLevelCallback
from ...config import NOT_MAKE_INPUT_DEEP_COPY, AvailableBackends, DualContouringOverlap, resolve_dual_contouring_overlap
from ...core.backend_tensor import BackendTensor
from ...core.data import InterpolationOptions
from ...core.data.dual_contouring_mesh import DualContouringMesh
from ...core.data.geophysics_input import GeophysicsInput
from ...core.data.input_data_descriptor import InputDataDescriptor
from ...core.data.interp_output import InterpOutput
from ...core.data.interpolation_input import InterpolationInput
from ...core.data.octree_level import OctreeLevel
from ...core.data.solutions import Solutions
from ...core.data.stack_relation_type import StackRelationType
from ...core.data.stacks_structure import StacksStructure
from ...core.utils import gempy_profiler_decorator
from ...core.exceptions import GemPyEngineInputError
from ...core.data.options.temp_interpolation_values import TempInterpolationValues
from ...modules.data_preprocess.micro_points import prepare_micro_points
from ...modules.geophysics.fw_gravity import compute_gravity
from ...modules.geophysics.fw_magnetic import compute_tmi
from ...modules.weights_cache.weights_cache_interface import WeightCache


@gempy_profiler_decorator
def compute_model(interpolation_input: InterpolationInput, options: InterpolationOptions,
                  data_descriptor: InputDataDescriptor, *, geophysics_input: Optional[GeophysicsInput] = None,
                  on_octree_level: Optional[OctreeLevelCallback] = None) -> Solutions:
    data_descriptor = _private_fault_relations(data_descriptor)
    if options.mesh_extraction and resolve_dual_contouring_overlap(
            options.evaluation_options.mesh_extraction_overlap, dc_dispatch.DUAL_CONTOURING_VERTEX_OVERLAP
    ) in (DualContouringOverlap.joint, DualContouringOverlap.joint_contacts):
        interpolation_input, data_descriptor = _isolate_fault_buffers(interpolation_input, data_descriptor)
    # Octree progress and cache timestamps belong to this computation. Keeping
    # them on a shared options object lets concurrent requests change each
    # other's active octree level.
    options = options.model_copy(update={"temp_interpolation_values": TempInterpolationValues()})
    try:
        WeightCache.initialize_cache_dir()
        options.temp_interpolation_values.start_computation_ts = int(time.time())

        # ! If we inline this it seems the deepcopy does not work
        if BackendTensor.engine_backend is not AvailableBackends.PYTORCH and NOT_MAKE_INPUT_DEEP_COPY is False:
            interpolation_input = copy.deepcopy(interpolation_input)

        # Check input is valid
        _check_input_validity(interpolation_input, options, data_descriptor)  # TODO

        prepare_micro_points(interpolation_input, options, data_descriptor.stack_structure)

        output: list[OctreeLevel] = interpolate_n_octree_levels(
            interpolation_input=interpolation_input,
            options=options,
            data_descriptor=data_descriptor,
            on_octree_level=on_octree_level
        )
        # region Geophysics
        # ---------------------

        gravity = None
        magnetics = None
        if geophysics_input is not None:
            gravity, magnetics = _compute_geophysics(geophysics_input, output)

        # endregion

        meshes: Optional[list[DualContouringMesh]] = None
        if options.mesh_extraction:
            meshes: list[DualContouringMesh] = dual_contouring_multi_scalar(
                data_descriptor=data_descriptor,
                interpolation_input=interpolation_input,
                options=options,
                octree_list=output[:options.number_octree_levels_surface]
            )

        solutions = Solutions(
            octrees_output=output,
            dc_meshes=meshes,
            fw_gravity=gravity,
            fw_magnetics=magnetics,
            block_solution_type=options.block_solutions_type
        )
        stacks = getattr(data_descriptor, "stack_structure", None)
        solutions.faults_relations = getattr(stacks, "faults_relations", None)

        if options.debug:
            solutions.debug_input_data["stack_interpolation_input"] = interpolation_input
    except Exception as e:
        raise e
    finally:
        options.temp_interpolation_values.start_computation_ts = -1
        WeightCache.clear_cache()
        BackendTensor.clear_gpu_memory()

    return solutions


def _compute_geophysics(geophysics_input: GeophysicsInput, output: list[OctreeLevel]) -> tuple[Any, Any]:
    first_level_last_field: InterpOutput = output[0].outputs[-1]

    # Gravity (optional)
    if getattr(geophysics_input, 'tz', None) is not None and getattr(geophysics_input, 'densities', None) is not None:
        gravity = compute_gravity(
            geophysics_input=geophysics_input,
            root_ouput=first_level_last_field
        )
    else:
        gravity = None

    # Magnetics (optional)
    try:
        if getattr(geophysics_input, 'magnetics_input', None) is not None:
            magnetics = compute_tmi(
                geophysics_input=geophysics_input.magnetics_input,
                root_output=first_level_last_field
            )
        else:
            magnetics = None
    except Exception:
        # Keep gravity working even if magnetics paths are incomplete
        magnetics = None
    return gravity, magnetics


def _stack_uses_external_function(stack_structure, stack_index: int) -> bool:
    if stack_structure is None or stack_structure.interp_functions_per_stack is None:
        return False
    if stack_index >= len(stack_structure.interp_functions_per_stack):
        return False
    return stack_structure.interp_functions_per_stack[stack_index] is not None


def _check_input_validity(interpolation_input: InterpolationInput, options: InterpolationOptions, data_descriptor: InputDataDescriptor):
    # 1. Check internal consistency of InterpolationInput
    # 1.1 Orientations: dip_positions and dip_gradients must have same number of items
    if interpolation_input.orientations.dip_positions.shape[0] != interpolation_input.orientations.dip_gradients.shape[0]:
        raise GemPyEngineInputError(
            f"Consistency Error: Orientations dip_positions ({interpolation_input.orientations.dip_positions.shape[0]}) "
            f"and dip_gradients ({interpolation_input.orientations.dip_gradients.shape[0]}) must have the same number of items."
        )
    if (
        interpolation_input.orientations.dip_positions.ndim != 2
        or interpolation_input.orientations.dip_positions.shape[1] != options.kernel_options.number_dimensions
    ):
        raise GemPyEngineInputError(
            "Consistency Error: Orientation coordinate dimensionality must match kernel_options.number_dimensions."
        )
    if (
        interpolation_input.orientations.dip_gradients.ndim != 2
        or interpolation_input.orientations.dip_gradients.shape[1] != options.kernel_options.number_dimensions
    ):
        raise GemPyEngineInputError(
            "Consistency Error: Orientation gradient dimensionality must match kernel_options.number_dimensions."
        )
    if (
        interpolation_input.surface_points.sp_coords.ndim != 2
        or interpolation_input.surface_points.sp_coords.shape[1] != options.kernel_options.number_dimensions
    ):
        raise GemPyEngineInputError(
            "Consistency Error: Surface-point coordinate dimensionality must match kernel_options.number_dimensions."
        )
    _validate_nugget(
        interpolation_input.orientations.nugget_effect_grad,
        interpolation_input.orientations.n_items,
        "orientation",
        allow_negative=options.kernel_options.optimizing_condition_number,
    )
    _validate_nugget(
        interpolation_input.surface_points.nugget_effect_scalar,
        interpolation_input.surface_points.n_points,
        "surface-point",
        allow_negative=options.kernel_options.optimizing_condition_number,
    )

    # 2. Check consistency with TensorsStructure
    # 2.1 Total surface points consistency
    expected_sp_count = data_descriptor.tensors_structure.number_of_points_per_surface.sum()
    actual_sp_count = interpolation_input.surface_points.n_points
    if expected_sp_count != actual_sp_count:
        raise GemPyEngineInputError(
            f"Consistency Error: Total surface points in InterpolationInput ({actual_sp_count}) "
            f"does not match the sum of points in TensorsStructure ({expected_sp_count})."
        )

    # 3. Check consistency with StacksStructure
    if data_descriptor.stack_structure is not None:
        ss = data_descriptor.stack_structure

        # 3.1 Total orientations consistency
        expected_orientations_count = ss.number_of_orientations_per_stack.sum()
        actual_orientations_count = interpolation_input.orientations.n_items
        if expected_orientations_count != actual_orientations_count:
            raise GemPyEngineInputError(
                f"Consistency Error: Total orientations in InterpolationInput ({actual_orientations_count}) "
                f"does not match the sum of orientations in StacksStructure ({expected_orientations_count})."
            )

        # 3.2 Total surface points in StacksStructure vs TensorsStructure
        expected_sp_from_stacks = ss.number_of_points_per_stack.sum()
        if expected_sp_from_stacks != expected_sp_count:
            raise GemPyEngineInputError(
                f"Consistency Error: Total points in StacksStructure ({expected_sp_from_stacks}) "
                f"does not match the total points in TensorsStructure ({expected_sp_count})."
            )

        # 3.3 Total surfaces in StacksStructure vs TensorsStructure
        expected_surfaces_from_stacks = 0
        for i, n_surfaces in enumerate(ss.number_of_surfaces_per_stack):
            if _stack_uses_external_function(ss, i) and ss.number_of_points_per_stack[i] == 0:
                continue
            expected_surfaces_from_stacks += n_surfaces
        actual_surfaces_count = data_descriptor.tensors_structure.n_surfaces
        if expected_surfaces_from_stacks != actual_surfaces_count:
            raise GemPyEngineInputError(
                f"Consistency Error: Total surfaces in StacksStructure ({expected_surfaces_from_stacks}) "
                f"does not match the number of surfaces in TensorsStructure ({actual_surfaces_count}).",
                reason="surface_without_points", context={"stack_surfaces": int(expected_surfaces_from_stacks), "surfaces_with_points": int(actual_surfaces_count)}
            )

        # 3.4 Each stack must have at least one surface point (unless backed by an external function)
        zero_point_stacks = np.where(ss.number_of_points_per_stack == 0)[0]
        for stack_index in zero_point_stacks:
            if not _stack_uses_external_function(ss, stack_index):
                raise GemPyEngineInputError(
                    f"Validation Error: Stack {stack_index} has no surface points. "
                    f"Each stack must have at least one surface point, unless it uses an external interpolation function.",
                    reason="missing_surface_points", context={"stack_index": int(stack_index)}
                )

        # 3.5 Each stack must have at least one orientation (unless backed by an external function)
        zero_ori_stacks = np.where(ss.number_of_orientations_per_stack == 0)[0]
        for stack_index in zero_ori_stacks:
            if not _stack_uses_external_function(ss, stack_index):
                raise GemPyEngineInputError(
                    f"Validation Error: Stack {stack_index} has no orientations. "
                    f"Each stack must have at least one orientation, unless it uses an external interpolation function.",
                    reason="missing_orientations", context={"stack_index": int(stack_index)}
                )

        # 3.6 A fault cannot be defined by an external function
        for stack_index, relation in enumerate(ss.masking_descriptor):
            if relation is StackRelationType.FAULT and _stack_uses_external_function(ss, stack_index):
                raise GemPyEngineInputError(
                    f"Validation Error: Fault stack {stack_index} cannot use an external interpolation function.",
                    reason="external_function_fault", context={"stack_index": int(stack_index)}
                )

        # 3.7 Finite-fault definitions belong to single-surface fault stacks
        if ss.faults_input_data is not None:
            if len(ss.faults_input_data) != ss.n_stacks:
                raise GemPyEngineInputError(
                    "Validation Error: faults_input_data must contain one entry per stack."
                )
            for stack_index, fault_data in enumerate(ss.faults_input_data):
                if fault_data is None or not fault_data.finite_fault_defined:
                    continue
                if ss.masking_descriptor[stack_index] is not StackRelationType.FAULT:
                    raise GemPyEngineInputError(
                        f"Validation Error: Finite-fault definition on stack {stack_index} requires a FAULT stack.",
                        reason="finite_fault_on_non_fault_group", context={"stack_index": int(stack_index)}
                    )
                if ss.number_of_surfaces_per_stack[stack_index] != 1:
                    raise GemPyEngineInputError(
                        f"Validation Error: Finite-fault stack {stack_index} must contain exactly one surface.",
                        reason="finite_fault_multiple_surfaces", context={"stack_index": int(stack_index)}
                    )

    # 4. Check surfaces consistency
    # 4.1 Each surface must have at least one surface point
    if (data_descriptor.tensors_structure.number_of_points_per_surface == 0).any():
        surface_index = np.where(data_descriptor.tensors_structure.number_of_points_per_surface == 0)[0][0]
        raise GemPyEngineInputError(
            f"Validation Error: Surface {surface_index} has no surface points. "
            f"Each surface must have at least one surface point.",
            reason="surface_without_points", context={"surface_index": int(surface_index)}
        )


def _validate_nugget(nugget, expected_size: int, name: str, allow_negative: bool):
    values = np.asarray(BackendTensor.t.to_numpy(nugget))
    if values.ndim != 1 or values.shape[0] != expected_size:
        raise GemPyEngineInputError(
            f"Validation Error: {name} nugget must have shape ({expected_size},), got {values.shape}.",
            reason="invalid_nugget", context={"kind": name}
        )
    if not np.isfinite(values).all():
        raise GemPyEngineInputError(f"Validation Error: {name} nugget values must be finite.", reason="invalid_nugget", context={"kind": name})
    if not allow_negative and (values < 0).any():
        raise GemPyEngineInputError(f"Validation Error: {name} nugget values must be non-negative.", reason="invalid_nugget", context={"kind": name})


def _private_fault_relations(data_descriptor: InputDataDescriptor) -> InputDataDescriptor:
    """A descriptor whose fault relations this computation may change.

    The solve drops the relations of faults that leave all of a stack's data on one
    side (``_aux_faults_ops._drop_one_sided_relations``); the caller's matrix stays as
    it was.
    """
    if not isinstance(getattr(data_descriptor, "stack_structure", None), StacksStructure):
        return data_descriptor
    stacks = copy.copy(data_descriptor.stack_structure)
    relations = stacks.faults_relations
    if relations is not None:
        # copy.copy of a torch tensor shares its storage; clone it so the drop does not reach the caller's matrix.
        stacks.faults_relations = relations.clone() if hasattr(relations, "clone") else copy.copy(relations)
    stacks.fault_side_checks = set()
    return replace(data_descriptor, stack_structure=stacks)


def _isolate_fault_buffers(interpolation_input: InterpolationInput, data_descriptor: InputDataDescriptor):
    """Private fault buffers for joint extraction, which re-reads them after the solve.

    Fault preprocessing fills mutable buffers even when the full input copy is
    disabled or skipped to preserve a Torch autograd graph.
    """
    stacks = copy.copy(data_descriptor.stack_structure)
    if stacks.faults_input_data is not None:
        stacks.faults_input_data = copy.deepcopy(stacks.faults_input_data)
    data_descriptor = replace(data_descriptor, stack_structure=stacks)
    if interpolation_input._fault_values is not None:
        interpolation_input = copy.copy(interpolation_input)
        interpolation_input._fault_values = copy.deepcopy(interpolation_input._fault_values)
    return interpolation_input, data_descriptor
