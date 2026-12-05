"""Fit and apply stack-local authored micro contacts without changing macro solves."""
import warnings

import numpy as np

from gempy_engine.config import AvailableBackends
from gempy_engine.core.backend_tensor import BackendTensor
from gempy_engine.core.data.micro_points import MicroCorrection, MicroPointResults
from .micro_anisotropic_evaluator import build_micro_design_matrix, evaluate_micro_values_and_gradient


def align_micro_matrices(micro, gradients):
    """Align world support z to the uncorrected macro normal, retaining world radii."""
    is_torch = BackendTensor.engine_backend is AvailableBackends.PYTORCH
    if is_torch:
        import torch
        tensor = lambda value: torch.as_tensor(value, dtype=gradients.dtype, device=gradients.device)
        linalg = torch.linalg
        cross = torch.linalg.cross
        stack = torch.stack
        where = torch.where
    else:
        tensor = np.asarray
        linalg = np.linalg
        cross = np.cross
        stack = np.stack
        where = np.where

    matrices = tensor(micro.anisotropy_matrices)
    a = tensor(micro.support_to_engine) if micro.support_to_engine is not None else tensor(np.eye(3))
    basis = linalg.inv(a) @ linalg.inv(matrices)
    radii = linalg.vector_norm(basis, dim=1) if is_torch else linalg.norm(basis, axis=1)
    world_gradient = gradients @ a
    norm = linalg.vector_norm(world_gradient, dim=1, keepdim=True) if is_torch else linalg.norm(world_gradient, axis=1, keepdims=True)
    valid = norm > 1e-12
    z = world_gradient / where(valid, norm, tensor(1.))
    z = where(valid, z, tensor([0., 0., 1.]))
    reference = where(abs(z[:, :1]) < 0.9, tensor([1., 0., 0.]), tensor([0., 1., 0.]))
    x = cross(reference, z)
    x = x / (linalg.vector_norm(x, dim=1, keepdim=True) if is_torch else linalg.norm(x, axis=1, keepdims=True))
    y = cross(z, x)
    frame = stack((x, y, z), dim=-1) if is_torch else stack((x, y, z), axis=-1)
    aligned = linalg.inv(a @ (frame * radii[:, None, :]))
    return where(valid[:, :, None], aligned, matrices)


def micro_evaluation_options(options, interpolation_input):
    """Request macro gradients locally without modifying caller-visible options."""
    micro = interpolation_input.micro_points
    if (micro is None or not len(micro.points) or not options.micro_options.enabled
            or not options.micro_options.align_to_macro or options.compute_scalar_gradient):
        return options
    updated = options.model_copy(deep=True)
    updated.evaluation_options.compute_scalar_gradient = True
    return updated


# Fit checks (conditioning study, experiment V7). The same rules live in gempy_native/micro.py.
# micro_fit_spiky: max |w| over the coarse field's spread at the data. Calibrated in task 12B on the V7 cases:
# judged-good fits reach 5e3, the broken Weisweiler fine fit without its shared locations 1.6e4 to 3.1e4.
MICRO_SPIKY_RATIO = 1e4
MICRO_EIGENVALUE_LIMIT = 2000   # centres; above this the eigenvalues are not computed (O(n^3), ~1 s at 2000)
_ROUNDING_FACTOR = 10.          # negative real parts within 10 eps ||K||_F are rounding, not an invalid design


def micro_fit_health(design, weights, data_values, eps):
    """Health of a fitted micro system, in float64 on the host.

    design: the fine design with its nugget diagonal (non-symmetric when the supports differ); weights: the
    applied fine weights; data_values: the coarse field at the stack's coarse points and micro contacts;
    eps: machine epsilon of the dtype the design was computed in.

    ``invalid``: the design has eigenvalues with negative real part beyond rounding. Every real part is at least
    the smallest eigenvalue of the symmetric part, so a Cholesky of (K + K^T)/2 + tol I that succeeds proves the
    design valid; only when it fails are the eigenvalues computed. Above MICRO_EIGENVALUE_LIMIT centres neither runs.
    ``spiky``: the largest |w| over the coarse field's spread (max - min) at the data points exceeds
    MICRO_SPIKY_RATIO. A spread below sqrt(eps) max(1, max |data|) is noise (a one-surface stack the coarse field
    already fits) and is raised to that floor, so noise in the residuals does not warn. On a one-surface
    stack the spread is that of the residuals, so the ratio is the fit's amplification of them. Faults in the stack
    widen the spread and lower the ratio. ``weights_l1`` stays in the result as information.
    """
    n = len(design)
    tolerance = _ROUNDING_FACTOR * eps * float(np.linalg.norm(design))
    health = dict(centers=n, eigenvalues_checked=True, negative_eigenvalues=0, min_real_eigenvalue=None,
                  weights_l1=float(np.abs(weights).sum()),
                  weights_max=float(np.abs(weights).max()) if len(weights) else 0.,
                  field_spread=float(np.ptp(data_values)) if len(data_values) else 0.,
                  spread_ratio=None, invalid=False, spiky=False)
    if n > MICRO_EIGENVALUE_LIMIT:
        health["eigenvalues_checked"] = False  # skipped outright: no O(n^3) work and no n x n temporaries
    else:
        try:
            np.linalg.cholesky(0.5 * (design + design.T) + tolerance * np.eye(n))
        except np.linalg.LinAlgError:
            real = np.linalg.eigvals(design).real
            health.update(negative_eigenvalues=int((real < -tolerance).sum()), min_real_eigenvalue=float(real.min()))
            health["invalid"] = health["negative_eigenvalues"] > 0
    spread = 0.
    if len(data_values):  # the spread at the data, or the noise floor if it is below that
        spread = max(health["field_spread"], np.sqrt(eps) * max(1., float(np.abs(data_values).max())))
    if np.isfinite(spread) and spread > 0:
        health["spread_ratio"] = health["weights_max"] / spread
        health["spiky"] = health["spread_ratio"] > MICRO_SPIKY_RATIO
    if (health["invalid"] or health["spiky"]) and n <= MICRO_EIGENVALUE_LIMIT:
        health["condition_number"] = float(np.linalg.cond(design))  # information only, and only when warning
    return health


def warn_micro_fit_health(health, stack_index=None):
    """Warn with stable prefixes ``micro_fit_invalid`` / ``micro_fit_spiky``; the condition number is information."""
    if not (health["invalid"] or health["spiky"]):
        return
    where = "" if stack_index is None else f" on stack {stack_index}"
    condition = ""
    if "condition_number" in health:
        condition = f"; condition number {health['condition_number']:.3g} (information only)"
    if health["invalid"]:
        warnings.warn(f"micro_fit_invalid: the micro-point design{where} has {health['negative_eigenvalues']} "
                      f"eigenvalues with negative real part (smallest {health['min_real_eigenvalue']:.3g}, "
                      f"{health['centers']} centres). Aligned supports whose orientation varies inside a support make "
                      f"the fine system invalid; use round supports, a smaller radius or align_to_macro=False"
                      f"{condition}.", RuntimeWarning, stacklevel=3)
    if health["spiky"]:
        warnings.warn(f"micro_fit_spiky: the largest micro-point weight{where} is {health['spread_ratio']:.3g} times "
                      f"the coarse field's spread at the data ({health['centers']} centres); the correction may spike "
                      f"between the points. Look for points very close together (above all of different surfaces), "
                      f"or use a smaller radius{condition}.", RuntimeWarning, stacklevel=3)


def fit_micro_correction(interpolation_input, macro_values, options, surface_sizes, macro_gradients=None):
    micro = interpolation_input.micro_points
    settings = options.micro_options
    if not settings.enabled or micro is None or not len(micro.points):
        return None
    if (not np.isfinite(settings.kernel_range) or settings.kernel_range <= 0
            or not np.isfinite(settings.nugget) or settings.nugget < 0):
        raise ValueError("micro kernel_range must be positive and nuggets nonnegative and finite")

    is_torch = BackendTensor.engine_backend is AvailableBackends.PYTORCH
    if is_torch:
        import torch
    solve_error = torch.linalg.LinAlgError if is_torch else np.linalg.LinAlgError
    def tensor(value):
        return torch.as_tensor(value, dtype=macro_values.dtype, device=macro_values.device) if is_torch else np.asarray(value)

    macro_points = tensor(interpolation_input.surface_points.sp_coords)
    points = tensor(micro.points)
    matrices = tensor(micro.anisotropy_matrices)
    if settings.align_to_macro:
        if macro_gradients is None:
            raise ValueError("Aligned micro contacts require macro gradients")
        matrices = align_micro_matrices(micro, macro_gradients)
    if is_torch and isinstance(surface_sizes, torch.Tensor):
        # Surface counts are integer metadata, not part of the differentiable fit.
        sizes = surface_sizes.cpu().tolist()
    else:
        sizes = np.asarray(surface_sizes, dtype=int).tolist()
    if not sizes or sum(sizes) != len(macro_points):
        raise ValueError("Micro targets require the stack's surface point counts")

    macro_sp = macro_values[interpolation_input.grid.len_all_grids:interpolation_input.macro_reference_size]
    macro_sp = macro_sp[interpolation_input.slice_feature]
    contact_values = macro_values[interpolation_input.micro_slice][interpolation_input.micro_indices]
    chunks = macro_sp.split(sizes) if is_torch else np.split(macro_sp, np.cumsum(sizes)[:-1])
    # ExportedFields uses the first macro point of each surface as its reference.
    surface_isovalues = (torch.stack([chunk[0] for chunk in chunks]) if is_torch
                        else np.array([chunk[0] for chunk in chunks]))
    residuals = surface_isovalues[micro.surface_indices] - contact_values

    centers = points
    if settings.preserve_macro_points:
        # Nearest-center assignment is discrete; gradients flow through selected coordinates and metrics.
        nearest = (torch.cdist(macro_points, points).argmin(dim=1) if is_torch else
                   np.sum((macro_points[:, None] - points[None]) ** 2, axis=2).argmin(axis=1))
        centers = torch.cat((points, macro_points)) if is_torch else np.vstack((points, macro_points))
        matrices = torch.cat((matrices, matrices[nearest])) if is_torch else np.concatenate((matrices, matrices[nearest]))
    design = build_micro_design_matrix(centers, centers, matrices, settings.kernel_range, settings.kernel_type)
    diagonal = tensor(micro.nuggets) + settings.nugget
    if settings.preserve_macro_points:
        # The global nugget goes on the preserved rows too, or two coarse points at one location give
        # equal rows and a singular system. Per-contact nuggets stay on the contact rows.
        diagonal = (torch.cat((diagonal, macro_values.new_zeros(len(macro_points)) + settings.nugget)) if is_torch else
                    np.concatenate((diagonal, np.zeros(len(macro_points)) + settings.nugget)))
    design = design + (torch.diag(diagonal) if is_torch else np.diag(diagonal))
    rhs = (torch.cat((residuals, macro_values.new_zeros(len(macro_points)))) if is_torch and settings.preserve_macro_points
           else np.concatenate((residuals, np.zeros(len(macro_points)))) if settings.preserve_macro_points else residuals)
    try:
        fitted = torch.linalg.solve(design, rhs) if is_torch else np.linalg.solve(design, rhs)
    except solve_error:
        fitted = torch.linalg.lstsq(design, rhs).solution if is_torch else np.linalg.lstsq(design, rhs, rcond=None)[0]
        warnings.warn("Micro-point system is singular; using least-squares fit", RuntimeWarning, stacklevel=2)
    if not (torch.isfinite(fitted).all() if is_torch else np.isfinite(fitted).all()):
        raise ValueError("Micro-point fit produced non-finite weights")
    host = (lambda value: value.detach().cpu().double().numpy()) if is_torch else (lambda value: np.asarray(value, dtype=np.float64))
    eps = float(torch.finfo(macro_values.dtype).eps if is_torch else np.finfo(macro_values.dtype).eps)
    warn_micro_fit_health(micro_fit_health(host(design), host(fitted * settings.strength),
                                           np.concatenate((host(macro_sp), host(contact_values))), eps))
    return MicroCorrection(centers, matrices, fitted * settings.strength, settings.kernel_range,
                           settings.kernel_type, surface_isovalues,
                           gradient_scale=1.0 / options.kernel_options.gi_res)


def fit_micro_fields(interpolation_input, fields, options, surface_sizes, xyz, publish_gradients):
    """Keep contact gradients uncorrected and publish only authored aligned rows."""
    micro = interpolation_input.micro_points
    aligned = micro is not None and len(micro.points) and options.micro_options.enabled and options.micro_options.align_to_macro
    gradients = None
    if aligned:
        rows = interpolation_input.micro_slice
        indices = interpolation_input.micro_indices
        gradients = BackendTensor.t.stack((fields.gx_field_everywhere[rows][indices],
                                           fields.gy_field_everywhere[rows][indices],
                                           fields.gz_field_everywhere[rows][indices]), axis=1)
    correction = fit_micro_correction(interpolation_input, fields.scalar_field_everywhere,
                                      options, surface_sizes, gradients)
    if aligned:
        fields.micro_point_results = MicroPointResults(interpolation_input.micro_indices.copy(), gradients,
                                                        correction.matrices[:len(micro.points)])
    apply_micro_correction(fields, xyz, correction)
    fields.micro_correction = correction
    if not publish_gradients:
        fields._gx_field = fields._gy_field = fields._gz_field = None


def apply_micro_correction(fields, xyz, correction: MicroCorrection | None):
    if correction is None:
        return fields
    values, grad = evaluate_micro_values_and_gradient(
        xyz, correction.points, correction.weights, correction.matrices,
        correction.kernel_range, correction.kernel_type,
        compute_gradient=fields.gx_field_everywhere is not None,
    )
    scalar = fields.scalar_field_everywhere
    if scalar is not None:  # Gradient-only evaluations have no scalar to correct.
        fields._scalar_field = scalar + (values.astype(scalar.dtype) if isinstance(scalar, np.ndarray) else values)
    if correction.surface_isovalues is not None:
        # Keep segmentation and extraction on the fitted targets even if macro points move.
        fields.scalar_field_at_surface_points = correction.surface_isovalues
    if fields.gx_field_everywhere is not None:
        grad = grad * correction.gradient_scale
        if isinstance(fields.gx_field_everywhere, np.ndarray):
            grad = grad.astype(fields.gx_field_everywhere.dtype)
        fields._gx_field = fields.gx_field_everywhere + grad[:, 0]
        fields._gy_field = fields.gy_field_everywhere + grad[:, 1]
        if fields.gz_field_everywhere is not None:
            fields._gz_field = fields.gz_field_everywhere + grad[:, 2]
    return fields
