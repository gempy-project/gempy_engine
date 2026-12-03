from typing import Literal

from pydantic import BaseModel

MicroKernelType = Literal["exponential", "matern_3_2", "matern_5_2"]


class MicroAnisotropicOptions(BaseModel):
    """Settings of the fine (micro-point) correction fitted on top of a stack's coarse field.

    Defaults: Matern 3/2 with a nugget of 1e-6 on every fine row (contacts and preserved coarse points). In the
    conditioning study (experiment V7) this pair kept the float32 gain on all tested models and stayed smooth;
    Matern 5/2 with nugget 0 failed in float32 with hundreds of micro points.

    ``kernel_range`` multiplies each point's support matrix, so the support radius is in the units of the
    supports the caller provides. A radius relative to the point spacing (about 4 x the median spacing worked
    best) is the caller's job: the engine has no spacing-relative option.

    ``align_to_macro`` turns each support to the local coarse gradient. Where the coarse normals vary inside a
    support, the fine design becomes non-symmetric and can get eigenvalues with negative real part; the fit then
    warns (``micro_fit_invalid``). Round (isotropic) supports are not affected by the alignment.
    """
    enabled: bool = False
    align_to_macro: bool = True
    kernel_range: float = 1.0                    # range for the micro kernel (scales the per-point supports)
    kernel_type: MicroKernelType = "matern_3_2"  # kernel function for micro solve + eval
    nugget: float = 1e-6                         # diagonal nugget for the micro solve (contacts and preserved points)
    preserve_macro_points: bool = True           # include macro SP as zero-residual constraints
    strength: float = 1.0                        # global strength multiplier (1.0 = full correction)
