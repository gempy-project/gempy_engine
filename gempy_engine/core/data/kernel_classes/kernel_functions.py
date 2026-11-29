from gempy_engine.core.backend_tensor import BackendTensor

dtype = BackendTensor.dtype

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional
import numpy as np


def _exp(values):
    return values.exp() if hasattr(values, "exp") else np.exp(values)

# ============================================================================
# NumPy implementations (always available)
# ============================================================================
def cubic_function(r, a):
    # The covariance and the evaluation only use differences of kernel values, so the constant 1
    # of the cubic cancels. Leaving it out keeps the values near r = 0 small instead of close to 1,
    # which float32 would otherwise lose to cancellation. The model does not change.
    a = float(a)
    return - 7 * (r / a) ** 2 + 35 * r ** 3 / (4 * a ** 3) - 7 * r ** 5 / (2 * a ** 5) + 3 * r ** 7 / (4 * a ** 7)


def cubic_function_p_div_r(r, a):
    a = float(a)
    return (-14 / a ** 2) + 105 * r / (4 * a ** 3) - 35 * r ** 3 / (2 * a ** 5) + 21 * r ** 5 / (4 * a ** 7)


def cubic_function_a(r, a):
    a = float(a)
    return 7 * (9 * r ** 5 - 20 * a ** 2 * r ** 3 + 15 * a ** 4 * r - 4 * a ** 5) / (2 * a ** 7)


def cubic_function_numpy(r: np.ndarray, a: float) -> np.ndarray:
    c2, c3, c5, c7 = -7.0, 8.75, -3.5, 0.75
    x = r / a
    x2 = x * x
    return 1.0 + x2 * (c2 + x * (c3 + x2 * (c5 + x2 * c7)))

def cubic_function_numpy_stable(r, a):
    x = r / a
    x2 = x * x
    # Calculate terms individually to keep magnitudes small
    return 1.0 - 7.0*x2 + 8.75*x2*x - 3.5*x2*x2*x + 0.75*x2*x2*x2*x


def cubic_function_factorized(r: np.ndarray, a: float) -> np.ndarray:
    """
    Computes the kernel using the factorized form (1-x)^4 * P(x).
    This eliminates catastrophic cancellation near r = a.
    """
    x = r / a

    # We compute (1 - x) explicitly. 
    # This term handles the decay to zero safely.
    q = 1.0 - x

    # The remaining polynomial part: (1 + 4x + 3x^2 + 0.75x^3)
    # Since all coefficients here are positive, there is NO subtraction 
    # and therefore NO cancellation error.
    poly_part = 1.0 + x * (4.0 + x * (3.0 + x * 0.75))

    return (q ** 4) * poly_part

def cubic_function_p_div_r_numpy(r: np.ndarray, a: float) -> np.ndarray:
    a_inv = 1.0 / a
    a2_inv = a_inv * a_inv
    x = r * a_inv
    x2 = x * x
    return a2_inv * (-14.0 + x * (26.25 + x2 * (-17.5 + 5.25 * x2)))


def cubic_function_a_numpy(r: np.ndarray, a: float) -> np.ndarray:
    return 7.0 * (9.0 * r ** 5 - 20.0 * (a ** 2) * (r ** 3) + 15.0 * (a ** 4) * r - 4.0 * (a ** 5)) / (2.0 * (a ** 7))


def exp_function_numpy(sq_r: np.ndarray, a: float) -> np.ndarray:
    return _exp(-(sq_r / (2.0 * a * a)))


def exp_function_p_div_r_numpy(sq_r: np.ndarray, a: float) -> np.ndarray:
    return -(1.0 / (a * a)) * _exp(-(sq_r / (2.0 * a * a)))


def exp_function_a_numpy(sq_r: np.ndarray, a: float) -> np.ndarray:
    a2 = a * a
    a4 = a2 * a2
    return (sq_r / a4 - 1.0 / a2) * _exp(-(sq_r / (2.0 * a2)))


def matern_function_5_2_numpy(r: np.ndarray, a: float) -> np.ndarray:
    s5 = 2.2360679775
    x = r / a
    s5_x = s5 * x
    poly = 1.0 + s5_x + (1.6666666667 * x * x)
    return poly * _exp(-s5_x)


def matern_function_5_2_p_div_r_numpy(r: np.ndarray, a: float) -> np.ndarray:
    s5 = 2.2360679775
    x = r / a
    term_exp = _exp(-s5 * x)
    return -5.0 * term_exp * (a + s5 * r) / (3.0 * (a * a * a))


def matern_function_5_2_a_numpy(r: np.ndarray, a: float) -> np.ndarray:
    s5 = 2.2360679775
    x = r / a
    term_exp = _exp(-s5 * x)
    poly = (a * a) + (s5 * a * r) - (5.0 * r * r)
    return -5.0 * term_exp * poly / (3.0 * (a * a * a * a))


# ============================================================================
# Kernels cut at the range
# ============================================================================
# z = r / a is clamped at 1, so beyond the range every term keeps its value at z = 1. The terms
# are written in z so that these values come out exact (-7 + 8.75 - 3.5 + 0.75 = -1,
# -14 + 26.25 - 17.5 + 5.25 = 0, 9 - 20 + 15 - 4 = 0): the derivatives are exactly 0 there.

def _clamp_to_range(z):
    """min(z, 1) elementwise for z >= 0: numpy arrays, torch tensors and pykeops LazyTensors."""
    # Integer bounds: pykeops encodes them as ClampInt; torch and numpy clamp exactly.
    return z.clamp(0, 1) if hasattr(z, "clamp") else np.clip(z, 0, 1)


def cubic_cut_function(r, a):
    # The cubic without its constant 1 (as cubic_function) for r < a. It reaches -1 at r = a with
    # its first three derivatives 0 and stays there: 1 + C is the compactly supported cubic
    # covariance, which the uncut polynomial is not once the range is below the data distances.
    a = float(a)
    z = _clamp_to_range(r / a)
    z2 = z * z
    return -7 * z2 + 8.75 * z2 * z - 3.5 * z2 * z2 * z + 0.75 * z2 * z2 * z2 * z


def cubic_cut_function_p_div_r(r, a):
    a = float(a)
    z = _clamp_to_range(r / a)
    z2 = z * z
    return (-14 + 26.25 * z - 17.5 * z * z2 + 5.25 * z * z2 * z2) / (a * a)


def cubic_cut_function_a(r, a):
    a = float(a)
    z = _clamp_to_range(r / a)
    z2 = z * z
    return 3.5 * (9 * z * z2 * z2 - 20 * z * z2 + 15 * z - 4) / (a * a)


# Wendland C4 (psi_{3,2}, positive definite in up to 3D): (1-z)^6 (35 z^2 + 18 z + 3) / 3 for z < 1,
# 0 beyond, in product form. Every term carries (1-z)^4 or more, so it and its first two
# derivatives are 0 at the range. 56/3 = 18.666666666666668 as in native.

def wendland_c4_function(r, a):
    a = float(a)
    z = _clamp_to_range(r / a)
    u = 1 - z
    u2 = u * u
    # 3.0, not 3: pykeops turns an integer divisor into a rational constant evaluated in float32 (1e-8 off).
    return u2 * u2 * u2 * (35 * z * z + 18 * z + 3) / 3.0


def wendland_c4_function_p_div_r(r, a):
    a = float(a)
    z = _clamp_to_range(r / a)
    u = 1 - z
    u2 = u * u
    return -18.666666666666668 * u2 * u2 * u * (5 * z + 1) / (a * a)


def wendland_c4_function_a(r, a):
    a = float(a)
    z = _clamp_to_range(r / a)
    u = 1 - z
    u2 = u * u
    return -18.666666666666668 * u2 * u2 * (1 + 4 * z - 35 * z * z) / (a * a)


# ============================================================================
# Denominator of the orientation-orientation term
# ============================================================================
# The gradient covariance has the term h_u h_v (C''(r) - C'(r)/r) / r^2. Its
# numerator vanishes like r^2 at r = 0, so the exact r^2 is safe. Each rule gets
# the kernel's own distance: sqrt(d^2 + 1e-10) when consume_sq_distance is
# False, the plain d^2 when it is True. Plain operators only, so pykeops
# LazyTensors work in SYMBOLIC mode.

def cubic_orientation_denominator(r):
    # Kept as it was: the cubic term vanishes at r = 0 and its results must not move.
    return r ** 2 + 1e-5


def matern_5_2_orientation_denominator(r):
    # r is sqrt(d^2 + 1e-10), so r^2 is already bounded away from zero.
    return r ** 2


def wendland_c4_orientation_denominator(r):
    # Smooth at the origin like Matern 5/2: the exact r^2 (r = sqrt(d^2 + 1e-10)).
    # The term tends to 560 (1 - z)^4 / a^4.
    return r ** 2


def exponential_orientation_denominator(sq_r):
    # The exponential consumes d^2, so its distance is the squared one.
    return sq_r + 1e-10


# ============================================================================
# KernelFunction with dual-backend support
# ============================================================================

@dataclass
class KernelFunction:
    base_function: Callable
    derivative_div_r: Callable
    second_derivative: Callable
    consume_sq_distance: bool
    _kernel_name: str = ""  # Used for torch lookup
    orientation_denominator: Callable = cubic_orientation_denominator  # r^2 of the orientation-orientation term


class AvailableKernelFunctions(Enum):
    cubic = KernelFunction(
        cubic_function,
        cubic_function_p_div_r,
        cubic_function_a,
        consume_sq_distance=False, 
        _kernel_name='cubic',
        orientation_denominator=cubic_orientation_denominator
    )
    exponential = KernelFunction(
        exp_function_numpy, exp_function_p_div_r_numpy, exp_function_a_numpy,
        consume_sq_distance=True, _kernel_name='exponential',
        orientation_denominator=exponential_orientation_denominator
    )
    matern_5_2 = KernelFunction(
        matern_function_5_2_numpy, matern_function_5_2_p_div_r_numpy, matern_function_5_2_a_numpy,
        consume_sq_distance=False, _kernel_name='matern_5_2',
        orientation_denominator=matern_5_2_orientation_denominator
    )
    # The cubic held at its range value beyond the range; it keeps the cubic's orientation term.
    cubic_cut = KernelFunction(
        cubic_cut_function, cubic_cut_function_p_div_r, cubic_cut_function_a,
        consume_sq_distance=False, _kernel_name='cubic_cut',
        orientation_denominator=cubic_orientation_denominator
    )
    # Compactly supported Wendland C4; needs the exact orientation term to stay positive definite.
    wendland_c4 = KernelFunction(
        wendland_c4_function, wendland_c4_function_p_div_r, wendland_c4_function_a,
        consume_sq_distance=False, _kernel_name='wendland_c4',
        orientation_denominator=wendland_c4_orientation_denominator
    )
