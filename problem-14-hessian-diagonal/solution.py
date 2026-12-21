from collections.abc import Callable
from typing import Any
import numpy as np
from numpy.typing import ArrayLike


def solve(f: Callable[..., Any], x: ArrayLike, h: float = 1e-05) -> np.ndarray:
    """
    Estimate the diagonal of the Hessian of a scalar function: the second derivative along
    each coordinate axis.

    Returns:
        A NumPy array of length n. The values are finite-difference estimates, accurate to
        roughly three decimals.
    """
    out = np.array([0 for _ in range(len(x))], dtype=float)

    for j in range(len(x)):
        e = np.array([1 if i==j else 0 for i in range(len(x))])
        x = np.array(x)
        out[j] = (f(x+h*e) - 2*f(x) + f(x-h*e))/(h**2)

    return out
