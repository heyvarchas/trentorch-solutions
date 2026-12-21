from collections.abc import Callable
from typing import Any
import numpy as np
from numpy.typing import ArrayLike


def solve(f: Callable[..., Any], x: ArrayLike, h: float = 1e-05) -> np.ndarray:
    """
    Estimate the Jacobian of a vector-valued function f:R^n -> R^m at a point, one column at
    a time, with centered finite differences.

    Returns:
        An m x n NumPy array whose entry (i, j) approximates d f_i/d x_j.
    """
    out = np.zeros((len(f(x)), len(x)))

    for i in range(len(f(x))):
        for j in range(len(x)):
            out[i][j] = (f(np.array(x)+h*np.array([1 if h==j else 0 for h in range(len(x))]))[i] - f(np.array(x) - h*np.array([1 if h==j else 0 for h in range(len(x))]))[i])/(2*h)

    return out
