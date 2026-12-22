import numpy as np
from numpy.typing import ArrayLike


def solve(a: ArrayLike, b: ArrayLike) -> float:
    """
    Compute the observed difference between the means of two samples, bar a-bar b. The
    samples may have different lengths.

    Returns:
        The difference as a Python float (positive when `a` has the larger mean).
    """
    if not (len(a) and len(b)):
        return float('nan')
    return sum(a)/len(a) - sum(b)/len(b)
