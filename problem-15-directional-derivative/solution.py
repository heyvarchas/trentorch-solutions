import numpy as np
from numpy.typing import ArrayLike


def solve(grad: list[float], direction: ArrayLike) -> float:
    """
    Compute the directional derivative of a scalar function at a point, given the gradient
    there and a direction. The direction does not need to have length 1.

    Returns:
        A float. A zero direction vector has no direction, so the result is `nan`.
    """
    x = np.linalg.norm(direction)
    if x==0:
        return float('nan')

    return np.matmul(grad, direction)/x
