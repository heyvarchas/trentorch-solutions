import numpy as np
from numpy.typing import ArrayLike


def solve(A: ArrayLike, x: ArrayLike, b: ArrayLike) -> np.ndarray:
    """
    Return the gradient of the quadratic function f(x)=1/2 x^T A x+b^T x. The matrix A does
    not have to be symmetric.

    Returns:
        A NumPy array of length n.
    """
    return (1/2)*np.matmul(A+np.transpose(A), x) + b
