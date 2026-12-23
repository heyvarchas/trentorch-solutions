import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike) -> np.ndarray:
    """
    Scale each feature (column) of a matrix into [0, 1] using that column's minimum and
    maximum.

    Returns:
        A NumPy array of the same shape. A constant column has no range, so it maps to all
        zeros.
    """
    X = np.array(X)
    X = np.transpose(X)

    for Y in X:
        m = min(Y)
        M = max(Y)
        if m==M:
            for i in range(len(Y)):
                Y[i] = 0
            continue
        for i in range(len(Y)):
            Y[i] = (Y[i]-m)/(M-m)

    return np.transpose(X)
