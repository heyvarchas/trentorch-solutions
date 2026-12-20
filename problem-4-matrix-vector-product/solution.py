import numpy as np


def solve(A, x):
    """Implement Matrix-Vector Product from the mathematical contract in README.md."""

    return [np.dot(A[i], x) for i in range(len(A))]
