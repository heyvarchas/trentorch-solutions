import numpy as np


def solve(X):
    # TODO: Return the Gram matrix X^T X.
    return np.matmul(np.transpose(X), X)
