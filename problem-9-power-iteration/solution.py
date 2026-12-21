import numpy as np


def solve(A, steps=100):
    # TODO: Return the dominant eigenvector via power iteration.
    A = np.array(A)
    v = np.ones(len(A))
    for step in range(steps):
        v = np.matmul(A, v)
        if np.linalg.norm(v)==0:
            return v
        v = v/np.linalg.norm(v)

    return v
