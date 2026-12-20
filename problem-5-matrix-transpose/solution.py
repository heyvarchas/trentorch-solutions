import numpy as np


def solve(A):
    """Implement Matrix Transpose from the mathematical contract in README.md."""
    B = [[0 for _ in range(len(A))] for x in range(len(A[0]))]

    for i in range(len(A)):
        for j in range(len(A[0])):
            B[j][i] = A[i][j]

    return B
