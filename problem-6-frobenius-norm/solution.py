import numpy as np
import math

def solve(A):
    # TODO: Return the Frobenius norm of A.
    sum = 0
    for i in A:
        for j in i:
            sum += j**2

    return math.sqrt(sum)
