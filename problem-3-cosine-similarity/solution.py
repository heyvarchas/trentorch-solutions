import numpy as np
import math

def solve(a, b):
    """Implement Cosine Similarity from the mathematical contract in README.md."""
    normA = math.hypot(*a)
    normB = math.hypot(*b)

    if normA == 0 or normB == 0:
        raise ValueError
    else:
        return sum([a[i]*b[i] for i in range(len(a))])/(normA*normB)
