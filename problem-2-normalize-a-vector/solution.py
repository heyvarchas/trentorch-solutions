import numpy as np
import math

def solve(x):
    """Implement Normalize a Vector from the mathematical contract in README.md."""
    norm = math.hypot(*x)
    if norm!=0:
        return [y/norm for y in x]
    else:
        raise ValueError
