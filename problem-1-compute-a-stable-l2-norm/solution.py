import numpy as np
import math

def solve(x):
    """Implement Compute a Stable L2 Norm from the mathematical contract in README.md."""
    if not isinstance(x, (list, tuple)) or len(x)==0:
        raise ValueError("Input must be a list or tuple")

    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in x):
        raise ValueError("Invalid vector elements")

    return math.hypot(*x)
