import numpy as np
from numpy.typing import ArrayLike


def solve(A: ArrayLike, B: ArrayLike) -> float:
    """
    Estimate P(Amid B) from paired binary observations: among the cases where B happened,
    the fraction where A also happened.

    Returns:
        A float. Any non-zero entry counts as true. If B never occurs the conditional
        probability is undefined and the function returns `0.0`.
    """
    if sum(B)==0:
        return 0
    return sum([1 if A[i] and B[i] else 0 for i in range(len(A))])/abs(sum(B))
