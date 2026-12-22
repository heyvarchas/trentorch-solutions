import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> float:
    """
    Return the maximum-likelihood estimate of the mean of a Gaussian distribution from its
    samples.

    Returns:
        A float. An empty sample gives `nan`.
    """
    if len(x)==0:
        return float('nan')

    return sum(x)/len(x)
