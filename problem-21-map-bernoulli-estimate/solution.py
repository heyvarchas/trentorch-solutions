import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike, a: float, b: float) -> float:
    """
    Compute the maximum a posteriori (MAP) estimate of a Bernoulli probability under a
    Beta(a, b) prior, given 0/1 observations.

    Returns:
        A float. The posterior mode is only interior when both posterior parameters exceed
        1; use a, b >= 1. Observations must be 0/1 and a,b>=1, otherwise `ValueError` is
        raised; with a=b=1 and no observations every value is equally likely, so that case
        raises `ValueError` too.
    """
    if sum(x)!=sum([int(bool(i)) for i in x]):
        raise ValueError
    if a<1 or b<1:
        raise ValueError
    if a+b+len(x)-2 == 0:
        raise ValueError
    return (a+sum(x)-1)/(a+b+len(x)-2)
