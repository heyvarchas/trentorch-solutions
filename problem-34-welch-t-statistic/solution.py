import numpy as np
from numpy.typing import ArrayLike
import math


def solve(a: ArrayLike, b: ArrayLike) -> float:
    """
    Compute Welch's t-statistic for two independent samples that may have different sizes
    and different variances. Use the unbiased sample variance (divide by n-1).

    Returns:
        The statistic as a Python float. Each sample needs at least two values so that its
        variance exists.
    """
    na, nb = len(a), len(b)
    if not (na and nb):
        return float('nan')
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    sa2, sb2 = sum([(x-ma)**2 for x in a])/(na-1), sum([(x-mb)**2 for x in b])/(nb-1)
    if not(sa2 or sb2):
        return float('nan')

    return (ma - mb)/math.sqrt(sa2/na + sb2/nb)
