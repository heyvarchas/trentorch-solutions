import numpy as np
from numpy.typing import ArrayLike


def solve(p: ArrayLike) -> float:
    """
    Compute the Shannon entropy, in bits, of a discrete probability vector.

    Returns:
        A float. Entries equal to zero contribute nothing. The input must be a non-empty 1-D
        vector of non-negative values that sums to 1; otherwise `ValueError` is raised.
    """
    
    if len(p)==0 or type(p[0])!=float or np.linalg.norm(p)==0 or sum(p)!=1:
        raise ValueError
    out = 0
    for x in p:
        if x<0:
            raise ValueError
        else:
            if x==0:
                continue
            out+=x*np.log(x)/np.log(2)

    return -out
