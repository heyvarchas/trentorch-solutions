import numpy as np


def solve(x):
    """Implement Bernoulli Mean and Variance from the mathematical contract in README.md."""

    if len(x)==0 or type(x[0])==list or sum([int(y==0 or y==1) for y in x])!=len(x):
        raise ValueError
        
    p = sum(x)/len(x)
    return (p, p*(1-p))
