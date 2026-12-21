import numpy as np


def solve(f, samples):
    # TODO: Return the mean of f applied to the samples.
    if len(samples)==0:
        return float('nan')
    return sum([f(x) for x in samples])/len(samples)
