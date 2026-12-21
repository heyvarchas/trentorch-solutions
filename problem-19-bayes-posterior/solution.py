import numpy as np


def solve(prior: float, likelihood_h1: float, likelihood_h0: float) -> float:
    """
    Compute the posterior probability of hypothesis H_1 from its prior probability and the
    likelihood of the observed evidence under H_1 and under H_0.

    Returns:
        A float in [0, 1]. The prior of H_0 is 1-prior. The prior and both likelihoods must
        lie in [0, 1], and if the total evidence P(e) is zero the posterior does not exist;
        both cases raise `ValueError`.
    """
    if not (0<=prior<=1 and 0<=likelihood_h0<=1 and 0<=likelihood_h1<=1):
        raise ValueError
    if (prior*likelihood_h1 + (1-prior)*likelihood_h0) == 0:
        raise ValueError
    return (prior*likelihood_h1)/(prior*likelihood_h1 + (1-prior)*likelihood_h0)
