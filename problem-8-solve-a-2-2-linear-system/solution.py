import numpy as np

def solve(coeffs):
    """Solve the system a*x + b*y = e and c*x + d*y = f, where coeffs is [a,b,c,d,e,f]. A singular system raises ValueError."""
    denom = coeffs[1]*coeffs[2] - coeffs[0]*coeffs[3]
    if denom == 0:
        raise ValueError
        
    return [(coeffs[1]*coeffs[5]-coeffs[4]*coeffs[3])/denom, (coeffs[4]*coeffs[2] - coeffs[0]*coeffs[5])/denom]
