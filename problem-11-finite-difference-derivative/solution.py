from collections.abc import Callable
from typing import Any
import numpy as np


def solve(f: Callable[..., Any], x: float, h: float = 1e-05) -> float:
    """
    Estimate the derivative f'(x) of a scalar function at a point with a centered finite
    difference and step `h`.

    Returns:
        A float.
    """
    return (f(x+h)-f(x-h))/(2*h)
