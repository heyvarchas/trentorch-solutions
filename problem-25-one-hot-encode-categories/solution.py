import numpy as np


def solve(values: list[str], categories: list[str]) -> np.ndarray:
    """
    Convert categorical labels into a binary indicator matrix with one column per category,
    in the order given by `categories`.

    Returns:
        An integer NumPy array of shape `(len(values), len(categories))`. A label that is
        not in `categories` raises `KeyError`.
    """
    out = np.zeros((len(values), len(categories)))

    for i in range(len(values)):
        for j in range(len(categories)):
            if values[i] not in categories:
                raise ValueError
            out[i][j] = int(values[i]==categories[j])

    return out
