import numpy as np


def rows_in(rows, pool):
    """True if every row of `rows` occurs in `pool` (1-D or 2-D arrays)."""
    rows = np.asarray(rows)
    pool = np.asarray(pool)
    if pool.ndim == 1:
        return bool(np.all(np.isin(rows, pool)))
    return all(np.any(np.all(pool == r, axis=1)) for r in rows)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
