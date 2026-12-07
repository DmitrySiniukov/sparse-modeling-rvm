import os

# Every module imports matplotlib.pyplot at import time; keep tests headless.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest


@pytest.fixture
def sinc_data():
    """Noisy sin(x)/x on a 1-D grid; the test grid avoids x == 0 and training points."""
    rng = np.random.RandomState(0)
    X_tr = np.linspace(-5, 5, 30)
    Y_tr = np.sin(X_tr) / X_tr + rng.normal(0, 0.05, X_tr.shape[0])
    X_ts = np.linspace(-4.9, 4.9, 50)
    F_ts = np.sin(X_ts) / X_ts
    return X_tr, Y_tr, X_ts, F_ts


@pytest.fixture
def blobs():
    """Two well-separated Gaussian blobs with 0/1 labels (class 1 at (2, 2))."""
    rng = np.random.RandomState(1)

    def sample(n):
        X = np.vstack([rng.normal([-2.0, -2.0], 0.5, (n, 2)),
                       rng.normal([2.0, 2.0], 0.5, (n, 2))])
        t = np.r_[np.zeros(n), np.ones(n)]
        return X, t

    X_tr, t_tr = sample(15)
    X_ts, t_ts = sample(20)
    return X_tr, t_tr, X_ts, t_ts
