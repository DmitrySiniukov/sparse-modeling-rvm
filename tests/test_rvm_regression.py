import numpy as np
import pytest

from helpers import rmse, rows_in
from rvm_class import RVM_reg, UntrainedModelError

RVM_TYPES = ["EM", "DD", "SSBL"]


@pytest.fixture(params=RVM_TYPES)
def fitted(request, sinc_data):
    X_tr, Y_tr, X_ts, F_ts = sinc_data
    model = RVM_reg(kerType="radial", rvmType=request.param, sigma=2)
    model.train(X_tr, Y_tr)
    return model, sinc_data


def test_predictive_mean_tracks_noise_free_signal(fitted):
    model, (X_tr, Y_tr, X_ts, F_ts) = fitted
    mean, std = model.pred(X_ts)
    assert mean.shape == (X_ts.shape[0],)
    assert np.all(np.isfinite(mean))
    # Noise sd is 0.05 and sd(F_ts) is about 0.3; a working fit lands well below 0.1.
    assert rmse(mean, F_ts) < 0.1
    assert rmse(mean, F_ts) < 0.3 * np.std(F_ts)


def test_predictive_std_is_finite_nonnegative_and_aligned(fitted):
    model, (X_tr, Y_tr, X_ts, F_ts) = fitted
    mean, std = model.pred(X_ts)
    assert std.shape == mean.shape
    assert np.all(np.isfinite(std))
    assert np.all(std >= 0)
    # Predictive variance = noise variance + phi^T Sigma phi with Sigma PSD.
    assert model.sigma_squared > 0
    assert np.all(std >= np.sqrt(model.sigma_squared) - 1e-12)


def test_relevance_vectors_are_a_sparse_subset_of_training_data(fitted):
    model, (X_tr, Y_tr, X_ts, F_ts) = fitted
    X_rv, Y_rv = model.getSV()
    n_rv = X_rv.shape[0]
    assert 1 <= n_rv < X_tr.shape[0]
    assert Y_rv.shape == (n_rv,)
    assert rows_in(X_rv, X_tr)
    for x, y in zip(X_rv, Y_rv):
        assert y == Y_tr[X_tr == x][0]
    # One weight per relevance vector, plus one if the bias basis survived pruning.
    assert model.mu.shape[0] in (n_rv, n_rv + 1)
    assert model.Sigma.shape == (model.mu.shape[0], model.mu.shape[0])


@pytest.mark.parametrize("rvm_type", RVM_TYPES)
def test_multivariate_linear_signal(rvm_type):
    rng = np.random.RandomState(2)
    X = rng.uniform(-1, 1, (30, 2))
    f = X[:, 0] - X[:, 1] + 0.5
    model = RVM_reg(kerType="linear", rvmType=rvm_type)
    model.train(X, f + rng.normal(0, 0.05, 30))
    mean, std = model.pred(X)
    assert mean.shape == std.shape == (30,)
    assert rmse(mean, f) < 0.1


def test_pred_before_train_raises_untrained_model_error():
    # Regression test: UntrainedModelError used to be undefined (NameError).
    with pytest.raises(UntrainedModelError):
        RVM_reg(kerType="radial").pred(np.zeros(3))
