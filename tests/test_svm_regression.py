import numpy as np
import pytest

from helpers import rmse, rows_in
from svm_reg_class import SVM_reg, UntrainedModelError

C = 10.0


@pytest.fixture(params=["C", "V"])
def fitted(request, sinc_data):
    X_tr, Y_tr, X_ts, F_ts = sinc_data
    model = SVM_reg(kerType="radial", svmType=request.param, C=C, eps=0.05, V=0.5, sigma=2)
    model.train(X_tr, Y_tr)
    return model, sinc_data


def test_predictions_track_noise_free_signal(fitted):
    model, (X_tr, Y_tr, X_ts, F_ts) = fitted
    pred = model.pred(X_ts)
    assert pred.shape == (X_ts.shape[0],)
    assert np.all(np.isfinite(pred))
    assert rmse(pred, F_ts) < 0.1


def test_support_vectors_and_dual_constraints(fitted):
    model, (X_tr, Y_tr, X_ts, F_ts) = fitted
    X_sv, Y_sv = model.getSV()
    n_sv = X_sv.shape[0]
    assert 1 <= n_sv < X_tr.shape[0]
    assert rows_in(X_sv, X_tr)
    for x, y in zip(X_sv, Y_sv):
        assert y == Y_tr[X_tr == x][0]
    assert model.a.shape == model.a_hat.shape == (n_sv,)
    # Box constraints: [0, C] for epsilon-SVR and [0, C/N] for nu-SVR.
    upper = C if model.svmType == "C" else C / X_tr.shape[0]
    for mult in (model.a, model.a_hat):
        assert np.all(mult >= -1e-12)
        assert np.all(mult <= upper + 1e-9)
    # Equality constraint sum(a - a_hat) = 0 (dropped multipliers are < 1e-10).
    assert abs(np.sum(model.a - model.a_hat)) < 1e-6
    if model.svmType == "V":
        assert np.sum(model.a + model.a_hat) <= model.V * C + 1e-6


def test_pred_before_train_raises_untrained_model_error():
    with pytest.raises(UntrainedModelError):
        SVM_reg().pred(np.zeros(3))
