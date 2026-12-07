import numpy as np
import pytest

from helpers import rows_in
from svm_clas_class import SVM_clas, UntrainedModelError  # import failed before (SyntaxError)


@pytest.fixture(params=["C", "V"])
def fitted(request, blobs):
    X_tr, t_tr, X_ts, t_ts = blobs
    # SVM_clas expects labels in {-1, +1}.
    y_tr, y_ts = 2 * t_tr - 1, 2 * t_ts - 1
    model = SVM_clas(kerType="radial", svmType=request.param, C=1, V=0.3, sigma=1)
    model.train(X_tr, y_tr)
    return model, (X_tr, y_tr, X_ts, y_ts)


def test_predicts_signed_labels_on_separable_data(fitted):
    model, (X_tr, y_tr, X_ts, y_ts) = fitted
    pred = model.pred(X_ts)
    assert pred.shape == y_ts.shape
    assert set(np.unique(pred)) <= {-1.0, 1.0}
    np.testing.assert_array_equal(pred, y_ts)
    np.testing.assert_array_equal(model.pred(X_tr), y_tr)


def test_support_vectors_and_dual_constraints(fitted):
    model, (X_tr, y_tr, X_ts, y_ts) = fitted
    X_sv, Y_sv = model.getSV()
    n_sv = X_sv.shape[0]
    assert 1 <= n_sv <= X_tr.shape[0]
    assert rows_in(X_sv, X_tr)
    for x, y in zip(X_sv, Y_sv):
        assert y == y_tr[np.all(X_tr == x, axis=1)][0]
    assert model.a.shape == (n_sv,)
    # Box constraints: [0, C] for C-SVM and [0, 1/N] for nu-SVM.
    upper = model.C if model.svmType == "C" else 1.0 / X_tr.shape[0]
    assert np.all(model.a > 0)
    assert np.all(model.a <= upper + 1e-9)
    # Equality constraint sum(a_n y_n) = 0.
    assert abs(np.sum(model.a * Y_sv)) < 1e-6
    # Both classes contribute support vectors.
    assert set(np.unique(Y_sv)) == {-1.0, 1.0}
    if model.svmType == "V":
        assert np.sum(model.a) >= model.V - 1e-6


def test_pred_before_train_raises_untrained_model_error():
    with pytest.raises(UntrainedModelError):
        SVM_clas().pred(np.zeros((2, 2)))
