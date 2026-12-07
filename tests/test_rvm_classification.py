import numpy as np
import pytest

import RVM_Classification as rc
from helpers import rows_in

KERNEL, PARAMS = rc.gaussianKernel, [0.5]

TRAINERS = {
    "RVM_C-DD": (rc.RVM_C, dict(update_fn="DD")),
    "RVM_C-EM": (rc.RVM_C, dict(update_fn="EM")),
    "SSBL_RVM_C": (rc.SSBL_RVM_C, dict(max_iter_num=50)),
}


@pytest.fixture(params=sorted(TRAINERS))
def fitted(request, blobs):
    X_tr, t_tr, X_ts, t_ts = blobs
    fn, kwargs = TRAINERS[request.param]
    X_res, alphas_res, w_res, Phi_res = fn(X_tr, t_tr, KERNEL, PARAMS, **kwargs)
    return request.param, (X_res, alphas_res, w_res, Phi_res), blobs


def test_predicts_binary_labels_on_separable_data(fitted):
    name, (X_res, alphas_res, w_res, Phi_res), (X_tr, t_tr, X_ts, t_ts) = fitted
    pred = rc.predict(X_ts, X_res, w_res, KERNEL, PARAMS)
    assert pred.shape == t_ts.shape
    assert set(np.unique(pred)) <= {0, 1}
    np.testing.assert_array_equal(pred, t_ts)
    np.testing.assert_array_equal(rc.predict(X_tr, X_res, w_res, KERNEL, PARAMS), t_tr)


def test_relevance_vectors_and_weights_are_consistent(fitted):
    name, (X_res, alphas_res, w_res, Phi_res), (X_tr, t_tr, X_ts, t_ts) = fitted
    n_rv = X_res.shape[0]
    assert 1 <= n_rv <= X_tr.shape[0]
    assert rows_in(X_res, X_tr)
    # Bias, if kept, is the extra (last) weight; predict() appends the ones column.
    assert w_res.shape[0] in (n_rv, n_rv + 1)
    assert alphas_res.shape == w_res.shape
    assert Phi_res.shape == (X_tr.shape[0], w_res.shape[0])
    assert np.all(np.isfinite(w_res))
    assert np.all(np.isfinite(alphas_res)) and np.all(alphas_res > 0)
    if name != "RVM_C-EM":  # EM keeps every basis on this fixture (see README)
        assert n_rv < X_tr.shape[0]


@pytest.mark.xfail(strict=True, raises=IndexError,
                   reason="sparse_RVM_C indexes X with the bias index N once the bias basis is added")
def test_sparse_rvm_c_dd(blobs):
    X_tr, t_tr, X_ts, t_ts = blobs
    X_res, alphas_res, w_res, Phi_res = rc.sparse_RVM_C(X_tr, t_tr, KERNEL, PARAMS, max_iter_num=50)
    np.testing.assert_array_equal(rc.predict(X_ts, X_res, w_res, KERNEL, PARAMS), t_ts)


@pytest.mark.xfail(strict=True, raises=NameError,
                   reason="sparse_RVM_C's EM branch uses undefined prior constants a and b")
def test_sparse_rvm_c_em(blobs):
    X_tr, t_tr, X_ts, t_ts = blobs
    rc.sparse_RVM_C(X_tr, t_tr, KERNEL, PARAMS, update_fn="EM", max_iter_num=50)


@pytest.mark.parametrize("labels", [(-1, 1), (3, 7)])
def test_normalize_labels_maps_two_classes_to_zero_one(labels):
    X = np.arange(8.0).reshape(4, 2)
    t = np.array([labels[1], labels[0], labels[1], labels[0]])
    X_out, t_out = rc.normalizeLabels(X, t)
    np.testing.assert_array_equal(X_out, X)
    np.testing.assert_array_equal(t_out, [1, 0, 1, 0])


def test_main_uses_python3_timer_and_list_kernel_params(monkeypatch, capsys):
    # Regression test: main() called time.clock() (removed in Python 3.8) and
    # passed the scalar 0.5 to radialKernel, which indexes params[0].
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    t = np.array([0.0, 1.0, 0.0, 1.0])
    seen = []

    def fake_ssbl(X_tr, Y_tr, kernel, params, **kwargs):
        seen.append(params)
        kernel(X_tr, X_tr, params)
        return X_tr[:1], np.ones(1), np.zeros(1), np.zeros((len(X_tr), 1))

    monkeypatch.setattr(rc, "fetchDataset", lambda name: (X, t, X, t))
    monkeypatch.setattr(rc, "SSBL_RVM_C", fake_ssbl)
    rc.main()
    assert seen == [[3.5], [0.5], [0.5]]
    assert "Prediction error" in capsys.readouterr().out
