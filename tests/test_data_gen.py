import os
import random
import types

import numpy as np
import pytest

import data_gen
import RVM_Classification as rc
from helpers import rows_in

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")


def load(name, **kwargs):
    return np.loadtxt(os.path.join(DATA, name), **kwargs)


# --- File-backed loaders: compare directly with the bundled files -----------------

def test_ripley_loader_uses_train_and_test_files_column_by_column():
    X_tr, Y_tr, X_ts, Y_ts = data_gen.genRiplaySynthetic()
    train, test = load("RiplaySynthetic250"), load("RiplaySynthetic1000")
    assert X_tr.shape == (250, 2) and Y_tr.shape == (250,)
    assert X_ts.shape == (1000, 2) and Y_ts.shape == (1000,)
    np.testing.assert_array_equal(X_tr, train[:, 0:2])
    np.testing.assert_array_equal(Y_tr, train[:, 2])
    np.testing.assert_array_equal(X_ts, test[:, 0:2])
    # Test targets come from the test file's target column (xs, ys, yc).
    np.testing.assert_array_equal(Y_ts, test[:, 2])
    # ripley.txt is the same 1000-point test set with a header row.
    np.testing.assert_array_equal(load("ripley.txt", skiprows=1), test)
    assert set(np.unique(Y_tr)) == set(np.unique(Y_ts)) == {0.0, 1.0}


@pytest.mark.parametrize("loader, filename, n_features", [
    (data_gen.genBanana, "BANANA", 2),
    (data_gen.genWaveform, "WAVEFORM", 21),
])
def test_single_file_loaders_use_fixed_400_600_split(loader, filename, n_features):
    X_tr, Y_tr, X_ts, Y_ts = loader()
    data = load(filename)
    assert data.shape[1] == n_features + 1
    np.testing.assert_array_equal(X_tr, data[0:400, :n_features])
    np.testing.assert_array_equal(Y_tr, data[0:400, n_features])
    np.testing.assert_array_equal(X_ts, data[400:1000, :n_features])
    np.testing.assert_array_equal(Y_ts, data[400:1000, n_features])
    assert set(np.unique(np.r_[Y_tr, Y_ts])) == {0.0, 1.0}


def test_diabetes_loader_uses_pima_train_and_test_files():
    X_tr, Y_tr, X_ts, Y_ts = data_gen.genDiabetes()
    train, test = load("PimaDiabetesTrain"), load("PimaDiabetesTest")
    assert X_tr.shape == (200, 7) and X_ts.shape == (332, 7)
    np.testing.assert_array_equal(X_tr, train[:, 0:7])
    np.testing.assert_array_equal(Y_tr, train[:, 7])
    np.testing.assert_array_equal(X_ts, test[:, 0:7])
    np.testing.assert_array_equal(Y_ts, test[:, 7])


@pytest.mark.parametrize("name, loader", [
    ("RiplaySynthetic", data_gen.genRiplaySynthetic),
    ("Banana", data_gen.genBanana),
    ("WAVEFORM", data_gen.genWaveform),
    ("Diabetes", data_gen.genDiabetes),
])
def test_gen_data_dispatches_file_backed_names(name, loader):
    for got, expected in zip(data_gen.genData(name), loader()):
        np.testing.assert_array_equal(got, expected)


def test_loaders_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    # Regression test: Data/ used to be resolved from the caller's cwd.
    monkeypatch.chdir(tmp_path)
    assert data_gen.genRiplaySynthetic()[0].shape == (250, 2)
    random.seed(0)
    assert rc.genRipley()[0].shape == (100, 2)


def test_gen_ripley_samples_50_points_per_class_with_signed_labels():
    test = load("ripley.txt", skiprows=1)
    random.seed(0)
    X, Y = rc.genRipley()
    assert X.shape == (100, 2) and Y.shape == (100,)
    np.testing.assert_array_equal(Y, np.r_[-np.ones(50), np.ones(50)])
    assert rows_in(X[:50], test[test[:, 2] == 0, :2])
    assert rows_in(X[50:], test[test[:, 2] == 1, :2])
    random.seed(0)
    np.testing.assert_array_equal(rc.genRipley()[0], X)


# --- Synthetic generators -----------------------------------------------------------

def sinc(x):
    return np.sin(x) / x


def test_sinc1_shapes_alignment_and_repeatability():
    np.random.seed(0)
    X_tr, Y_tr, X_ts, Y_ts = data_gen.genSinc1(norm=False, N_tr=60)
    assert X_tr.shape == Y_tr.shape == (60,)
    assert X_ts.shape == Y_ts.shape == (1000,)
    np.testing.assert_allclose(X_ts, np.linspace(-10, 10, 1000))
    noise = Y_ts - sinc(X_ts)  # Gaussian noise with sd 0.1
    assert abs(noise.mean()) < 0.02
    assert abs(noise.std() - 0.1) < 0.015
    np.random.seed(0)
    for a, b in zip(data_gen.genSinc1(norm=False, N_tr=60), (X_tr, Y_tr, X_ts, Y_ts)):
        np.testing.assert_array_equal(a, b)


def test_sinc_normalisation_uses_training_statistics():
    np.random.seed(3)
    raw = data_gen.genSinc1(norm=False)
    np.random.seed(3)
    norm = data_gen.genSinc1(norm=True)
    mean, std = raw[0].mean(), raw[0].std()
    np.testing.assert_allclose(norm[0], (raw[0] - mean) / (2 * std))
    np.testing.assert_allclose(norm[2], (raw[2] - mean) / (2 * std))
    np.testing.assert_array_equal(norm[1], raw[1])  # targets are not rescaled
    np.testing.assert_array_equal(norm[3], raw[3])


def test_sinc2_has_bounded_uniform_noise():
    np.random.seed(0)
    X_tr, Y_tr, X_ts, Y_ts = data_gen.genSinc2(norm=False)
    assert X_tr.shape == (100,) and X_ts.shape == (1000,)
    noise = np.r_[Y_tr - sinc(X_tr), Y_ts - sinc(X_ts)]
    assert np.all(np.abs(noise) <= 0.1 + 1e-12)
    assert abs(noise.std() - 0.2 / np.sqrt(12)) < 0.01


def friedman2(X):
    return np.sqrt(X[:, 0] ** 2 + (X[:, 1] * X[:, 2] - 1 / (X[:, 1] * X[:, 3])) ** 2)


def friedman3(X):  # as implemented in data_gen (tanh, x1 shifted by 1e-30)
    return np.tanh((X[:, 1] * X[:, 2] - 1 / (X[:, 1] * X[:, 3])) / (X[:, 0] + 1e-30))


@pytest.mark.parametrize("gen, f", [(data_gen.genFriedman2, friedman2),
                                    (data_gen.genFriedman3, friedman3)])
def test_friedman_2_and_3_targets_align_with_features(gen, f):
    np.random.seed(0)
    X_tr, Y_tr, X_ts, Y_ts = gen(norm=False)
    assert X_tr.shape == (240, 4) and Y_tr.shape == (240,)
    assert X_ts.shape == (1000, 4) and Y_ts.shape == (1000,)
    # Noise sd is set to sd(f) / 3 on each split.
    for X, Y, rel in [(X_tr, Y_tr, 0.2), (X_ts, Y_ts, 0.1)]:
        clean = f(X)
        assert np.std(Y - clean) == pytest.approx(np.std(clean) / 3, rel=rel)


def test_friedman1_shapes_and_alignment(capsys):
    np.random.seed(0)
    X_tr, Y_tr, X_ts, Y_ts = data_gen.genFriedman1(norm=False)
    assert X_tr.shape == (240, 10) and X_ts.shape == (1000, 10)
    assert Y_tr.shape == (240,) and Y_ts.shape == (1000,)
    for X, Y in [(X_tr, Y_tr), (X_ts, Y_ts)]:
        clean = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
                 + 10 * X[:, 3] + 5 * X[:, 4])
        assert np.all(np.isfinite(Y))
        assert np.corrcoef(clean, Y)[0, 1] > 0.9


def test_gen_data_forwards_n_tr_for_sinc1():
    assert data_gen.genData("Sinc1", N_tr=40)[0].shape == (40,)


def test_gen_data_unknown_name_lists_datasets(capsys):
    # Regression test: the help message used unary '+' on strings (TypeError).
    assert data_gen.genData("NoSuchDataset") == -1
    out = capsys.readouterr().out
    for name in ["Sinc1", "Sinc2", "F1", "F2", "F3", "Boston", "Diabetes",
                 "RiplaySynthetic", "WAVEFORM", "Banana"]:
        assert name in out


def test_boston_reports_missing_legacy_loader(monkeypatch):
    monkeypatch.setattr(data_gen, "skdata", types.SimpleNamespace())
    with pytest.raises(ImportError, match="removed in scikit-learn 1.2"):
        data_gen.genData("Boston")


def test_boston_is_unavailable_with_supported_scikit_learn():
    # requirements.txt requires scikit-learn >= 1.3, which has no load_boston.
    with pytest.raises(ImportError, match="not bundled"):
        data_gen.genBoston()
