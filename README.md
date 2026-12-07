# Relevance vector machines vs. support vector machines in Python

[![tests](https://github.com/DmitrySiniukov/sparse-modeling-rvm/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/DmitrySiniukov/sparse-modeling-rvm/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.14-blue)](.github/workflows/tests.yml)

This repository contains NumPy/SciPy implementations of relevance vector machines (RVMs) and support vector machines (SVMs), written from scratch for regression and binary classification. It also keeps the experiments used to compare the two. Dmitry Siniukov, Daniel Persson Proos, Borja Rodriguez Galvez and Matthaios Stylianidis wrote the code in 2017–2018.

Both models predict with the same kernel expansion, y(x) = Σₙ wₙ k(x, xₙ) + b. They differ in how they make it sparse:

- **SVM.** Training solves a convex quadratic program. The training points with nonzero Lagrange multipliers are the *support vectors*: they lie on or outside the margin (classification) or the ε-tube (regression). C and ε (or ν) must be tuned, usually by cross-validation. Predictions are point estimates.
- **RVM.** Each weight gets a zero-mean Gaussian prior with its own precision αₙ. Training maximizes the marginal likelihood over these precisions and the noise variance. Most αₙ grow without bound, which prunes their basis functions. The survivors are the *relevance vectors*. The noise level is estimated from the data, and regression predictions come with a predictive standard deviation. The cost is a non-convex optimization that inverts an M×M matrix at every iteration. M is the number of basis functions still in the model; EM and DD start with all N + 1.

## Models

| Task | Module | Public entry point | Formulations (all covered by tests) | Prediction output |
| --- | --- | --- | --- | --- |
| Regression | `rvm_class.py` | `RVM_reg(kerType, rvmType, p, sigma)` with `train(X, y)`, `pred(X)`, `getSV()` | `rvmType="EM"`: EM re-estimation. `"DD"`: direct differentiation, α = γ/μ² (Tipping, 2001; US 6,633,857). `"SSBL"`: sequential sparse Bayesian learning (Tipping & Faul, 2003). | `(mean, std)` with `std = sqrt(sigma_squared + φᵀΣφ)` |
| Regression | `svm_reg_class.py` | `SVM_reg(kerType, svmType, C, eps, V, p, sigma)` with `train`, `pred`, `getSV` | `svmType="C"`: ε-SVR dual. `"V"`: ν-SVR dual (Schölkopf et al., 2000). Both are solved with SciPy's SLSQP. | real values |
| Classification | `RVM_Classification.py` | `RVM_C(X, t, kernel, params, update_fn)` and `SSBL_RVM_C(X, t, kernel, params)` return `(X_res, alphas, w, Phi)`. `predict(X, X_res, w, kernel, params)` makes predictions. | `RVM_C`: Laplace approximation with a Newton-CG weight fit and an `update_fn="DD"` or `"EM"` hyperparameter update. `SSBL_RVM_C`: sequential updates; its `update_fn` argument is ignored. `sparse_RVM_C` currently fails (see [Known limitations](#known-limitations)). | `int` labels in {0, 1}. Training labels `t` must be 0/1. |
| Classification | `svm_clas_class.py` | `SVM_clas(kerType, svmType, C, V, p, sigma)` with `train`, `pred`, `getSV` | `svmType="C"`: C-SVM dual. `"V"`: ν-SVM dual (box 1/N, Σa ≥ ν). Both use SLSQP. | `float` labels in {−1, +1}. Training labels must be −1/+1. |

**Kernels.** The three classes share `kerType`:

- `"linear"`: x·y + 1
- `"poly"`: (x·y + 1)^p
- `"radial"`: exp(−‖x − y‖² / (2·sigma)). Here `sigma` acts as a variance, so a larger value gives a smoother fit.
- `"sigmoid"`: see [Known limitations](#known-limitations).

`RVM_Classification.py` takes a kernel function and a parameter list instead:

- `gaussianKernel`: RBF exp(−γ‖x − y‖²), with `params=[γ]`
- `radialKernel`: despite the name, the Laplacian kernel exp(−γ‖x − y‖₁)
- `linearKernel`: x·y
- `polynomialKernel`: `params=[degree]`, with scikit-learn's defaults γ = 1/n_features and coef0 = 1
- `sigmoidKernel`

**Support and relevance vectors in this code.**

- On an SVM, `getSV()` returns `(X_sv, Y_sv)`: the training points whose multipliers exceed the class constant `EPSILON` (`1e-10` for `SVM_reg`, `1e-30` for `SVM_clas`). The multipliers are stored in `a` (and `a_hat` for regression) and the bias in `b`.
- On `RVM_reg`, `getSV()` returns the training points whose weight precision stayed below `TH_RV = 1e5`. The posterior mean and covariance are in `mu` and `Sigma`, and the noise variance is in `sigma_squared`. If the bias basis survives pruning, `mu` has one extra entry at the front.
- The RVM classification functions return the retained training points `X_res` and their weights `w`. If the bias survives, its weight comes last, and `predict` appends the matching column of ones.

## Setup

```bash
git clone https://github.com/DmitrySiniukov/sparse-modeling-rvm.git
cd sparse-modeling-rvm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. The modules are plain files in the repository root, so run Python from there or add the folder to `PYTHONPATH`. Data files are located relative to `data_gen.py`, so loading data does not depend on the working directory.

`requirements.txt` holds the core dependencies (NumPy, SciPy, scikit-learn, Matplotlib). Jupyter is optional and only needed to open the historical notebooks: `python -m pip install notebook`.

## Quick start

Save this script as `quickstart.py` in the repository root and run `python quickstart.py`. It runs offline in under a minute in every tested environment (about 5–35 seconds).

```python
import numpy as np
from data_gen import genSinc1
from rvm_class import RVM_reg
from svm_reg_class import SVM_reg

np.random.seed(0)
X_tr, Y_tr, X_ts, Y_ts = genSinc1(norm=False)  # 100 noisy training points, 1000 test points
f_ts = np.sin(X_ts) / X_ts                     # noise-free sinc, used for scoring
rmse = lambda pred: np.sqrt(np.mean((pred - f_ts) ** 2))

for rvm_type in ["EM", "DD", "SSBL"]:
    rvm = RVM_reg(kerType="radial", rvmType=rvm_type, sigma=5)
    rvm.train(X_tr, Y_tr)
    mean, std = rvm.pred(X_ts)                 # predictive mean and standard deviation
    X_rv, Y_rv = rvm.getSV()                   # relevance vectors
    print(f"RVM {rvm_type:4}  RMSE {rmse(mean):.3f}  vectors {len(X_rv):3d}  mean sd {std.mean():.3f}")

svm = SVM_reg(kerType="radial", svmType="C", C=1, eps=0.1, sigma=5)
svm.train(X_tr, Y_tr)
X_sv, Y_sv = svm.getSV()                       # support vectors
print(f"SVR eps   RMSE {rmse(svm.pred(X_ts)):.3f}  vectors {len(X_sv):3d}")
```

```text
RVM EM    RMSE 0.048  vectors  43  mean sd 0.098
RVM DD    RMSE 0.048  vectors   5  mean sd 0.098
RVM SSBL  RMSE 0.049  vectors  22  mean sd 0.100
SVR eps   RMSE 0.057  vectors  35
```

These numbers depend on this seed, this 100-point training set, and the untuned hyperparameters `sigma=5`, `C=1` and `eps=0.1` (the values used in `test_env.ipynb`). The output above is from macOS. In every environment under [Tested versions](#tested-versions), the RVM lines and the SVR's 35 support vectors were identical. The SVR's RMSE depends on the platform's numerical libraries: 0.057 on macOS, 0.059 on Linux x86-64 and 0.060 on Linux arm64.

All four fits have similar accuracy against the noise-free curve, but their sparsity differs:

- The DD RVM keeps 5 of the 100 training points; the ε-SVR keeps 35.
- The DD RVM's mean predictive standard deviation (0.098) is close to the true noise level of 0.1.
- The three RVM updates maximize the same marginal likelihood but stop at different solutions. Here EM hit the 5000-iteration cap (`RVM_reg.maxEpochs`) before its convergence test passed; DD converged after 2550 iterations.

## Data, generators and notebooks

### Synthetic generators (`data_gen.py`)

The generators use NumPy's global random state; call `np.random.seed(...)` first for repeatable data. `genData(name, norm=False, N_tr=100)` dispatches by name.

| `genData` name | Function | Train / test | Data |
| --- | --- | --- | --- |
| `"Sinc1"` | `genSinc1(norm, N_tr)` | `N_tr` / 1000 | x on an even grid over [−10, 10]; y = sin(x)/x + N(0, 0.1²) |
| `"Sinc2"` | `genSinc2(norm)` | 100 / 1000 | same grid; y = sin(x)/x + U(−0.1, 0.1) |
| `"F1"` | `genFriedman1(norm)` | 240 / 1000 | 10 input columns; Friedman #1 of the first five, noise sd = sd(f)/3, target divided by its maximum |
| `"F2"`, `"F3"` | `genFriedman2(norm)`, `genFriedman3(norm)` | 240 / 1000 | 4 input columns; Friedman #2 / #3 variants, noise sd = sd(f)/3 |
| `"Boston"` | `genBoston(norm)` | 481 / 25 | Legacy. Raises `ImportError` on scikit-learn ≥ 1.2, which removed `load_boston`. The data are not bundled and are not downloaded. |

`norm=True` rescales inputs to (x − m) / (2s). Here m and s are a single scalar mean and standard deviation over all training inputs, not per-feature statistics, and they are applied to the test inputs as well.

### Bundled files (`Data/`)

| File(s) | Loader (`genData` name) | Contents | Labels |
| --- | --- | --- | --- |
| `RiplaySynthetic250`, `RiplaySynthetic1000` | `genRiplaySynthetic()` (`"RiplaySynthetic"`) | Ripley's synthetic two-class problem: 250 training and 1000 test points, 2 features. The identifier keeps its original spelling. | 0/1 |
| `ripley.txt` | `RVM_Classification.genRipley()` | The same 1000 test points with a header row. `genRipley` samples 50 points per class with Python's `random` module (seed it for repeatability). | Returned as −1/+1 |
| `PimaDiabetesTrain`, `PimaDiabetesTest` | `genDiabetes()` (`"Diabetes"`) | 200 / 332 rows, 7 features; the layout matches Ripley's `Pima.tr` / `Pima.te` | 0/1 |
| `BANANA` | `genBanana()` (`"Banana"`) | 5300 rows, 2 features; fixed split: rows 0–399 for training, 400–999 for testing | 0/1 |
| `WAVEFORM` | `genWaveform()` (`"WAVEFORM"`) | 5000 rows, 21 features; same fixed split | 0/1 |
| `zip.train`, `zip.test` | none | USPS digits: 7291 / 2007 rows, label followed by 256 pixel values | 0–9 |

Label conventions: the RVM classifiers expect 0/1, which is what the files contain. `SVM_clas` expects −1/+1, so pass `2 * t - 1`. `genRipley` returns −1/+1; convert it with `normalizeLabels(X, t)` before training an RVM, as `RVM_Classification.ipynb` does. The USPS files are not connected to any loader; `datasets-generator.ipynb` looks for `usps.train` / `usps.test`, which do not exist.

The repository history does not record where these files came from or under which terms. Their sizes match well-known public versions:

- Ripley's synthetic and Pima data (Ripley, 1996)
- the Banana and Waveform sets in the benchmark collection used by Tipping (2001)
- the USPS `zip.*` files distributed with *The Elements of Statistical Learning*

This has not been checked file by file. No notices accompany the files.

### Notebooks

The notebooks are kept as a historical record and are not run in CI. The runnable, tested examples are the quick start above and the test suite.

| Notebook | Contents | Status |
| --- | --- | --- |
| `test_env.ipynb` | Cross-validated grid search and RVM-vs-SVM runs on the generators and classification files | Saved with a Python 2.7 kernel. It imports `SVM` from `svm_clas_class` (now `SVM_clas`) and calls `time.clock()`, so it does not run unchanged on Python 3.8+. |
| `RVM_Classification.ipynb` | Notebook version of `RVM_Classification.py`, with Ripley and Iris toy examples and the classification runs | Python 2.7. Its `SSBL_RVM_C` differs from the module: it picks the first basis at random and has a `verbose` argument. |
| `svm_clas_class.ipynb` | Development of the SVM classifier (then named `SVM`) on toy data | Python 2.7 |
| `rvm_class.ipynb`, `svm_reg_class.ipynb` | Development copies of the regression classes | Python 3.5 |
| `datasets-generator.ipynb` | Earlier generator versions and regression experiments | Python 3.5. It uses `time.clock()`, the old class name `RVM` and the missing USPS file names. |

`.ipynb_checkpoints/` holds a Jupyter autosave copy of `RVM_Classification.ipynb`.

### Runtime and numerical constraints

- Kernel matrices are filled in Python loops, and all solvers use dense linear algebra. RVM training inverts a matrix of up to (N + 1)×(N + 1) per iteration; SLSQP optimizes N (classification) or 2N (regression) variables. Expect practical sizes of a few hundred training points. The tests and the quick start use at most 100.
- `RVM_Classification.main()` runs `SSBL_RVM_C` on the Ripley, WAVEFORM and Banana splits. The saved output in `RVM_Classification.ipynb` reports cumulative training times of about 878 s, 1774 s and 3763 s (2018 hardware, Python 2.7). It has not been re-run for this README.
- `RVM_Classification.getLogPosterior` takes `log` of saturated sigmoids, so the classifiers emit `RuntimeWarning: divide by zero encountered in log`. The warning also appears in the saved notebook output and in the test run.
- For the same reason, `SSBL_RVM_C` sets entries of `B_inv` to `inf`, and `np.dot(B_inv, t_y)` then yields NaN working targets where the residual is zero. Linux builds of NumPy report this as `RuntimeWarning: invalid value encountered in dot`; macOS builds do not. The fitted model on the test fixture is the same on both.

## Known limitations

These issues were found while adding tests. They are reported here and left unchanged for the maintainers to decide on.

- The `"sigmoid"` kernel in `RVM_reg`, `SVM_reg` and `SVM_clas` computes `math.atanh(kappa·x·y − delta)` instead of the usual `tanh`. It raises `ValueError` when |kappa·x·y − delta| ≥ 1. It is not covered by tests.
- `SVM_clas` selects support vectors and margin points with `EPSILON = 1e-30`. SLSQP leaves multipliers around 1e-17 on non-support vectors, so `getSV()` overcounts and the bias estimate averages over non-margin points. On the 30-point test fixture it reports 22 support vectors, of which 8 have multipliers above 1e-6. The ν-SVM bias also tests `a < 1.0` instead of the 1/N box. Predicted labels on the test fixtures are correct.
- The `SVM_reg` ν-SVR (`svmType="V"`) computes its bias with the user-supplied `eps` and the box `C`, rather than the learned tube and the `C/N` box.
- `sparse_RVM_C` fails once it adds the bias basis (`IndexError`), and its EM branch uses undefined constants `a` and `b`. Its working targets are also built from the linear predictor instead of the sigmoid output. Two strict `xfail` tests track these failures.
- `SSBL_RVM_C` repeats the Newton-CG fit nine times per basis update, because its retry loop never breaks. This dominates its run time.
- `RVM_C(update_fn="EM")` kept every basis function on the separable test fixture.
- In `BANANA` and `WAVEFORM`, the 400-row training slice contains only 201 and 210 distinct rows, respectively. Of the 600 test rows, 210 and 215 also occur in the training slice, so results on these splits overstate generalization.
- The Friedman generators use evenly spaced, perfectly collinear input columns instead of independent uniform draws. `F1` repeats one grid in all 10 columns. `F3` applies `tanh` where Friedman's function uses `arctan`.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The suite runs offline and headless (Matplotlib's Agg backend) in under a minute. CI runs the same command. It covers:

- hand-computed kernel values
- a train-and-predict path for every model family and advertised solver variant, on a separable two-blob classification set and a noisy sinc regression set
- RVM predictive standard deviations
- fitted support/relevance vectors and dual constraints
- untrained-model and invalid-parameter errors
- every file loader, compared against the raw files
- the synthetic generators
- this README's quick start

The two `xfail` results are the `sparse_RVM_C` failures listed above.

### Tested versions

| Platform | Python | NumPy | SciPy | scikit-learn | Matplotlib | pytest |
| --- | --- | --- | --- | --- | --- | --- |
| macOS arm64 | 3.11.15 | 1.26.4 | 1.11.4 | 1.3.2 | 3.8.4 | 7.4.4 |
| macOS arm64 | 3.11.15 | 2.4.6 | 1.17.1 | 1.9.1 | 3.11.2 | 9.2.0 |
| macOS arm64 | 3.14.9 | 2.5.5 | 1.18.1 | 1.9.1 | 3.11.2 | 9.2.0 |
| macOS arm64 | 3.15.2 | 2.5.5 | 1.18.1 | 1.9.1 | 3.11.2 | 9.2.0 |
| Linux x86-64 and arm64 | 3.11.18 | 2.4.6 | 1.17.1 | 1.9.1 | 3.11.2 | 9.2.0 |
| Linux x86-64 and arm64 | 3.14.10 | 2.5.5 | 1.18.1 | 1.9.1 | 3.11.2 | 9.2.0 |

The first row holds the lower bounds in `requirements.txt`. The Linux rows ran in Docker containers from the official `python:3.11-slim` and `python:3.14-slim` images (Debian 13), with the same commands as CI. GitHub Actions runs Ubuntu x86-64 with Python 3.11 and 3.14.

## Repository map

| Path | Purpose |
| --- | --- |
| `rvm_class.py` | `RVM_reg`: RVM regression (EM, DD, SSBL) |
| `svm_reg_class.py` | `SVM_reg`: ε-SVR and ν-SVR |
| `RVM_Classification.py` | RVM classification functions, kernels, `predict`, `genRipley`, `main()` experiment |
| `svm_clas_class.py` | `SVM_clas`: C-SVM and ν-SVM classification |
| `data_gen.py` | Synthetic generators and loaders for `Data/` |
| `Data/` | Bundled datasets (see above) |
| `*.ipynb` | Historical notebooks |
| `tests/` | pytest suite |
| `requirements.txt`, `requirements-dev.txt` | Core and test dependencies |
| `.github/workflows/tests.yml` | GitHub Actions workflow |

## References

1. M. E. Tipping. Sparse Bayesian learning and the relevance vector machine. *Journal of Machine Learning Research*, 1:211–244, 2001.
2. M. E. Tipping. Relevance vector machine. U.S. Patent 6,633,857 B1, filed 4 September 1999, issued 14 October 2003; assigned to Microsoft Corporation.
3. M. E. Tipping and A. C. Faul. Fast marginal likelihood maximisation for sparse Bayesian models. In *Proceedings of the Ninth International Workshop on Artificial Intelligence and Statistics* (AISTATS 2003), Key West, FL. PMLR R4:276–283, 2003.
4. B. Schölkopf, A. J. Smola, R. C. Williamson and P. L. Bartlett. New support vector algorithms. *Neural Computation*, 12(5):1207–1245, 2000. doi:10.1162/089976600300015565
5. B. D. Ripley. *Pattern Recognition and Neural Networks*. Cambridge University Press, 1996.

The files in `Data/` are third-party data of unrecorded provenance. They would not fall under the code license.
