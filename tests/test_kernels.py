"""Hand-computable kernel values for the four model families.

x = [1, 2], y = [3, 0]:  x.y = 3,  ||x - y||^2 = 8,  ||x - y||_1 = 4.
The 'sigmoid' option is deliberately not covered (see README, "Known issues").
"""
import math

import numpy as np
import pytest

import RVM_Classification as rc
import rvm_class
import svm_clas_class
import svm_reg_class

X = np.array([1.0, 2.0])
Y = np.array([3.0, 0.0])

MODEL_CLASSES = [
    (rvm_class.RVM_reg, rvm_class.ParameterValueError),
    (svm_reg_class.SVM_reg, svm_reg_class.ParameterValueError),
    (svm_clas_class.SVM_clas, svm_clas_class.ParameterValueError),
]


@pytest.mark.parametrize("cls", [c for c, _ in MODEL_CLASSES])
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(kerType="linear"), 3.0 + 1.0),                 # x.y + 1
        (dict(kerType="poly", p=3), (3.0 + 1.0) ** 3),       # (x.y + 1)^p
        (dict(kerType="radial", sigma=2.0), math.exp(-2.0)), # exp(-||x-y||^2 / (2 sigma))
    ],
)
def test_class_kernels(cls, kwargs, expected):
    model = cls(**kwargs)
    assert model.kernel(X, Y) == pytest.approx(expected)
    assert model.kernel(Y, X) == pytest.approx(expected)


def test_rvm_kernel_matrix_is_symmetric_with_unit_radial_diagonal():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    K = rvm_class.RVM_reg(kerType="radial", sigma=0.5).getKernelMatrix(pts)
    assert K.shape == (3, 3)
    np.testing.assert_allclose(K, K.T)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert K[0, 1] == pytest.approx(math.exp(-1.0))  # ||d||^2 = 1, 2 sigma = 1


@pytest.mark.parametrize(
    "kernel, params, expected",
    [
        (rc.gaussianKernel, [0.5], math.exp(-0.5 * 8)),  # RBF: exp(-gamma ||x-y||^2)
        (rc.radialKernel, [0.5], math.exp(-0.5 * 4)),    # Laplacian: exp(-gamma ||x-y||_1)
        (rc.linearKernel, None, 3.0),                    # x.y (no +1)
        (rc.polynomialKernel, [2], (0.5 * 3 + 1) ** 2),  # sklearn: gamma = 1/n_features, coef0 = 1
    ],
)
def test_rvm_classification_kernels(kernel, params, expected):
    K = kernel(X[None, :], Y[None, :], params)
    assert K.shape == (1, 1)
    assert K[0, 0] == pytest.approx(expected)


@pytest.mark.parametrize("cls, error", MODEL_CLASSES)
def test_invalid_kernel_type_is_rejected(cls, error):
    with pytest.raises(error):
        cls(kerType="cubic")


@pytest.mark.parametrize(
    "cls, kwargs, error",
    [
        (rvm_class.RVM_reg, dict(rvmType="ML"), rvm_class.ParameterValueError),
        (svm_reg_class.SVM_reg, dict(svmType="nu"), svm_reg_class.ParameterValueError),
        (svm_clas_class.SVM_clas, dict(svmType="nu"), svm_clas_class.ParameterValueError),
    ],
)
def test_invalid_solver_type_is_rejected(cls, kwargs, error):
    with pytest.raises(error):
        cls(**kwargs)
