"""Module 2: linear system solvers written from scratch."""
import numpy as np


def forward(L, b):
    x = np.zeros(len(b))
    for i in range(len(b)):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


def backward(U, b):
    x = np.zeros(len(b))
    for i in range(len(b) - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gaussian(A, b):
    A, b = np.array(A, float), np.array(b, float)
    n = len(b)
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))  # partial pivoting
        A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]
    return backward(A, b)


def lu(A, b):
    """Doolittle LU with partial pivoting: PA = LU."""
    U, b = np.array(A, float), np.array(b, float)
    n = len(b)
    L = np.zeros((n, n))
    for k in range(n):
        p = k + np.argmax(np.abs(U[k:, k]))
        U[[k, p]], L[[k, p]], b[[k, p]] = U[[p, k]], L[[p, k]], b[[p, k]]
        L[k, k] = 1
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return backward(U, forward(L, b))


def cholesky(A, b):
    """For symmetric positive definite A = L L^T."""
    n = len(b)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    return backward(L.T, forward(L, b))


def qr(X, y):
    """Least squares directly on X (modified Gram-Schmidt)."""
    Q = np.array(X, float)
    n = Q.shape[1]
    R = np.zeros((n, n))
    for k in range(n):
        R[k, k] = np.sqrt(Q[:, k] @ Q[:, k])
        Q[:, k] /= R[k, k]
        for j in range(k + 1, n):
            R[k, j] = Q[:, k] @ Q[:, j]
            Q[:, j] -= R[k, j] * Q[:, k]
    return backward(R, Q.T @ y)


def condition_number(A):
    """1-norm condition number: ||A|| * ||A inverse||."""
    inverse = np.column_stack([lu(A, e) for e in np.eye(len(A))])
    return np.abs(A).sum(axis=0).max() * np.abs(inverse).sum(axis=0).max()