from collections.abc import Callable
import warnings

import numpy as np


def newton(
    x0: np.ndarray,
    grad: Callable[[np.ndarray], np.ndarray],
    hess: Callable[[np.ndarray], np.ndarray],
    delta_max: float,
    delta_min: np.ndarray,
    max_iter: int,
    callback: Callable[[int, np.ndarray, np.ndarray | None], None] = lambda _iter, _x, _delta: None,
) -> np.ndarray:
    '''
    Minimize a function with Newton's method: each step jumps to the minimum of the parabola that matches the
    gradient and the hessian at the current point. The function itself is never evaluated.

    Parameters
    ----------
    x0 : np.ndarray
        Initial guess, close enough to the minimum for the hessian to be positive definite.
    grad, hess : callable
        Return the gradient and the hessian.
    delta_max : float
        Longest step in any direction. Longer ones are shortened, keeping their direction.
    delta_min : np.ndarray
        The optimization has converged once a step is shorter than this in all directions.
    max_iter : int
        Maximum number of steps.
    callback : callable
        Called with the iteration, the current point and the step that led to it (None for ``x0``).

    Raises
    ------
    RuntimeError
        If the hessian is not positive definite, in which case the step may lead away from the minimum.
    '''
    x = x0
    callback(0, x, None)
    for iteration in range(1, max_iter + 1):
        H = hess(x)
        if np.linalg.eigvalsh(H).min() <= 0:
            raise RuntimeError("Optimization failed: the initial guess is too far from the minimum.")
        delta = np.linalg.solve(H, -grad(x))
        delta /= max(1, np.max(np.abs(delta)) / delta_max)
        x = x + delta
        callback(iteration, x, delta)
        if np.all(np.abs(delta) < delta_min):
            print("Optimization converged.")
            return x
    warnings.warn("Maximum number of iterations reached. Optimization may have not converged.")
    return x
