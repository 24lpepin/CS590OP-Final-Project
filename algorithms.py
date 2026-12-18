import numpy as np
from physics import damped_oscillator
from scipy.optimize._numdiff import approx_derivative

MAXIT = 1000
TOL = 1e-15

def model(theta):
    return damped_oscillator(*theta)

def loss(observations, theta):
    return 0.5 * np.linalg.norm(model(theta) - observations)**2

def gradient(observations, theta):
    residual = model(theta) - observations
    J = approx_derivative(model, theta)

    return J.T @ residual

def hessian(observations, theta):
    """Gauss-Newton approximation"""
    J = approx_derivative(model, theta)
    return J.T @ J

def gd_const(observations, theta_init, maxit=MAXIT, tol=TOL):
    
    x = np.array(theta_init, dtype=float)
    y = observations

    for iteration in range(maxit):
        prev_objective = loss(y, x)
        grad = gradient(y, x)

        # Jacobian diagnostics
        J = approx_derivative(model, x)
        L = np.linalg.eigvalsh(J.T @ J).max()
        ss = 1 / L

        x = x - ss * grad

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < tol:
            break

    return x

def gd_ls(observations, theta_init, ss_init=1):

    alpha = 1e-4
    beta = 0.5

    x = np.array(theta_init, dtype=float)
    y = observations

    for iteration in range(MAXIT):
        prev_objective = loss(y, x)
        grad = gradient(y, x)
        grad_norm = np.linalg.norm(grad)

        # Jacobian diagnostics
        J = approx_derivative(model, x)
        column_norms = np.linalg.norm(J, axis=0)

        ss = ss_init
        backtracks = 0

        while True:
            x_new = x - ss * grad

            # Check parameter validity
            if np.any(x_new <= 0):
                objective_new = np.inf
            else:
                objective_new = loss(y, x_new)

            # Armijo condition
            if np.isfinite(objective_new) and objective_new <= (
                prev_objective - alpha/2 * ss * grad_norm**2
            ):
                break

            ss *= beta
            backtracks += 1

            if ss < 1e-12:
                break

        if ss < 1e-12:
            break

        x = x_new

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x