import numpy as np
from physics import damped_oscillator
from scipy.optimize._numdiff import approx_derivative
from scipy.optimize import line_search

MAXIT = 100
TOL = 1e-6

def model(theta):
    return damped_oscillator(*theta)

def loss(observations, theta):
    return 0.5 * np.linalg.norm(model(theta) - observations)**2

def gradient(observations, theta):
    residual = model(theta) - observations
    J = approx_derivative(model, theta)

    return J.T @ residual

def hessian_gauss_newton(observations, theta):
    """Gauss-Newton approximation"""
    J = approx_derivative(model, theta)
    return J.T @ J

def hessian(observations, theta):
    """Full hessian"""
    residual = model(theta) - observations
    J = approx_derivative(model, theta)

    H = np.zeros((len(theta), len(theta)))

    for i in range(len(residual)):
        # Hessian of the i-th model output
        H_i = approx_derivative(
            lambda t: approx_derivative(model, t)[i],
            theta
        )

        H += residual[i] * H_i

    return J.T @ J + H

def gd_const(observations, theta_init):
    
    x = np.array(theta_init, dtype=float)
    y = observations

    objective_record = []

    for iteration in range(MAXIT):
        prev_objective = loss(y, x)
        objective_record.append(prev_objective)
        grad = gradient(y, x)

        J = approx_derivative(model, x)
        L = np.linalg.eigvalsh(J.T @ J).max()
        ss = 1 / L

        x = x - ss * grad

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x, objective_record

def gd_ls(observations, theta_init, ss_init=0.01):

    alpha = 1e-4
    beta = 0.5

    x = np.array(theta_init, dtype=float)
    y = observations
    objective_record = []

    for iteration in range(MAXIT):
        prev_objective = loss(y, x)
        objective_record.append(prev_objective)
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

        x = x_new

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x, objective_record

def newton(observations, theta_init):

    x = np.array(theta_init, dtype=float)
    y = observations
    objective_record = []

    for i in range(MAXIT//10):
        prev_objective = loss(y, x)
        objective_record.append(prev_objective)
        grad = gradient(y, x)
        hess = hessian(y, x)
        p = -np.linalg.solve(hess, grad)

        x = x - np.linalg.inv(hess) @ grad

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x, objective_record

def gauss_newton(observations, theta_init):
    x = np.array(theta_init, dtype=float)
    y = observations
    objective_record = []

    for i in range(MAXIT//10):
        prev_objective = loss(y, x)
        objective_record.append(prev_objective)
        grad = gradient(y, x)
        hess = hessian_gauss_newton(y, x)

        x = x - np.linalg.inv(hess) @ grad

        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x, objective_record

def bfgs(observations, theta_init):
    x = np.array(theta_init, dtype=float)
    y = observations
    objective_record = []

    n = len(x)
    I = np.eye(n)
    H = I.copy()

    f = lambda t: loss(y, t)
    g = lambda t: gradient(y, t)

    grad = g(x)
    obj = f(x)

    for i in range(MAXIT):
        prev_objective = loss(y, x)
        objective_record.append(prev_objective)

        p = -H @ grad
        alpha = line_search(f, g, x, p, gfk=grad, old_fval=obj)[0]
        if alpha is None:
            H = I.copy()
            p = -grad
            alpha = 1e-4

        x_new = x + alpha * p
        grad_new = g(x_new)
        obj_new = f(x_new)

        s = x_new - x
        yk = grad_new - grad
        sy = yk @ s

        if sy > 1e-10:
            if i == 0:
                H = (sy / (yk @ yk)) * I
            rho = 1.0 / sy
            H = (I - rho * np.outer(s, yk)) @ H @ (I - rho * np.outer(yk, s)) \
                + rho * np.outer(s, s)

        x, grad, obj = x_new, grad_new, obj_new
        objective = loss(y, x)
        if abs((objective - prev_objective) / prev_objective) < TOL:
            break

    return x, objective_record

def sgd(observations, theta_init):

    x = np.array(theta_init, dtype=float)
    y = observations

    objective_record = []
    x_sum = np.zeros_like(x)

    # Calculate constant step size
    J = approx_derivative(model, x)
    L = np.linalg.eigvalsh(J.T @ J).max()
    ss = 1 / L

    for iteration in range(MAXIT):

        objective_record.append(prev_objective)
        # Randomly select an observation
        i = np.random.randint(len(y))

        # Calculate stochastic gradient
        grad = gradient(y[i:i+1], x)

        # Update parameters
        x = x - ss * grad

        # Accumulate iterates
        x_sum += x

    # Return average iterate
    return x_sum / MAXIT, objective_record