import numpy as np

# ---------------------------------------------------------------------------
# Least-squares problem:  f(theta) = 0.5 * ||y_hat(theta) - y||^2
# y_hat(theta) -> (n_out,)      jac(theta) -> (n_out, n_params)
# hess_y(theta) -> (n_out, n_params, n_params)  (only for the full Hessian)
# ---------------------------------------------------------------------------

def residual(y_hat, y, theta):
    return y_hat(theta) - y


def cost(y_hat, y, theta):
    return 0.5 * np.linalg.norm(residual(y_hat, y, theta)) ** 2


def grad(y_hat, jac, y, theta):
    return jac(theta).T @ residual(y_hat, y, theta)


def hess_gauss_newton(jac, theta):
    J = jac(theta)
    return J.T @ J


def hess_full(y_hat, jac, hess_y, y, theta):
    """Gauss-Newton term + sum_i r_i * Hess(y_hat_i)."""
    r = residual(y_hat, y, theta)
    J = jac(theta)
    return J.T @ J + np.einsum('i,ijk->jk', r, hess_y(theta))


def fd_jac(y_hat, theta, eps=1e-6):
    """Central-difference Jacobian (more accurate than forward differences)."""
    theta = np.asarray(theta, dtype=float)
    cols = []
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = eps
        cols.append((y_hat(theta + e) - y_hat(theta - e)) / (2 * eps))
    return np.stack(cols, axis=1)


def make_problem(y_hat, y, jac=None):
    """Build f(theta), g(theta), H_gn(theta) closures for the solvers below."""
    if jac is None:
        jac = lambda th: fd_jac(y_hat, th)
    f = lambda th: cost(y_hat, y, th)
    g = lambda th: grad(y_hat, jac, y, th)
    H = lambda th: hess_gauss_newton(jac, th)
    return f, g, H


# ---------------------------------------------------------------------------
# Solvers. All take f(theta), grad(theta) and return (theta, n_iters).
# ---------------------------------------------------------------------------

def _converged(obj, prev, tol):
    return abs(obj - prev) / max(abs(prev), 1e-12) < tol


def gd_const(f, fp, theta_init, ss, maxit=1000, tol=1e-8):
    """Gradient descent with a constant step size ss."""
    x = np.array(theta_init, dtype=float)
    it = 0
    for it in range(1, maxit + 1):
        prev = f(x)
        x = x - ss * fp(x)
        if _converged(f(x), prev, tol):
            break
    return x, it


def gd_ls(f, fp, theta_init, ss_init=1.0, maxit=1000, tol=1e-8,
          c=1e-4, beta=0.5, max_backtracks=50):
    """Gradient descent with Armijo backtracking line search."""
    x = np.array(theta_init, dtype=float)
    it = 0
    for it in range(1, maxit + 1):
        fx = f(x)
        g = fp(x)
        g2 = g @ g
        if g2 == 0:
            break
        ss = ss_init
        for _ in range(max_backtracks):
            if f(x - ss * g) <= fx - c * ss * g2:
                break
            ss *= beta
        x = x - ss * g
        if _converged(f(x), fx, tol):
            break
    return x, it


def nt(f, fp, fpp, theta_init, maxit=100, tol=1e-10, damping=0.0,
       printout=False):
    """
    Newton / Gauss-Newton. fpp(theta) returns the Hessian (or GN approximation).
    damping > 0 gives Levenberg-Marquardt style H + damping*I (helps when H
    is singular or ill-conditioned).
    """
    x = np.array(theta_init, dtype=float)
    obj, it = f(x), 0
    for it in range(1, maxit + 1):
        prev = obj
        H = fpp(x)
        if damping > 0:
            H = H + damping * np.eye(len(x))
        x = x - np.linalg.solve(H, fp(x))
        obj = f(x)
        if _converged(obj, prev, tol):
            break
    if printout:
        print(f"Final cost: {obj}")
        print(f"Number of iterations: {it}")
    return x, it


def prox_gd(F, fp, prox, lam, theta_init, ss, maxit=1000, tol=1e-8):
    """
    Proximal gradient descent for F(theta) = smooth(theta) + lam * g(theta).
    F: total objective F(theta), fp: gradient of the smooth part,
    prox(z, lam, ss): proximal operator of ss*lam*g at z.
    """
    x = np.array(theta_init, dtype=float)
    it = 0
    for it in range(1, maxit + 1):
        prev = F(x)
        x = prox(x - ss * fp(x), lam, ss)
        if _converged(F(x), prev, tol):
            break
    return x, it


# ---------------------------------------------------------------------------
# Matrix completion via ADMM (nuclear norm + box constraint |X| <= a)
# Missing entries of Y are marked with `missing` (default -10).
# ---------------------------------------------------------------------------

def mc_admm(Y, lam, a, maxit=500, tol=1e-6, missing=-10, t=2,
            maxit_inner=100, tol_inner=1e-3):
    Omega = (Y != missing).astype(float)

    f_x = lambda X, Z, G: (0.5 * np.sum(Omega * (X - Y) ** 2)
                           + t / 2 * np.linalg.norm(X - Z + G) ** 2)
    grad_x = lambda X, Z, G: Omega * (X - Y) + t * (X - Z + G)
    prox_x = lambda X: np.clip(X, -a, a)

    def prox_nuc(W, thresh):
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        return (U * np.maximum(s - thresh, 0)) @ Vt

    X = np.zeros(Y.shape)
    Z = np.zeros(Y.shape)
    G = np.zeros(Y.shape)
    ss = 1 / (1 + t)  # 1 / Lipschitz constant of grad_x

    for _ in range(maxit):
        X_prev, Z_prev = X.copy(), Z.copy()

        # X-update: proximal gradient on the (box-constrained) subproblem
        for _ in range(maxit_inner):
            prev_obj = f_x(X, Z, G)
            X = prox_x(X - ss * grad_x(X, Z, G))
            if abs(f_x(X, Z, G) - prev_obj) / max(abs(prev_obj), 1e-10) < tol_inner:
                break

        Z = prox_nuc(X + G, lam / t)   # Z-update
        G = G + X - Z                  # scaled dual update

        rel_X = np.linalg.norm(X - X_prev) / max(np.linalg.norm(X_prev), 1e-10)
        rel_Z = np.linalg.norm(Z - Z_prev) / max(np.linalg.norm(Z_prev), 1e-10)
        if rel_X < tol and rel_Z < tol:
            break

    return X
