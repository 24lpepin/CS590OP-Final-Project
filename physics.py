import numpy as np

def damped_oscillator(gamma, omega_0, x0=1.0, v0=0.0, t_max=20.0, n=1000):
    """Return (t, x) for x'' + 2*gamma*x' + omega_0**2 * x = 0
    with x(0) = x0 and x'(0) = v0."""
    t = np.linspace(0, t_max, n)

    # if np.isclose(gamma, omega_0, rtol=1e-12, atol=1e-14):             # critically damped
    if gamma == omega_0:
        x = np.exp(-gamma * t) * (x0 + (v0 + gamma * x0) * t)
    elif gamma < omega_0:                      # underdamped
        w_d = np.sqrt(omega_0**2 - gamma**2)
        A, B = x0, (v0 + gamma * x0) / w_d
        x = np.exp(-gamma * t) * (A * np.cos(w_d * t) + B * np.sin(w_d * t))
    else:                                      # overdamped
        s = np.sqrt(gamma**2 - omega_0**2)
        r1, r2 = -gamma + s, -gamma - s
        c1 = (v0 - r2 * x0) / (r1 - r2)
        c2 = x0 - c1
        x = c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)

    return x