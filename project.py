import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import approx_derivative
import matplotlib.pyplot as plt
from physics import damped_oscillator
from algorithms import *

"""Generate data"""

# System parameters
m = 1.0 # mass
b = 1.0 # damping constant
k = 4.0 # restoring (spring) constant

gamma = b / (2 * m)
omega_0 = np.sqrt(k / m)
theta_true = [gamma, omega_0]

# true position
x = damped_oscillator(*theta_true)

# add noise
rng = np.random.default_rng(0)
sigma = 0.05
x_obs = x + rng.normal(0, sigma, size=x.shape)



theta_guess = [1.0, 1.5]
# initial_guesses = [
#     [0.5, 0.5],
#     [1.0, 1.0],
#     [0.5, 1.5],
#     [1.0, 2.0],
#     [2.0, 1.0],
# ]
guesses = [[0.7, 1.5]]
for theta_guess in guesses:
  print("Guess:", theta_guess)
  print("Actual:", theta_true)
#   theta_recovered = gd_const(x_obs, theta_guess)
#   print("Recovered with GD const:", theta_recovered)
#   theta_recovered = gd_ls(x_obs, theta_guess)
#   print("Recovered with GD LS:", theta_recovered)
  theta_recovered = newton(x_obs, theta_guess)
  print("Recovered with Gauss Newton:", theta_recovered[0])
  theta_recovered = gauss_newton(x_obs, theta_guess)
  print("Recovered with Newton:", theta_recovered[0])
