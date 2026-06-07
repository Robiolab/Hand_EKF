"""Extended Kalman Filter for the 2-DOF finger.

Two filter variants are provided:

* :class:`SimpleArmEKF` -- 4-state ``[theta1, omega1, theta2, omega2]`` filter that
  propagates the *unactuated* dynamics (``alpha = M^-1(-V-G)``).
* :class:`AugmentedArmEKF` -- 6-state filter that additionally estimates the two
  joint torques ``[tau1, tau2]`` as a random walk, propagating the full actuated
  dynamics ``M alpha = tau - b*omega - V - G``.

Both share the generic :func:`ekf_predict` / :func:`ekf_update` steps. Jacobians are
computed numerically with finite differences (``scipy.optimize.approx_fprime``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import approx_fprime

from .dynamics import DynamicsModel


# --- Generic EKF steps -------------------------------------------------------
def ekf_predict(f, F_jac, x_hat, P, dt, Q):
    """EKF prediction step.

    ``f(x, dt)`` -> predicted state, ``F_jac(x, dt)`` -> state Jacobian.
    """
    x_minus = f(x_hat, dt)
    F = F_jac(x_hat, dt)
    P_minus = F @ P @ F.T + Q
    return x_minus, P_minus


def ekf_update(x, P, z, h, H, R):
    """EKF update step (Joseph-form covariance update).

    Parameters
    ----------
    x, P:
        Predicted state ``(n,1)`` and covariance ``(n,n)``.
    z:
        Measurement ``(m,1)``.
    h, H:
        Measurement function ``h(x)->(m,1)`` and Jacobian ``H(x)->(m,n)``.
    R:
        Measurement-noise covariance ``(m,m)``.
    """
    H_k = H(x)
    y = z - h(x)                              # innovation
    S = H_k @ P @ H_k.T + R                   # innovation covariance
    K = P @ H_k.T @ np.linalg.inv(S)          # Kalman gain
    x_upd = x + K @ y
    I_KH = np.eye(x.shape[0]) - K @ H_k
    P_upd = I_KH @ P @ I_KH.T + K @ R @ K.T   # Joseph form
    return x_upd, P_upd


def _numerical_jacobian(func, x, n_out, eps=1e-7):
    """Finite-difference Jacobian of ``func: (n,1)->(m,1)`` at ``x``."""
    x_flat = x.flatten()
    n_in = x_flat.shape[0]
    J = np.zeros((n_out, n_in))
    for i in range(n_out):
        def comp(xf, idx=i):
            return func(xf.reshape(-1, 1))[idx, 0]
        J[i, :] = approx_fprime(x_flat, comp, eps)
    return J


# --- 4-state unactuated filter ----------------------------------------------
@dataclass
class SimpleArmEKF:
    """4-state EKF propagating the unactuated finger dynamics."""

    dyn: DynamicsModel

    def f(self, x, dt):
        """State transition ``[theta1, omega1, theta2, omega2] -> next``."""
        theta1, omega1, theta2, omega2 = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        alpha = self.dyn.calc_alpha(theta1, theta2, omega1, omega2)
        a1, a2 = float(alpha[0, 0]), float(alpha[1, 0])
        return np.array([
            [theta1 + dt * omega1],
            [omega1 + dt * a1],
            [theta2 + dt * omega2],
            [omega2 + dt * a2],
        ])

    def F(self, x, dt, eps=1e-7):
        """Numerical state-transition Jacobian (4x4)."""
        return _numerical_jacobian(lambda xc: self.f(xc, dt), x, 4, eps)

    def h(self, x):
        """Accelerometer measurement model (4x1)."""
        theta1, omega1, theta2, omega2 = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        alpha = self.dyn.calc_alpha(theta1, theta2, omega1, omega2)
        a1, a2 = float(alpha[0, 0]), float(alpha[1, 0])
        return self.dyn.h_fun(theta1, omega1, a1, theta2, omega2, a2)

    def H(self, x, eps=1e-7):
        """Numerical measurement Jacobian (4x4)."""
        return _numerical_jacobian(self.h, x, 4, eps)


# --- 6-state augmented (torque-estimating) filter ---------------------------
@dataclass
class AugmentedArmEKF:
    """6-state EKF estimating joint torques alongside the kinematic state.

    State: ``[theta1, omega1, theta2, omega2, tau1, tau2]``.
    """

    dyn: DynamicsModel
    dof_damping: np.ndarray  # model.dof_damping, shape (2,)

    def _alpha(self, theta1, omega1, theta2, omega2, tau):
        M = np.asarray(self.dyn.calc_M(theta1, theta2, omega1, omega2), float)
        V = np.asarray(self.dyn.calc_V(theta1, theta2, omega1, omega2), float).flatten()
        G = np.asarray(self.dyn.calc_G(theta1, theta2, omega1, omega2), float).flatten()
        omega = np.array([omega1, omega2])
        return np.linalg.solve(M, tau - self.dof_damping * omega - V - G)

    def f(self, x, dt):
        """Actuated state transition; torques follow a random walk."""
        theta1, omega1, theta2, omega2 = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        tau = np.array([x[4, 0], x[5, 0]])
        alpha = self._alpha(theta1, omega1, theta2, omega2, tau)
        return np.array([
            [theta1 + dt * omega1],
            [omega1 + dt * alpha[0]],
            [theta2 + dt * omega2],
            [omega2 + dt * alpha[1]],
            [x[4, 0]],
            [x[5, 0]],
        ])

    def F(self, x, dt, eps=1e-7):
        """Numerical state-transition Jacobian (6x6)."""
        return _numerical_jacobian(lambda xc: self.f(xc, dt), x, 6, eps)

    def h(self, x):
        """Accelerometer measurement model (4x1)."""
        theta1, omega1, theta2, omega2 = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        tau = np.array([x[4, 0], x[5, 0]])
        alpha = self._alpha(theta1, omega1, theta2, omega2, tau)
        return self.dyn.h_fun(theta1, omega1, float(alpha[0]),
                              theta2, omega2, float(alpha[1]))

    def H(self, x, eps=1e-7):
        """Numerical measurement Jacobian (4x6)."""
        return _numerical_jacobian(self.h, x, 4, eps)
