"""Symbolic Lagrangian dynamics and measurement model for the 2-DOF finger.

This module reproduces the SymPy derivation from ``Main_notebook.ipynb`` (system
definition section). It builds, from the Lagrangian:

* the manipulator equation terms ``M(q) q'' + V(q, q') + G(q) = tau``,
* the unactuated angular acceleration ``alpha = M^-1 (-V - G)``,
* the accelerometer measurement model ``h`` (link-local specific force incl.
  gravity) and its Jacobian ``H``.

Building the symbolic model is the expensive part (a few seconds), so do it once
via :func:`build_dynamics` and reuse the returned :class:`DynamicsModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy
from sympy.physics.vector import dynamicsymbols

from .config import DEFAULT_CONFIG, InertialParameters, FingerGeometry


@dataclass
class DynamicsModel:
    """Numerical callables derived from the symbolic model.

    All angle/rate arguments are scalars in SI units (rad, rad/s, rad/s^2).
    """

    # Manipulator-equation terms as functions of (theta1, theta2, omega1, omega2).
    calc_M: Callable[..., np.ndarray]
    calc_V: Callable[..., np.ndarray]
    calc_G: Callable[..., np.ndarray]
    # Unactuated angular acceleration alpha = M^-1 (-V - G).
    calc_alpha: Callable[..., np.ndarray]
    # Accelerometer model h(theta1, omega1, alpha1, theta2, omega2, alpha2) -> (4,1).
    h_fun: Callable[..., np.ndarray]
    # Jacobian of h with the same signature -> (4,4).
    H_fun: Callable[..., np.ndarray]

    # Symbolic objects kept around for inspection / advanced use.
    M_sym: sympy.Matrix
    V_sym: sympy.Matrix
    G_sym: sympy.Matrix


def build_dynamics(
    geometry: FingerGeometry = DEFAULT_CONFIG.geometry,
    inertia: InertialParameters = DEFAULT_CONFIG.inertia,
) -> DynamicsModel:
    """Derive the symbolic dynamics and return numerical callables.

    Parameters
    ----------
    geometry, inertia:
        Physical parameters substituted into the symbolic expressions.
    """
    # --- Symbols ------------------------------------------------------------
    theta1, thetadot1, thetaddot1, theta2, thetadot2, thetaddot2 = dynamicsymbols(
        "theta_1 thetadot_1 thetaddot_1 theta_2 thetadot_2 thetaddot_2"
    )
    l0, l1, l2, m2, m3, I1, I2, i1, i2, t = sympy.symbols(
        "L_0 L_1 L_2 m2 m3 I1 I2 i1 i2 t"
    )

    params = {
        l0: geometry.l0,
        l1: geometry.l1,
        i1: geometry.l1 / 2,
        l2: geometry.l2,
        i2: geometry.l2 / 2,
        m2: inertia.m2,
        m3: inertia.m3,
        I1: inertia.I1,
        I2: inertia.I2,
    }

    # --- Centre-of-mass kinematics -----------------------------------------
    x_cb = i1 * sympy.sin(theta1)
    y_cb = i1 * sympy.cos(theta1)
    x_cc = l1 * sympy.sin(theta1) + i2 * sympy.sin(theta1 + theta2)
    y_cc = l0 + l1 * sympy.cos(theta1) + i2 * sympy.cos(theta1 + theta2)

    v_cb_x = sympy.diff(x_cb, t).subs({sympy.diff(theta1, t): thetadot1})
    v_cb_y = sympy.diff(y_cb, t).subs({sympy.diff(theta1, t): thetadot1})
    v_cc_x = sympy.diff(x_cc, t).subs(
        {sympy.diff(theta1, t): thetadot1, sympy.diff(theta2, t): thetadot2}
    )
    v_cc_y = sympy.diff(y_cc, t).subs(
        {sympy.diff(theta1, t): thetadot1, sympy.diff(theta2, t): thetadot2}
    )

    accel_subs = {
        sympy.diff(theta1, t): thetadot1,
        sympy.diff(theta2, t): thetadot2,
        sympy.diff(thetadot1, t): thetaddot1,
        sympy.diff(thetadot2, t): thetaddot2,
    }
    a_cb_x = sympy.diff(v_cb_x, t).subs(accel_subs).simplify()
    a_cb_y = sympy.diff(v_cb_y, t).subs(accel_subs).simplify()
    a_cc_x = sympy.diff(v_cc_x, t).subs(accel_subs).simplify()
    a_cc_y = sympy.diff(v_cc_y, t).subs(accel_subs).simplify()

    v_cb_sq = v_cb_x ** 2 + v_cb_y ** 2
    v_cc_sq = v_cc_x ** 2 + v_cc_y ** 2

    # --- Lagrangian and generalised torques --------------------------------
    E_kin = (
        (0.5 * m2 * v_cb_sq) + 0.5 * I1 * thetadot1 ** 2
        + (0.5 * m3 * v_cc_sq) + 0.5 * I2 * (thetadot1 + thetadot2) ** 2
    )
    E_pot = m2 * 9.81 * y_cb + m3 * 9.81 * y_cc
    lagrangian = E_kin - E_pot

    tau_subs = {
        sympy.diff(thetadot1, t): thetaddot1,
        sympy.diff(thetadot2, t): thetaddot2,
        sympy.diff(theta1, t): thetadot1,
        sympy.diff(theta2, t): thetadot2,
    }
    tau1 = (
        sympy.diff(sympy.diff(lagrangian, thetadot1), t)
        - sympy.diff(lagrangian, theta1)
    ).subs(tau_subs).simplify()
    tau2 = (
        sympy.diff(sympy.diff(lagrangian, thetadot2), t)
        - sympy.diff(lagrangian, theta2)
    ).subs(tau_subs).simplify()

    # --- Split into M (mass), V (Coriolis/centrifugal) and G (gravity) ------
    tau1_exp = sympy.expand(tau1)
    tau2_exp = sympy.expand(tau2)

    M11, M12 = tau1_exp.coeff(thetaddot1), tau1_exp.coeff(thetaddot2)
    M21, M22 = tau2_exp.coeff(thetaddot1), tau2_exp.coeff(thetaddot2)
    M = sympy.Matrix([[M11, M12], [M21, M22]])

    zero_dyn = {thetaddot1: 0, thetaddot2: 0, thetadot1: 0, thetadot2: 0}
    G1 = tau1_exp.subs(zero_dyn).simplify()
    G2 = tau2_exp.subs(zero_dyn).simplify()
    G = sympy.Matrix([[G1], [G2]])

    V1 = sympy.expand(tau1_exp - (M11 * thetaddot1 + M12 * thetaddot2) - G1)
    V2 = sympy.expand(tau2_exp - (M21 * thetaddot1 + M22 * thetaddot2) - G2)
    V = sympy.Matrix([[V1], [V2]])

    M_num = M.subs(params)
    G_num = G.subs(params)
    V_num = V.subs(params)

    # Unactuated angular acceleration (no applied torque, no damping).
    alpha = (M.inv().subs(params)) * (-V_num - G_num)
    alpha_simplified = sympy.simplify(alpha)

    # --- Accelerometer measurement model -----------------------------------
    # Specific force = a_com - g, rotated into each link's local frame.
    a_cb_global = sympy.Matrix([[a_cb_x], [a_cb_y]])
    a_cc_global = sympy.Matrix([[a_cc_x], [a_cc_y]])
    g_vector = sympy.Matrix([[0], [-9.81]])
    f_cb_global = a_cb_global - g_vector
    f_cc_global = a_cc_global - g_vector

    R_link1 = sympy.Matrix(
        [[sympy.cos(theta1), -sympy.sin(theta1)],
         [sympy.sin(theta1), sympy.cos(theta1)]]
    )
    R_link2 = sympy.Matrix(
        [[sympy.cos(theta1 + theta2), -sympy.sin(theta1 + theta2)],
         [sympy.sin(theta1 + theta2), sympy.cos(theta1 + theta2)]]
    )
    h_sensor1 = R_link1.T * f_cb_global
    h_sensor2 = R_link2.T * f_cc_global
    h_matrix = sympy.Matrix(
        [[h_sensor1[0]], [h_sensor1[1]], [h_sensor2[0]], [h_sensor2[1]]]
    ).subs(params)

    # Jacobian of the (pre-gravity-rotation) accelerations wrt the state. This
    # matches the H_matrix assembled in the notebook.
    def _jac_row(expr):
        return [
            sympy.diff(expr, theta1), sympy.diff(expr, thetadot1),
            sympy.diff(expr, theta2), sympy.diff(expr, thetadot2),
        ]

    H_matrix = sympy.Matrix(
        [_jac_row(a_cb_x), _jac_row(a_cb_y), _jac_row(a_cc_x), _jac_row(a_cc_y)]
    ).subs(params)

    # --- Lambdify -----------------------------------------------------------
    state_args = (theta1, theta2, thetadot1, thetadot2)
    meas_args = (theta1, thetadot1, thetaddot1, theta2, thetadot2, thetaddot2)

    return DynamicsModel(
        calc_M=sympy.lambdify(state_args, M_num, "numpy"),
        calc_V=sympy.lambdify(state_args, V_num, "numpy"),
        calc_G=sympy.lambdify(state_args, G_num, "numpy"),
        calc_alpha=sympy.lambdify(state_args, alpha_simplified, "numpy"),
        h_fun=sympy.lambdify(meas_args, h_matrix, "numpy"),
        H_fun=sympy.lambdify(meas_args, H_matrix, "numpy"),
        M_sym=M_num,
        V_sym=V_num,
        G_sym=G_num,
    )
