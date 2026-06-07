"""Matplotlib helpers for inspecting the trajectory, sensors and EKF results.

Each function builds and returns a Figure; the caller decides whether to ``show()``
or ``savefig()``. This keeps plotting decoupled from computation so the pipeline can
run headless.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_trajectory(t, pos, vel, acel, df=None):
    """Position/velocity/acceleration of the two joints vs time."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    ax1.plot(t, pos[:, 0], color="dodgerblue", label=r"$\theta_1$", lw=2)
    ax1.plot(t, pos[:, 1], color="tomato", label=r"$\theta_2$", lw=2)
    if df is not None:
        ax1.scatter(df["t"], df["theta1"], color="navy", s=30, alpha=0.6,
                    label=r"orig $\theta_1$", zorder=5)
        ax1.scatter(df["t"], df["theta2"], color="darkred", s=30, alpha=0.6,
                    label=r"orig $\theta_2$", zorder=5)
    ax1.set_title("Joint angles (interpolated vs original)")
    ax1.set_ylabel("Angle [rad]")
    ax1.legend(loc="best")
    ax1.grid(True, ls="--", alpha=0.6)

    ax2.plot(t, vel[:, 0], color="teal", label=r"$\omega_1$", ls="--")
    ax2.plot(t, vel[:, 1], color="darkorange", label=r"$\omega_2$", ls="--")
    ax2.set_title("Angular velocity")
    ax2.set_ylabel("[rad/s]")
    ax2.legend(loc="best")
    ax2.grid(True, ls="--", alpha=0.6)

    ax3.plot(t, acel[:, 0], color="purple", label=r"$\alpha_1$", ls="--")
    ax3.plot(t, acel[:, 1], color="gold", label=r"$\alpha_2$", ls="--")
    ax3.set_title("Angular acceleration")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel(r"[rad/s$^2$]")
    ax3.legend(loc="best")
    ax3.grid(True, ls="--", alpha=0.6)

    fig.tight_layout()
    return fig


def plot_fingertip(pos_c):
    """Fingertip path in the Y-Z plane."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(pos_c[:, 1], pos_c[:, 2], "b-", lw=2, label="Point C")
    ax.set_xlabel("Y [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title("Fingertip trajectory")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_ekf_states(t, x_true, x_ekf, tau_true=None):
    """Compare true vs estimated angles, angular velocities and (if augmented) torques.

    ``x_true`` is ``(N, 4)``; ``x_ekf`` is ``(N, 4)`` or ``(N, 6)``.
    """
    figs = []

    fig_a, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(t, np.rad2deg(x_true[:, 0]), "k-", lw=2, label=r"true $\theta_1$")
    axs[0].plot(t, np.rad2deg(x_ekf[:, 0]), "r--", label=r"EKF $\theta_1$")
    axs[0].set_ylabel(r"$\theta_1$ [deg]"); axs[0].legend(); axs[0].grid(True)
    axs[1].plot(t, np.rad2deg(x_true[:, 2]), "k-", lw=2, label=r"true $\theta_2$")
    axs[1].plot(t, np.rad2deg(x_ekf[:, 2]), "b--", label=r"EKF $\theta_2$")
    axs[1].set_ylabel(r"$\theta_2$ [deg]"); axs[1].set_xlabel("Time [s]")
    axs[1].legend(); axs[1].grid(True)
    fig_a.suptitle("EKF — joint angles", fontweight="bold")
    fig_a.tight_layout()
    figs.append(fig_a)

    fig_w, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(t, np.rad2deg(x_true[:, 1]), "k-", lw=2, label=r"true $\omega_1$")
    axs[0].plot(t, np.rad2deg(x_ekf[:, 1]), "r--", label=r"EKF $\omega_1$")
    axs[0].set_ylabel(r"$\omega_1$ [deg/s]"); axs[0].legend(); axs[0].grid(True)
    axs[1].plot(t, np.rad2deg(x_true[:, 3]), "k-", lw=2, label=r"true $\omega_2$")
    axs[1].plot(t, np.rad2deg(x_ekf[:, 3]), "b--", label=r"EKF $\omega_2$")
    axs[1].set_ylabel(r"$\omega_2$ [deg/s]"); axs[1].set_xlabel("Time [s]")
    axs[1].legend(); axs[1].grid(True)
    fig_w.suptitle("EKF — angular velocities", fontweight="bold")
    fig_w.tight_layout()
    figs.append(fig_w)

    if tau_true is not None and x_ekf.shape[1] >= 6:
        fig_t, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axs[0].plot(t, tau_true[:, 0], "k-", lw=2, label=r"true $\tau_1$")
        axs[0].plot(t, x_ekf[:, 4], "r--", label=r"EKF $\tau_1$")
        axs[0].set_ylabel(r"$\tau_1$ [Nm]"); axs[0].legend(); axs[0].grid(True)
        axs[1].plot(t, tau_true[:, 1], "k-", lw=2, label=r"true $\tau_2$")
        axs[1].plot(t, x_ekf[:, 5], "b--", label=r"EKF $\tau_2$")
        axs[1].set_ylabel(r"$\tau_2$ [Nm]"); axs[1].set_xlabel("Time [s]")
        axs[1].legend(); axs[1].grid(True)
        fig_t.suptitle("EKF — estimated torques", fontweight="bold")
        fig_t.tight_layout()
        figs.append(fig_t)

    return figs


def plot_ekf_errors(t, x_true, x_ekf):
    """Estimation error (deg / deg/s) of the four kinematic states."""
    err = [
        np.rad2deg(x_ekf[:, 0] - x_true[:, 0]),
        np.rad2deg(x_ekf[:, 1] - x_true[:, 1]),
        np.rad2deg(x_ekf[:, 2] - x_true[:, 2]),
        np.rad2deg(x_ekf[:, 3] - x_true[:, 3]),
    ]
    labels = [r"$\theta_1$ [deg]", r"$\omega_1$ [deg/s]",
              r"$\theta_2$ [deg]", r"$\omega_2$ [deg/s]"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for e, lab in zip(err, labels):
        ax.plot(t, e, label=f"error {lab}")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Error")
    ax.set_title("EKF estimation errors")
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    return fig
