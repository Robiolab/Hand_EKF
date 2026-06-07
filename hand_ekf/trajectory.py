"""Load and resample the recorded finger trajectory.

The raw trajectory comes from a Tracker export (``Finger_coordinates.txt``) giving
2D pixel/metre positions of three masses (A=base, B=joint, C=tip). We convert those
to the two joint angles ``theta1``/``theta2`` (relative to mass A), then resample
onto a uniform time grid and compute smoothed angular velocity/acceleration via a
Savitzky-Golay filter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.interpolate as sp_interp
from scipy.signal import savgol_filter

from .config import DEFAULT_CONFIG, DEFAULT_TRAJECTORY_FILE, TrajectoryConfig

COLUMN_NAMES = ["t", "x_A", "y_A", "x_B", "y_B", "x_C", "y_C"]


def load_trajectory(
    path: str | Path = DEFAULT_TRAJECTORY_FILE,
    cfg: TrajectoryConfig = DEFAULT_CONFIG.trajectory,
) -> pd.DataFrame:
    """Load a Tracker export and add ``theta1``/``theta2`` columns.

    The 3 metadata header rows are skipped. Positions are made relative to mass A
    and scaled by ``cfg.fixing_scale`` before the angles are recovered with simple
    trigonometry.
    """
    df = pd.read_csv(path, skiprows=3, header=None, names=COLUMN_NAMES, sep=",")

    s = cfg.fixing_scale
    df["y_B_rel"] = (df["x_B"] - df["x_A"]) * s
    df["z_B_rel"] = (df["y_B"] - df["y_A"]) * s
    df["y_C_rel"] = (df["x_C"] - df["x_A"]) * s
    df["z_C_rel"] = (df["y_C"] - df["y_A"]) * s

    df["theta1"] = np.arctan(df["y_B_rel"] / df["z_B_rel"])
    df["theta2"] = np.arctan(df["y_C_rel"] / df["z_C_rel"]) - df["theta1"]
    return df


def resample_trajectory(
    df: pd.DataFrame,
    timestep: float,
    cfg: TrajectoryConfig = DEFAULT_CONFIG.trajectory,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate the joint angles to a uniform grid and differentiate them.

    Returns ``(pos, vel, acel, t)`` where ``pos``/``vel``/``acel`` are ``(N, 2)``
    arrays (one column per joint) and ``t`` is the ``(N,)`` uniform time vector.

    Cubic-spline interpolation upsamples the angles; a Savitzky-Golay filter both
    smooths them and yields the 1st/2nd derivatives.
    """
    t_orig = df["t"].values
    t_new = np.arange(0, t_orig.max(), timestep)

    cs1 = sp_interp.CubicSpline(t_orig, df["theta1"].values)
    cs2 = sp_interp.CubicSpline(t_orig, df["theta2"].values)
    th1, th2 = cs1(t_new), cs2(t_new)

    window, poly = cfg.smooth_window, cfg.smooth_poly
    th1_s = savgol_filter(th1, window, poly)
    th2_s = savgol_filter(th2, window, poly)

    vel1 = savgol_filter(th1_s, window, poly, deriv=1, delta=timestep)
    vel2 = savgol_filter(th2_s, window, poly, deriv=1, delta=timestep)
    acel1 = savgol_filter(th1_s, window, poly, deriv=2, delta=timestep)
    acel2 = savgol_filter(th2_s, window, poly, deriv=2, delta=timestep)

    pos = np.vstack((th1_s, th2_s)).T
    vel = np.vstack((vel1, vel2)).T
    acel = np.vstack((acel1, acel2)).T
    return pos, vel, acel, t_new
