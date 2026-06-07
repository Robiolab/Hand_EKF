"""Synthetic accelerometer measurements with quantisation noise.

The clean accelerometer signals from the MuJoCo simulation are corrupted with
zero-mean Gaussian noise whose standard deviation comes from the ADC quantisation
(see :class:`~hand_ekf.config.SensorConfig`). Only the Y and Z axes carry signal
in this planar problem; X is held at zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_CONFIG, SensorConfig


@dataclass
class NoisyMeasurements:
    """Noisy accelerometer measurements for both sensors.

    ``acc1``/``acc2`` are ``(N, 3, 1)`` arrays (column vectors per sample) matching
    the layout consumed by the EKF, where each sample is ``[x=0, acc_y, acc_z]``.
    """

    acc1: np.ndarray
    acc2: np.ndarray

    def stacked_yz(self) -> np.ndarray:
        """Return an ``(N, 4)`` array ``[acc1_y, acc1_z, acc2_y, acc2_z]``."""
        return np.hstack([
            self.acc1[:, 1:3, 0],
            self.acc2[:, 1:3, 0],
        ])


def add_accelerometer_noise(
    sensor1: np.ndarray,
    sensor2: np.ndarray,
    cfg: SensorConfig = DEFAULT_CONFIG.sensor,
) -> NoisyMeasurements:
    """Add quantisation noise to clean accelerometer signals.

    Parameters
    ----------
    sensor1, sensor2:
        ``(N, 3)`` clean accelerometer signals from the simulation.
    cfg:
        Sensor configuration providing the noise std and RNG seed.
    """
    rng = np.random.default_rng(cfg.seed)
    std = cfg.acc_noise_std
    n = len(sensor1)

    acc1 = np.zeros((n, 3, 1))
    acc2 = np.zeros((n, 3, 1))
    for i in range(n):
        acc1[i, 1, 0] = sensor1[i, 1] + rng.standard_normal() * std
        acc1[i, 2, 0] = sensor1[i, 2] + rng.standard_normal() * std
        acc2[i, 1, 0] = sensor2[i, 1] + rng.standard_normal() * std
        acc2[i, 2, 0] = sensor2[i, 2] + rng.standard_normal() * std

    return NoisyMeasurements(acc1=acc1, acc2=acc2)
