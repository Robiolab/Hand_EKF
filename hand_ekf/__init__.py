"""Hand_EKF: state/torque estimation for a 2-DOF finger from IMU data.

Pipeline overview
-----------------
1. :mod:`hand_ekf.config`      -- physical/sensor parameters.
2. :mod:`hand_ekf.dynamics`    -- symbolic Lagrangian dynamics + measurement model.
3. :mod:`hand_ekf.mujoco_model`-- MuJoCo MJCF model of the finger.
4. :mod:`hand_ekf.trajectory`  -- load/resample the recorded trajectory.
5. :mod:`hand_ekf.simulation`  -- inverse dynamics, forward sim, forward kinematics.
6. :mod:`hand_ekf.sensors`     -- synthetic noisy accelerometer measurements.
7. :mod:`hand_ekf.ekf`         -- simple and torque-augmented Extended Kalman Filters.

See ``scripts/run_pipeline.py`` for an end-to-end example.
"""

from __future__ import annotations

from .config import (
    Config,
    DEFAULT_CONFIG,
    FingerGeometry,
    InertialParameters,
    SensorConfig,
    TrajectoryConfig,
)
from .dynamics import DynamicsModel, build_dynamics
from .ekf import AugmentedArmEKF, SimpleArmEKF, ekf_predict, ekf_update
from .mujoco_model import build_model, build_mjcf, print_link_properties
from .sensors import NoisyMeasurements, add_accelerometer_noise
from .simulation import (
    SimulationResult,
    forward_kinematics,
    inverse_dynamics,
    run_torque_simulation,
)
from .trajectory import load_trajectory, resample_trajectory

__all__ = [
    "Config",
    "DEFAULT_CONFIG",
    "FingerGeometry",
    "InertialParameters",
    "SensorConfig",
    "TrajectoryConfig",
    "DynamicsModel",
    "build_dynamics",
    "AugmentedArmEKF",
    "SimpleArmEKF",
    "ekf_predict",
    "ekf_update",
    "build_model",
    "build_mjcf",
    "print_link_properties",
    "NoisyMeasurements",
    "add_accelerometer_noise",
    "SimulationResult",
    "forward_kinematics",
    "inverse_dynamics",
    "run_torque_simulation",
    "load_trajectory",
    "resample_trajectory",
]
