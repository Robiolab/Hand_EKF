"""MuJoCo-based inverse dynamics, forward simulation and forward kinematics.

Given a desired joint trajectory we (1) solve inverse dynamics for the torques that
realise it, then (2) play those torques back through the simulator to record the
resulting motion plus the on-board accelerometer/gyro readings used by the EKF.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .config import DEFAULT_CONFIG, FingerGeometry


def inverse_dynamics(
    model: mujoco.MjModel,
    pos: np.ndarray,
    vel: np.ndarray,
    acel: np.ndarray,
) -> np.ndarray:
    """Compute the joint torques realising a desired ``(pos, vel, acel)`` trajectory.

    Returns a ``(N, nu)`` array of torques via ``mujoco.mj_inverse``.
    """
    data = mujoco.MjData(model)
    tau = np.zeros((len(pos), model.nu))
    for i in range(len(pos)):
        data.qpos[:] = pos[i]
        data.qvel[:] = vel[i]
        data.qacc[:] = acel[i]
        mujoco.mj_inverse(model, data)
        tau[i, :] = data.qfrc_inverse.copy()
    return tau


@dataclass
class SimulationResult:
    """Outputs of :func:`run_torque_simulation`.

    Attributes
    ----------
    q_hist, qd_hist:
        ``(N, nq)`` / ``(N, nv)`` recorded joint positions and velocities.
    frames:
        List of rendered RGB frames (sub-sampled to roughly ``fps``).
    pos_c:
        ``(N, 3)`` fingertip position from the ``pos_c`` sensor.
    acc_1, acc_2:
        ``(N, 3)`` accelerometer readings at links 1 and 2.
    gyro1, gyro2:
        ``(N, 3)`` gyroscope readings at links 1 and 2.
    true_states:
        List of ground-truth ``(4, 1)`` state vectors
        ``[theta1, omega1, theta2, omega2]``.
    """

    q_hist: np.ndarray
    qd_hist: np.ndarray
    frames: list[np.ndarray]
    pos_c: np.ndarray
    acc_1: np.ndarray
    acc_2: np.ndarray
    gyro1: np.ndarray
    gyro2: np.ndarray
    true_states: list[np.ndarray]


def run_torque_simulation(
    model: mujoco.MjModel,
    q_des: np.ndarray,
    qd_des: np.ndarray,
    tau_des: np.ndarray,
    t_uniform: np.ndarray,
    fps: int = 60,
    render: bool = True,
) -> SimulationResult:
    """Play ``tau_des`` through the simulator and record motion + sensor data.

    The joint state is initialised from the first trajectory sample, then the
    desired torques are applied open-loop. Frames are captured at roughly ``fps``;
    set ``render=False`` to skip rendering (faster, no ``frames``).
    """
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model) if render else None

    frame_skip = max(1, int(len(t_uniform) / (fps * (t_uniform[-1] - t_uniform[0]))))

    q_hist, qd_hist, frames = [], [], []
    pos_c, acc_1, acc_2, gyro1, gyro2, true_states = [], [], [], [], [], []

    data.qpos[:] = q_des[0]
    data.qvel[:] = qd_des[0]

    for i in range(len(q_des)):
        data.ctrl[:] = tau_des[i]
        mujoco.mj_step(model, data)

        pos_c.append(data.sensor("pos_c").data.copy())
        acc_1.append(data.sensor("acc_i1").data.copy())
        acc_2.append(data.sensor("acc_i2").data.copy())
        gyro1.append(data.sensor("gyro1").data.copy())
        gyro2.append(data.sensor("gyro2").data.copy())

        true_states.append(np.array([[data.qpos[0]], [data.qvel[0]],
                                     [data.qpos[1]], [data.qvel[1]]]))

        q_hist.append(data.qpos.copy())
        qd_hist.append(data.qvel.copy())

        if renderer is not None and i % frame_skip == 0:
            renderer.update_scene(data, camera="vista_plana")
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()

    return SimulationResult(
        q_hist=np.array(q_hist),
        qd_hist=np.array(qd_hist),
        frames=frames,
        pos_c=np.array(pos_c),
        acc_1=np.array(acc_1),
        acc_2=np.array(acc_2),
        gyro1=np.array(gyro1),
        gyro2=np.array(gyro2),
        true_states=true_states,
    )


def forward_kinematics(
    theta1: float,
    theta2: float,
    geometry: FingerGeometry = DEFAULT_CONFIG.geometry,
) -> tuple[float, float]:
    """Fingertip (point C) position from the joint angles.

    Returns ``(y, z)``; the X coordinate is always 0 because the finger moves in
    the Y-Z plane.
    """
    yB = geometry.l1 * np.sin(theta1)
    zB = geometry.l0 + geometry.l1 * np.cos(theta1)
    y = -(yB + geometry.l2 * np.sin(theta1 + theta2))
    z = zB + geometry.l2 * np.cos(theta1 + theta2)
    return y, z
