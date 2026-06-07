# Hand_EKF

State and joint-torque estimation for a 2-DOF finger using an **Extended Kalman
Filter** driven by IMU (accelerometer) measurements. A recorded finger trajectory is
replayed in **MuJoCo** to generate ground-truth motion and synthetic sensor data,
and the EKF reconstructs the joint angles, angular velocities and the applied joint
torques from the accelerometers alone.

This project was originally a single Jupyter notebook
([`Main_notebook.ipynb`](Main_notebook.ipynb)); it has been refactored into the
`hand_ekf` Python package so each stage can be reused and tested independently.

## Project layout

```
hand_ekf/                 # the package
├── config.py             # physical / sensor parameters (single source of truth)
├── dynamics.py           # symbolic Lagrangian dynamics + measurement model (SymPy)
├── mujoco_model.py       # MJCF model of the finger
├── trajectory.py         # load + resample the recorded Tracker trajectory
├── simulation.py         # inverse dynamics, forward simulation, forward kinematics
├── sensors.py            # synthetic noisy accelerometer measurements
├── ekf.py                # SimpleArmEKF (4 states) and AugmentedArmEKF (6 states)
└── plotting.py           # matplotlib helpers
scripts/
├── run_pipeline.py       # end-to-end driver (reproduces the notebook)
└── serial_reader.py      # capture IMU data from a serial port to CSV
data/                     # recorded trajectories and IMU logs
assets/                   # video + Tracker project file
Main_notebook.ipynb       # original exploratory notebook (kept for reference)
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the pipeline

From the project root:

```bash
python scripts/run_pipeline.py                 # run and show plots
python scripts/run_pipeline.py --no-show       # headless
python scripts/run_pipeline.py --save-dir out  # save figures to ./out
python scripts/run_pipeline.py --filter simple # 4-state kinematic EKF
```

The pipeline runs: load trajectory → inverse dynamics → forward simulation →
synthetic sensors → EKF → plots, and prints the final RMSE of the estimated states.

## Using the package directly

```python
from hand_ekf import (
    DEFAULT_CONFIG, build_dynamics, build_model,
    load_trajectory, resample_trajectory,
    inverse_dynamics, run_torque_simulation,
    AugmentedArmEKF, ekf_update,
)

cfg   = DEFAULT_CONFIG
dyn   = build_dynamics(cfg.geometry, cfg.inertia)   # symbolic model (slow, once)
model = build_model(cfg.geometry)

df = load_trajectory()
pos, vel, acel, t = resample_trajectory(df, model.opt.timestep)

tau = inverse_dynamics(model, pos, vel, acel)
sim = run_torque_simulation(model, pos, vel, tau, t)

ekf = AugmentedArmEKF(dyn, model.dof_damping)       # 6-state torque-estimating EKF
```

## Two filter variants

- **`SimpleArmEKF`** — 4 states `[θ1, ω1, θ2, ω2]`, propagates the *unactuated*
  dynamics. Use when torques are unknown and assumed zero.
- **`AugmentedArmEKF`** — 6 states `[θ1, ω1, θ2, ω2, τ1, τ2]`, additionally
  estimates the joint torques as a random walk. This is the variant used in the
  notebook results.

## Data capture

`scripts/serial_reader.py` reads two IMUs (12 channels) from a serial port and logs
them to a timestamped CSV. Adjust `puerto`/`baudrate` at the top of the file before
running.
