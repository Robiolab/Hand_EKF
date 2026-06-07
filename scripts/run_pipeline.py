"""End-to-end Hand_EKF pipeline.

Reproduces ``Main_notebook.ipynb`` as a single runnable script:

    trajectory -> inverse dynamics -> forward simulation -> sensors -> EKF -> plots

Run from the project root::

    python scripts/run_pipeline.py                 # run + show plots
    python scripts/run_pipeline.py --no-show       # headless (no figures shown)
    python scripts/run_pipeline.py --save-dir out  # save figures to ./out
    python scripts/run_pipeline.py --filter simple # 4-state EKF instead of augmented

The MuJoCo render step is skipped automatically when no display/EGL is available.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running the script directly (python scripts/run_pipeline.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hand_ekf import (  # noqa: E402
    DEFAULT_CONFIG,
    AugmentedArmEKF,
    SimpleArmEKF,
    add_accelerometer_noise,
    build_dynamics,
    build_model,
    ekf_update,
    inverse_dynamics,
    load_trajectory,
    print_link_properties,
    resample_trajectory,
    run_torque_simulation,
)
from hand_ekf import plotting  # noqa: E402
from hand_ekf.config import DEFAULT_TRAJECTORY_FILE  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Hand_EKF estimation pipeline.")
    p.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY_FILE,
                   help="Tracker coordinates file to use.")
    p.add_argument("--filter", choices=["augmented", "simple"], default="augmented",
                   help="EKF variant: 6-state torque-augmented or 4-state kinematic.")
    p.add_argument("--fps", type=int, default=60, help="Render/video frame rate.")
    p.add_argument("--no-render", action="store_true",
                   help="Skip MuJoCo rendering (no frames captured).")
    p.add_argument("--no-show", action="store_true",
                   help="Do not display figures (useful for headless runs).")
    p.add_argument("--save-dir", type=Path, default=None,
                   help="Directory to save figures into (created if missing).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = DEFAULT_CONFIG

    # 1. Symbolic dynamics + MuJoCo model -----------------------------------
    print("Building symbolic dynamics (this takes a few seconds)...")
    dyn = build_dynamics(cfg.geometry, cfg.inertia)
    model = build_model(cfg.geometry)
    print_link_properties(model, cfg.geometry)
    timestep = model.opt.timestep

    # 2. Trajectory ---------------------------------------------------------
    print(f"\nLoading trajectory from {args.trajectory}...")
    df = load_trajectory(args.trajectory, cfg.trajectory)
    pos, vel, acel, t = resample_trajectory(df, timestep, cfg.trajectory)
    print(f"  {len(t)} samples over {t[-1]:.3f} s (dt={timestep} s)")

    # 3. Inverse dynamics + forward simulation ------------------------------
    print("\nComputing inverse dynamics and simulating...")
    tau = inverse_dynamics(model, pos, vel, acel)
    render = not args.no_render
    try:
        sim = run_torque_simulation(model, pos, vel, tau, t, fps=args.fps, render=render)
    except Exception as exc:  # rendering needs a GL context which may be absent
        print(f"  Rendering unavailable ({exc}); retrying without render.")
        sim = run_torque_simulation(model, pos, vel, tau, t, fps=args.fps, render=False)

    sensor1, sensor2 = sim.acc_1, sim.acc_2
    x_true = np.array([s.flatten() for s in sim.true_states])  # (N, 4)

    # 4. Synthetic noisy measurements (for visualisation) -------------------
    measurements = add_accelerometer_noise(sensor1, sensor2, cfg.sensor)

    # 5. EKF ----------------------------------------------------------------
    print(f"\nRunning {args.filter} EKF...")
    R = np.eye(4) * (cfg.sensor.acc_noise_std ** 2) * 100

    if args.filter == "augmented":
        ekf = AugmentedArmEKF(dyn, model.dof_damping)
        x_hat = np.array([[pos[0][0]], [vel[0][0]], [pos[0][1]], [vel[0][1]],
                          [0.0], [0.0]])
        Q = np.diag([1e-6, 1e-4, 1e-6, 1e-4, 1e-10, 1e-10])
        P = np.diag([0.01, 0.01, 0.01, 0.01, 0.001, 0.001])
    else:
        ekf = SimpleArmEKF(dyn)
        x_hat = np.array([[pos[0][0]], [vel[0][0]], [pos[0][1]], [vel[0][1]]])
        Q = np.diag([1e-6, 1e-4, 1e-6, 1e-4])
        P = np.diag([0.01, 0.01, 0.01, 0.01])

    x_hist = [x_hat.copy()]
    for k in range(1, len(t)):
        x_minus = ekf.f(x_hat, timestep)
        F = ekf.F(x_hat, timestep)
        P_minus = F @ P @ F.T + Q
        z = np.array([[sensor1[k, 1]], [sensor1[k, 2]],
                      [sensor2[k, 1]], [sensor2[k, 2]]])
        x_hat, P = ekf_update(x_minus, P_minus, z, ekf.h, ekf.H, R)
        x_hist.append(x_hat.copy())
    x_ekf = np.array(x_hist).squeeze()
    print("  EKF loop finished.")

    rmse = np.sqrt(np.mean((x_ekf[:, :4] - x_true) ** 2, axis=0))
    print(f"  RMSE  theta1={np.rad2deg(rmse[0]):.3f} deg  "
          f"omega1={np.rad2deg(rmse[1]):.3f} deg/s  "
          f"theta2={np.rad2deg(rmse[2]):.3f} deg  "
          f"omega2={np.rad2deg(rmse[3]):.3f} deg/s")

    # 6. Plots --------------------------------------------------------------
    figs = {
        "trajectory": plotting.plot_trajectory(t, pos, vel, acel, df),
        "fingertip": plotting.plot_fingertip(sim.pos_c),
        "ekf_errors": plotting.plot_ekf_errors(t, x_true, x_ekf),
    }
    tau_true = tau if args.filter == "augmented" else None
    for i, fig in enumerate(plotting.plot_ekf_states(t, x_true, x_ekf, tau_true)):
        figs[f"ekf_states_{i}"] = fig

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            out = args.save_dir / f"{name}.png"
            fig.savefig(out, dpi=120)
            print(f"  saved {out}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
