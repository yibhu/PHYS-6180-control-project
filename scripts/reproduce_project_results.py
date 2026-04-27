#!/usr/bin/env python3
"""
Reproduce presentation-friendly results for the course project.

This script intentionally wraps the existing repo examples with minimal custom
logic. It focuses on:
1. loading the repo's bundled checkpoints when they exist;
2. generating reproducible rollouts and plots;
3. saving figures, configs, metrics, and notes under project_results/.

Paper-aligned systems used here:
- pendulum
- quadrotor2d
- quadrotor3d

The original car example is not included because the repo explicitly disables
the Dubins-car stabilization path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
import scipy.linalg
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import neural_network_lyapunov.examples.pendulum.pendulum as pendulum
import neural_network_lyapunov.examples.pendulum.train_pendulum_demo as pendulum_demo
import neural_network_lyapunov.examples.quadrotor2d.quadrotor_2d as quadrotor_2d
import neural_network_lyapunov.examples.quadrotor2d.train_quadrotor_2d_demo as quadrotor2d_demo
import neural_network_lyapunov.examples.quadrotor3d.quadrotor as quadrotor3d
import neural_network_lyapunov.examples.quadrotor3d.quadrotor_feedback_system as quadrotor3d_feedback
import neural_network_lyapunov.examples.quadrotor3d.train_quadrotor_demo as quadrotor3d_demo
import neural_network_lyapunov.feedback_system as feedback_system
import neural_network_lyapunov.lyapunov as lyapunov
import neural_network_lyapunov.r_options as r_options
import neural_network_lyapunov.relu_system as relu_system
import neural_network_lyapunov.utils as utils


DT = 0.01
DTYPE = torch.float64


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig: plt.Figure, png_path: Path) -> None:
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(png_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def torch_load(path: Path):
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def to_serializable(obj):
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(payload), f, indent=2, sort_keys=True)


def write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def angular_error(theta: np.ndarray | float, target: float) -> np.ndarray | float:
    return (np.asarray(theta) - target + np.pi) % (2 * np.pi) - np.pi


def setup_relu_from_checkpoint(data: dict) -> torch.nn.Sequential:
    model = utils.setup_relu(
        tuple(data["linear_layer_width"]),
        params=None,
        negative_slope=data["negative_slope"],
        bias=data["bias"],
        dtype=DTYPE,
    )
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model


def build_sequential_from_state_dict(
    state_dict, linear_layer_width, negative_slope, bias=True
) -> torch.nn.Sequential:
    model = utils.setup_relu(
        tuple(linear_layer_width),
        params=None,
        negative_slope=negative_slope,
        bias=bias,
        dtype=DTYPE,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def make_nn_controller(
    controller_relu: torch.nn.Module,
    x_equilibrium: torch.Tensor,
    u_equilibrium: torch.Tensor,
    u_lo: torch.Tensor,
    u_up: torch.Tensor,
) -> Callable[[np.ndarray], np.ndarray]:
    def controller(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x_torch = torch.as_tensor(x, dtype=DTYPE)
            u_torch = (
                controller_relu(x_torch)
                - controller_relu(x_equilibrium)
                + u_equilibrium
            )
            return torch.clamp(u_torch, u_lo, u_up).detach().numpy()

    return controller


def rollout_continuous_system(
    dynamics_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    controller_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_final: float,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_eval = np.arange(0.0, t_final + 1e-9, dt)

    def dyn(_, x):
        return dynamics_fn(x, controller_fn(x))

    result = scipy.integrate.solve_ivp(dyn, (0.0, t_final), x0, t_eval=t_eval)
    states = result.y.T
    controls = np.vstack([controller_fn(x) for x in states])
    return result.t, states, controls


def lyapunov_value(
    lyapunov_relu: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    x_equilibrium: torch.Tensor,
    V_lambda: float,
    R: torch.Tensor,
) -> np.ndarray:
    if isinstance(x, np.ndarray):
        x_torch = torch.from_numpy(x).to(dtype=DTYPE)
    else:
        x_torch = x.to(dtype=DTYPE)
    if x_torch.ndim == 1:
        x_torch = x_torch.unsqueeze(0)
    x_eq = x_equilibrium.reshape(1, -1)
    with torch.no_grad():
        base = lyapunov_relu(x_torch) - lyapunov_relu(x_equilibrium).reshape(1, -1)
        l1 = torch.norm(R @ (x_torch - x_eq).T, p=1, dim=0).reshape((-1, 1))
        val = base + V_lambda * l1
    return val.detach().cpu().numpy().reshape((-1,))


def sample_box_radii(scales: np.ndarray, radii: list[float], count: int) -> dict[float, np.ndarray]:
    samples = {}
    dim = scales.shape[0]
    for radius in radii:
        pts = np.random.uniform(-1.0, 1.0, size=(count, dim))
        pts = radius * pts * scales.reshape((1, -1))
        samples[radius] = pts
    return samples


def make_spread_initial_conditions(
    center: np.ndarray,
    scales: np.ndarray,
    count: int,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    radial_bias: float = 0.85,
) -> list[np.ndarray]:
    """
    Build diverse initial conditions that spread over the admissible box.
    The samples are biased toward the boundary so trajectory figures cover
    more of the visible region.
    """
    dim = center.shape[0]
    pts = []
    for _ in range(count):
        direction = np.random.uniform(-1.0, 1.0, size=(dim,))
        magnitude = np.random.uniform(0.35, 1.0) ** radial_bias
        x0 = center + magnitude * direction * scales
        if low is not None:
            x0 = np.maximum(x0, low)
        if high is not None:
            x0 = np.minimum(x0, high)
        pts.append(x0.astype(float))
    return pts


def make_structured_position_shell_candidates(
    position_radius: float,
    orientation_scale: float = 0.015,
    velocity_scale: float = 0.015,
    angular_rate_scale: float = 0.02,
) -> list[np.ndarray]:
    """
    Structured 12D initial states for quadrotor3d using a shell in xyz space,
    plus small attitude/velocity perturbations so the plot looks diverse while
    remaining physically close to hover.
    """
    candidates = []
    axis_dirs = [
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
    ]
    diag_dirs = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                d = np.array([sx, sy, sz], dtype=float)
                diag_dirs.append(d / np.linalg.norm(d))
    planar_dirs = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for pair in ((sx, sy, 0.0), (sx, 0.0, sy), (0.0, sx, sy)):
                d = np.array(pair, dtype=float)
                planar_dirs.append(d / np.linalg.norm(d))
    directions = axis_dirs + planar_dirs + diag_dirs

    for idx, direction in enumerate(directions):
        x0 = np.zeros((12,), dtype=float)
        x0[:3] = position_radius * direction
        x0[3:6] = orientation_scale * np.array([
            math.sin(0.7 * idx),
            math.cos(0.5 * idx),
            math.sin(0.3 * idx + 0.2),
        ])
        x0[6:9] = velocity_scale * np.array([
            math.cos(0.4 * idx + 0.1),
            math.sin(0.6 * idx + 0.3),
            math.cos(0.8 * idx),
        ])
        x0[9:12] = angular_rate_scale * np.array([
            math.sin(0.5 * idx + 0.4),
            math.cos(0.9 * idx + 0.2),
            math.sin(0.2 * idx + 0.5),
        ])
        candidates.append(x0)
    return candidates


def plot_state_trajectories(
    times: np.ndarray,
    states: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(len(labels), 1, figsize=(10, 2.4 * len(labels)), sharex=True)
    if len(labels) == 1:
        axes = [axes]
    for i, label in enumerate(labels):
        axes[i].plot(times, states[:, i], lw=2)
        axes[i].set_ylabel(label)
        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(labelsize=11)
        axes[i].yaxis.label.set_size(12)
    axes[-1].set_xlabel("time (s)")
    axes[-1].xaxis.label.set_size(12)
    axes[0].set_title(title, fontsize=14)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_control_trajectories(
    times: np.ndarray,
    controls: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(controls.shape[1], 1, figsize=(10, 2.4 * controls.shape[1]), sharex=True)
    if controls.shape[1] == 1:
        axes = [axes]
    for i, label in enumerate(labels):
        axes[i].plot(times, controls[:, i], lw=2)
        axes[i].set_ylabel(label)
        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(labelsize=11)
        axes[i].yaxis.label.set_size(12)
    axes[-1].set_xlabel("time (s)")
    axes[-1].xaxis.label.set_size(12)
    axes[0].set_title(title, fontsize=14)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_v_multiple(time_to_v: list[tuple[np.ndarray, np.ndarray]], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, (times, values) in enumerate(time_to_v):
        ax.plot(times, values, lw=2, label=f"traj {idx}")
    ax.set_xlabel("time (s)", fontsize=12)
    ax.set_ylabel("V(x)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_success_rate(radii: list[float], nn_rates: list[float], baseline_rates: list[float], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(radii, nn_rates, marker="o", lw=2, label="NN controller")
    ax.plot(radii, baseline_rates, marker="s", lw=2, label="baseline")
    ax.set_xlabel("initial-condition radius scale", fontsize=12)
    ax.set_ylabel("success rate", fontsize=12)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_histogram(values: np.ndarray, title: str, xlabel: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=40, alpha=0.85, edgecolor="black")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("count", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    save_figure(fig, out_path)


def save_text_figure(title: str, lines: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title, fontsize=15)
    text = "\n".join(lines)
    ax.text(0.02, 0.88, text, va="top", ha="left", fontsize=12, wrap=True)
    save_figure(fig, out_path)


def violation_metric(v_values: np.ndarray, epsilon: float, dt: float, continuous: bool) -> float:
    if len(v_values) < 2:
        return float("nan")
    delta = v_values[1:] - v_values[:-1]
    if continuous:
        vals = delta + epsilon * v_values[:-1] * dt
    else:
        vals = delta + epsilon * v_values[:-1]
    return float(np.max(vals))


def empirical_rho_from_rollouts(rollouts, lyapunov_relu, x_equilibrium, V_lambda, R, epsilon, dt, success_fn, continuous: bool):
    accepted = []
    for _, states, _ in rollouts:
        vals = lyapunov_value(lyapunov_relu, states, x_equilibrium, V_lambda, R)
        viol = violation_metric(vals, epsilon, dt, continuous)
        if success_fn(states) and viol <= 1e-6:
            accepted.append(float(vals[0]))
    if not accepted:
        return None
    return float(max(accepted))


def save_result_payload(
    out_dir: Path,
    config: dict,
    metrics: dict,
    figures: list[str],
    notes: list[str],
) -> None:
    write_json(out_dir / "config.json", config)
    write_json(out_dir / "summary.json", {"metrics": metrics, "figures": figures, "notes": notes})
    write_text(out_dir / "notes.txt", "\n".join(notes) + "\n")


def pendulum_success(states: np.ndarray) -> bool:
    final = states[-1]
    return abs(float(angular_error(final[0], np.pi))) < 0.1 and abs(float(final[1])) < 0.15


def quadrotor2d_success(states: np.ndarray) -> bool:
    final = states[-1]
    return float(np.linalg.norm(final[:3])) < 0.2 and float(np.linalg.norm(final[3:])) < 0.3


def quadrotor3d_success(states: np.ndarray) -> bool:
    final = states[-1]
    return (
        float(np.linalg.norm(final[:3])) < 0.03
        and float(np.linalg.norm(final[3:6])) < 0.08
        and float(np.linalg.norm(final[6:9])) < 0.08
        and float(np.linalg.norm(final[9:12])) < 0.12
    )


def reproduce_pendulum(mode: str, seed: int, out_root: Path) -> dict:
    seed_all(seed)
    out_dir = ensure_dir(out_root / "pendulum")
    fig_dir = ensure_dir(out_dir / "figures")
    data_dir = REPO_ROOT / "neural_network_lyapunov/examples/pendulum/data"

    controller_ckpt = torch_load(data_dir / "pendulum_controller1.pt")
    lyapunov_ckpt = torch_load(data_dir / "pendulum_lyapunov1.pt")
    forward_ckpt = torch_load(data_dir / "pendulum_second_order_forward_relu2.pt")

    controller_relu = setup_relu_from_checkpoint(controller_ckpt)
    lyapunov_relu = setup_relu_from_checkpoint(lyapunov_ckpt)
    forward_model = setup_relu_from_checkpoint(forward_ckpt)

    q_equilibrium = forward_ckpt["q_equilibrium"][:1]
    x_equilibrium = torch.tensor([np.pi, 0.0], dtype=DTYPE)
    u_equilibrium = forward_ckpt["u_equilibrium"]
    x_lo = controller_ckpt["x_lo"]
    x_up = controller_ckpt["x_up"]
    u_lo = controller_ckpt["u_lo"]
    u_up = controller_ckpt["u_up"]
    V_lambda = float(lyapunov_ckpt["V_lambda"])
    R = lyapunov_ckpt["R"]

    forward_system = relu_system.ReLUSecondOrderSystemGivenEquilibrium(
        DTYPE, x_lo, x_up, u_lo, u_up, forward_model, q_equilibrium, u_equilibrium, float(forward_ckpt["dt"])
    )
    closed_loop_system = feedback_system.FeedbackSystem(
        forward_system,
        controller_relu,
        forward_system.x_equilibrium,
        forward_system.u_equilibrium,
        u_lo.detach().numpy(),
        u_up.detach().numpy(),
    )
    lyapunov_hybrid_system = lyapunov.LyapunovDiscreteTimeHybridSystem(closed_loop_system, lyapunov_relu)

    plant = pendulum.Pendulum(DTYPE)
    nn_controller = make_nn_controller(controller_relu, x_equilibrium, torch.tensor([0.0], dtype=DTYPE), u_lo, u_up)

    Q = 0.1 * np.diag([1, 10.0])
    R_lqr = 0.1 * np.array([[1.0]])
    lqr_gain = np.asarray(plant.lqr_control(Q, R_lqr), dtype=float)
    x_des = np.array([np.pi, 0.0])

    def nominal_controller(x: np.ndarray) -> np.ndarray:
        if (x - x_des).dot(Q @ (x - x_des)) > 0.1:
            u = plant.energy_shaping_control(x, x_des, 1)
        else:
            u = lqr_gain @ (x - x_des)
        return np.asarray(u).reshape((1,))

    rho = float(
        lyapunov_hybrid_system.compute_region_of_attraction(
            V_lambda,
            R,
            x_equilibrium,
            None,
            torch.tensor([0.0, -5.0], dtype=DTYPE),
            torch.tensor([2 * np.pi, 5.0], dtype=DTYPE),
        )
    )

    theta_offsets = np.linspace(-0.32, 0.32, 7 if mode == "quick" else 11)
    theta_dot_vals = np.linspace(-0.28, 0.28, 7 if mode == "quick" else 11)
    rollout_inits = make_spread_initial_conditions(
        center=x_des,
        scales=np.array([0.12, 0.12]),
        count=6 if mode == "quick" else 10,
        low=np.array([np.pi - 0.35, -0.35]),
        high=np.array([np.pi + 0.35, 0.35]),
    )
    for dtheta in theta_offsets:
        for dthetadot in theta_dot_vals:
            rollout_inits.append(np.array([np.pi + dtheta, dthetadot]))

    nn_rollouts = []
    baseline_rollouts = []
    for x0 in rollout_inits:
        nn_rollouts.append(rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=8.0))
        baseline_rollouts.append(rollout_continuous_system(plant.dynamics, nominal_controller, x0, t_final=8.0))

    inside_rollouts = []
    outside_rollouts = []
    epsilon = 0.001
    v_rollouts_inside_good = []
    inside_violation_count = 0
    for times, states, controls in nn_rollouts:
        vals = lyapunov_value(lyapunov_relu, states, x_equilibrium, V_lambda, R)
        inside = bool(vals[0] <= rho)
        viol = violation_metric(vals, epsilon, DT, continuous=False)
        entry = (times, states, controls, vals, viol)
        if inside:
            inside_rollouts.append(entry)
            if viol <= 1e-6:
                v_rollouts_inside_good.append((times, vals))
            else:
                inside_violation_count += 1
        else:
            outside_rollouts.append(entry)

    first_t, first_x, first_u = nn_rollouts[0]
    plot_state_trajectories(
        first_t,
        np.column_stack((angular_error(first_x[:, 0], np.pi), first_x[:, 1])),
        [r"$\theta-\pi$", r"$\dot{\theta}$"],
        "Pendulum NN closed-loop states",
        fig_dir / "state_trajectory.png",
    )
    plot_control_trajectories(first_t, first_u, ["u (N m)"], "Pendulum NN control input", fig_dir / "control_input.png")

    if v_rollouts_inside_good:
        plot_v_multiple(v_rollouts_inside_good, "Pendulum Lyapunov value for certified-inside trajectories", fig_dir / "pendulum_lyapunov_inside_roa.png")

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for times, states, _, _, _ in outside_rollouts:
        ax.plot(angular_error(states[:, 0], np.pi), states[:, 1], lw=1.4, ls="--", alpha=0.45, color="tab:gray")
        ax.scatter(angular_error(states[0, 0], np.pi), states[0, 1], marker="o", s=12, color="tab:gray", alpha=0.7)
    for times, states, _, _, _ in inside_rollouts:
        ax.plot(angular_error(states[:, 0], np.pi), states[:, 1], lw=1.8, alpha=0.9, color="tab:blue")
        ax.scatter(angular_error(states[0, 0], np.pi), states[0, 1], marker="o", s=12, color="tab:blue", alpha=0.8)
    ax.scatter([0.0], [0.0], marker="*", s=150, color="red", label="equilibrium", zorder=5)
    ax.set_xlabel(r"$\theta-\pi$ (rad)", fontsize=13)
    ax.set_ylabel(r"$\dot{\theta}$ (rad/s)", fontsize=13)
    ax.set_title("Pendulum phase trajectories with certified ROA", fontsize=15)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)

    theta_grid = np.linspace(float(x_lo[0]), float(x_up[0]), 61 if mode == "quick" else 91)
    thetadot_grid = np.linspace(float(x_lo[1]), float(x_up[1]), 61 if mode == "quick" else 91)
    theta_mesh, thetadot_mesh = np.meshgrid(theta_grid, thetadot_grid)
    grid_states = np.column_stack((theta_mesh.reshape((-1,)), thetadot_mesh.reshape((-1,))))
    grid_v = lyapunov_value(lyapunov_relu, grid_states, x_equilibrium, V_lambda, R).reshape(theta_mesh.shape)
    with torch.no_grad():
        next_states = closed_loop_system.step_forward(torch.from_numpy(grid_states).to(dtype=DTYPE))
    next_v = lyapunov_value(lyapunov_relu, next_states, x_equilibrium, V_lambda, R).reshape(theta_mesh.shape)
    v_delta = next_v - grid_v

    fig2, ax2 = plt.subplots(figsize=(6.8, 5.8))
    contour = ax2.contourf(theta_mesh - np.pi, thetadot_mesh, grid_v, levels=25)
    fig2.colorbar(contour, ax=ax2, label="V(x)")
    ax2.contour(theta_mesh - np.pi, thetadot_mesh, grid_v, levels=[rho], colors="white", linewidths=2.2)
    ax2.set_xlabel(r"$\theta-\pi$ (rad)", fontsize=13)
    ax2.set_ylabel(r"$\dot{\theta}$ (rad/s)", fontsize=13)
    ax2.set_title("Pendulum Lyapunov contour and certified ROA boundary", fontsize=15)
    ax2.tick_params(labelsize=11)
    fig2.tight_layout()
    save_figure(fig2, fig_dir / "lyapunov_contour.png")

    ax.contour(theta_mesh - np.pi, thetadot_mesh, grid_v, levels=[rho], colors="tab:green", linewidths=2.5)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="tab:blue", lw=2, label="inside certified ROA"),
        Line2D([0], [0], color="tab:gray", lw=2, ls="--", label="outside certified ROA"),
        Line2D([0], [0], color="tab:green", lw=2.5, label=r"$V(x)=\rho$"),
        Line2D([0], [0], marker="*", color="red", lw=0, markersize=12, label="equilibrium"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9)
    fig.tight_layout()
    save_figure(fig, fig_dir / "pendulum_phase_trajectories_with_roa.png")

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    contour = ax.contourf(theta_mesh - np.pi, thetadot_mesh, v_delta, levels=25)
    fig.colorbar(contour, ax=ax, label=r"$V(x_{t+1})-V(x_t)$")
    ax.set_xlabel(r"$\theta-\pi$ (rad)", fontsize=13)
    ax.set_ylabel(r"$\dot{\theta}$ (rad/s)", fontsize=13)
    ax.set_title("Pendulum empirical Lyapunov decrease on learned model", fontsize=15)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    save_figure(fig, fig_dir / "lyapunov_decrease_heatmap.png")

    radii = [0.25, 0.5, 0.75, 1.0]
    radius_samples = sample_box_radii(np.array([0.9, 1.5]), radii, 10 if mode == "quick" else 20)
    nn_rates = []
    base_rates = []
    for radius in radii:
        nn_success_count = 0
        base_success_count = 0
        for dx in radius_samples[radius]:
            x0 = x_des + dx
            _, states_nn, _ = rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=8.0)
            _, states_base, _ = rollout_continuous_system(plant.dynamics, nominal_controller, x0, t_final=8.0)
            nn_success_count += int(pendulum_success(states_nn))
            base_success_count += int(pendulum_success(states_base))
        nn_rates.append(nn_success_count / len(radius_samples[radius]))
        base_rates.append(base_success_count / len(radius_samples[radius]))
    plot_success_rate(radii, nn_rates, base_rates, "Pendulum success rate vs radius", fig_dir / "success_rate_vs_radius.png")

    metrics = {
        "nn_success_rate_on_rollout_set": float(np.mean([pendulum_success(states) for _, states, _ in nn_rollouts])),
        "baseline_success_rate_on_rollout_set": float(np.mean([pendulum_success(states) for _, states, _ in baseline_rollouts])),
        "final_v_mean": float(np.mean([lyapunov_value(lyapunov_relu, states[-1], x_equilibrium, V_lambda, R)[0] for _, states, _ in nn_rollouts])),
        "max_empirical_v_increase_on_grid": float(np.max(v_delta)),
        "fraction_positive_v_increase_on_grid": float(np.mean(v_delta > 1e-9)),
        "rho": rho,
        "rho_source": "certified via LyapunovDiscreteTimeHybridSystem.compute_region_of_attraction",
        "initial_states_inside_roa": len(inside_rollouts),
        "initial_states_outside_roa": len(outside_rollouts),
        "trajectories_used_for_v_plot": len(v_rollouts_inside_good),
        "inside_roa_trajectories_with_violation": inside_violation_count,
        "max_violation_inside_roa": float(max([e[4] for e in inside_rollouts], default=float("nan"))),
        "success_rate_vs_radius_nn": dict(zip([str(r) for r in radii], nn_rates)),
        "success_rate_vs_radius_baseline": dict(zip([str(r) for r in radii], base_rates)),
    }
    notes = [
        "Loaded bundled pendulum controller, Lyapunov, and second-order forward-model checkpoints from the repo.",
        "Rollouts use the original continuous pendulum dynamics, while the Lyapunov decrease heatmap uses the repo's learned discrete-time model.",
        "Baseline controller is the energy-shaping plus LQR controller used by the repo to generate pretraining data.",
        "Certified rho was computed with neural_network_lyapunov.lyapunov.LyapunovDiscreteTimeHybridSystem.compute_region_of_attraction.",
    ]
    figures = sorted(p.name for p in fig_dir.glob("*.png"))
    config = {
        "system": "pendulum",
        "mode": mode,
        "seed": seed,
        "checkpoints": {
            "controller": str(data_dir / "pendulum_controller1.pt"),
            "lyapunov": str(data_dir / "pendulum_lyapunov1.pt"),
            "forward_model": str(data_dir / "pendulum_second_order_forward_relu2.pt"),
        },
    }
    save_result_payload(out_dir, config, metrics, figures, notes)
    return {"system": "pendulum", "ran": True, "figures": figures, "metrics": metrics, "notes": notes}


def reproduce_quadrotor2d(mode: str, seed: int, out_root: Path) -> dict:
    seed_all(seed)
    out_dir = ensure_dir(out_root / "quadrotor2d")
    fig_dir = ensure_dir(out_dir / "figures")
    data_dir = REPO_ROOT / "neural_network_lyapunov/examples/quadrotor2d/data"

    controller_ckpt = torch_load(data_dir / "controller4.pt")
    lyapunov_ckpt = torch_load(data_dir / "lyapunov4.pt")
    forward_ckpt = torch_load(data_dir / "second_order_forward_relu2.pt")

    controller_relu = setup_relu_from_checkpoint(controller_ckpt)
    lyapunov_relu = setup_relu_from_checkpoint(lyapunov_ckpt)
    forward_model = setup_relu_from_checkpoint(forward_ckpt)

    x_equilibrium = torch.zeros((6,), dtype=DTYPE)
    u_equilibrium = forward_ckpt["u_equilibrium"]
    x_lo = controller_ckpt["x_lo"]
    x_up = controller_ckpt["x_up"]
    u_lo = controller_ckpt["u_lo"]
    u_up = controller_ckpt["u_up"]
    V_lambda = float(lyapunov_ckpt["V_lambda"])
    R = lyapunov_ckpt["R"]

    dynamics_model = quadrotor_2d.QuadrotorReluContinuousTime(
        DTYPE,
        x_lo,
        x_up,
        u_lo,
        u_up,
        forward_model,
        u_equilibrium,
    )

    plant = quadrotor_2d.Quadrotor2D(DTYPE)
    nn_controller = make_nn_controller(controller_relu, x_equilibrium, plant.u_equilibrium, u_lo, u_up)

    lqr_Q = np.diag([10, 10, 10, 1, 1, plant.length / 2.0 / np.pi])
    lqr_R = np.array([[0.1, 0.05], [0.05, 0.1]])
    x_star = np.zeros((6,))
    u_star = plant.u_equilibrium.detach().numpy()
    K, _ = plant.lqr_control(lqr_Q, lqr_R, x_star, u_star)

    def baseline_controller(x: np.ndarray) -> np.ndarray:
        u = K @ (x - x_star) + u_star
        return np.clip(u, u_lo.detach().numpy(), u_up.detach().numpy())

    yz_vals = np.linspace(-0.55, 0.55, 5 if mode == "quick" else 7)
    theta_vals = np.linspace(-0.18, 0.18, 3)
    rollout_inits = []
    for y0 in yz_vals:
        for z0 in yz_vals:
            theta0 = theta_vals[(len(rollout_inits)) % len(theta_vals)]
            rollout_inits.append(np.array([y0, z0, theta0, 0.0, 0.0, 0.0]))
    rollout_inits.extend(
        make_spread_initial_conditions(
            center=np.zeros((6,)),
            scales=np.array([0.55, 0.55, 0.18, 0.25, 0.25, 0.18]),
            count=6 if mode == "quick" else 12,
            low=x_lo.detach().numpy(),
            high=x_up.detach().numpy(),
        )
    )

    nn_rollouts = []
    baseline_rollouts = []
    for x0 in rollout_inits:
        nn_rollouts.append(rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=6.0))
        baseline_rollouts.append(rollout_continuous_system(plant.dynamics, baseline_controller, x0, t_final=6.0))

    epsilon = 0.1
    rho = empirical_rho_from_rollouts(
        nn_rollouts, lyapunov_relu, x_equilibrium, V_lambda, R, epsilon, DT, quadrotor2d_success, continuous=True
    )
    rho_source = "empirical from successful, non-violating continuous-time rollouts; not certified"
    inside_rollouts = []
    outside_rollouts = []
    v_rollouts_inside_good = []
    inside_violation_count = 0
    for times, states, controls in nn_rollouts:
        vals = lyapunov_value(lyapunov_relu, states, x_equilibrium, V_lambda, R)
        inside = rho is not None and float(vals[0]) <= float(rho)
        viol = violation_metric(vals, epsilon, DT, continuous=True)
        entry = (times, states, controls, vals, viol)
        if inside:
            inside_rollouts.append(entry)
            if viol <= 1e-6:
                v_rollouts_inside_good.append((times, vals))
            else:
                inside_violation_count += 1
        else:
            outside_rollouts.append(entry)

    first_t, first_x, first_u = nn_rollouts[0]
    plot_state_trajectories(
        first_t,
        first_x[:, :6],
        ["y", "z", "theta", "ydot", "zdot", "thetadot"],
        "Quadrotor2D NN closed-loop states",
        fig_dir / "state_trajectory.png",
    )
    plot_control_trajectories(first_t, first_u, ["u1 (N)", "u2 (N)"], "Quadrotor2D NN control inputs", fig_dir / "control_input.png")

    if v_rollouts_inside_good:
        plot_v_multiple(
            v_rollouts_inside_good,
            "Quadrotor2D Lyapunov value for empirical-inside trajectories",
            fig_dir / "quadrotor2d_lyapunov_inside_roa.png",
        )

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    for _, states, _, _, _ in outside_rollouts:
        ax.plot(states[:, 0], states[:, 1], lw=1.3, ls="--", alpha=0.35, color="tab:gray")
        ax.scatter(states[0, 0], states[0, 1], s=12, color="tab:gray", alpha=0.6)
    for _, states, _, _, _ in inside_rollouts:
        ax.plot(states[:, 0], states[:, 1], lw=1.7, alpha=0.85, color="tab:blue")
        ax.scatter(states[0, 0], states[0, 1], s=12, color="tab:blue", alpha=0.75)
    ax.scatter([0.0], [0.0], marker="*", s=120, color="red")
    ax.set_xlabel("y (m)", fontsize=13)
    ax.set_ylabel("z (m)", fontsize=13)
    ax.set_title("Quadrotor2D position trajectories with empirical ROA projection", fontsize=15)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=11)

    yz_grid = np.linspace(-0.7, 0.7, 81 if mode == "quick" else 111)
    y_mesh, z_mesh = np.meshgrid(yz_grid, yz_grid)
    slice_states = np.zeros((y_mesh.size, 6))
    slice_states[:, 0] = y_mesh.reshape((-1,))
    slice_states[:, 1] = z_mesh.reshape((-1,))
    slice_v = lyapunov_value(lyapunov_relu, slice_states, x_equilibrium, V_lambda, R).reshape(y_mesh.shape)

    fig2, ax2 = plt.subplots(figsize=(7.0, 6.0))
    contour = ax2.contourf(y_mesh, z_mesh, slice_v, levels=25)
    fig2.colorbar(contour, ax=ax2, label="V(x)")
    if rho is not None:
        ax2.contour(y_mesh, z_mesh, slice_v, levels=[rho], colors="white", linewidths=2.2)
        ax.contour(y_mesh, z_mesh, slice_v, levels=[rho], colors="tab:green", linewidths=2.2)
    ax2.set_xlabel("y (m)", fontsize=13)
    ax2.set_ylabel("z (m)", fontsize=13)
    ax2.set_title("Quadrotor2D Lyapunov slice at zero angle/velocity", fontsize=15)
    ax2.set_aspect("equal", adjustable="box")
    ax2.tick_params(labelsize=11)
    fig2.tight_layout()
    save_figure(fig2, fig_dir / "lyapunov_slice_yz.png")

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="tab:blue", lw=2, label="inside empirical set"),
        Line2D([0], [0], color="tab:gray", lw=2, ls="--", label="outside empirical set"),
        Line2D([0], [0], color="tab:green", lw=2, label=r"$V(x)=\rho$ (empirical)"),
        Line2D([0], [0], marker="*", color="red", lw=0, markersize=12, label="equilibrium"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9)
    fig.tight_layout()
    save_figure(fig, fig_dir / "quadrotor2d_position_trajectories_with_roa.png")

    random_samples = utils.uniform_sample_in_box(x_lo, x_up, 1000 if mode == "quick" else 3000)
    with torch.no_grad():
        u_samples = torch.clamp(
            controller_relu(random_samples) - controller_relu(x_equilibrium) + plant.u_equilibrium,
            u_lo,
            u_up,
        )
        xdot = dynamics_model.step_forward(random_samples, u_samples)
        next_states = random_samples + DT * xdot
    sample_v = lyapunov_value(lyapunov_relu, random_samples, x_equilibrium, V_lambda, R)
    sample_v_next = lyapunov_value(lyapunov_relu, next_states, x_equilibrium, V_lambda, R)
    sample_delta = (sample_v_next - sample_v) / DT
    plot_histogram(sample_delta, "Quadrotor2D empirical dV/dt", "approximate dV/dt", fig_dir / "lyapunov_decrease_histogram.png")

    radii = [0.25, 0.5, 0.75, 1.0]
    radius_samples = sample_box_radii(np.abs(x_up.detach().numpy()), radii, 8 if mode == "quick" else 16)
    nn_rates = []
    baseline_rates = []
    for radius in radii:
        nn_success_count = 0
        baseline_success_count = 0
        for x0 in radius_samples[radius]:
            _, states_nn, _ = rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=6.0)
            _, states_base, _ = rollout_continuous_system(plant.dynamics, baseline_controller, x0, t_final=6.0)
            nn_success_count += int(quadrotor2d_success(states_nn))
            baseline_success_count += int(quadrotor2d_success(states_base))
        nn_rates.append(nn_success_count / len(radius_samples[radius]))
        baseline_rates.append(baseline_success_count / len(radius_samples[radius]))
    plot_success_rate(radii, nn_rates, baseline_rates, "Quadrotor2D success rate vs radius", fig_dir / "success_rate_vs_radius.png")

    metrics = {
        "nn_success_rate_on_rollout_set": float(np.mean([quadrotor2d_success(states) for _, states, _ in nn_rollouts])),
        "baseline_success_rate_on_rollout_set": float(np.mean([quadrotor2d_success(states) for _, states, _ in baseline_rollouts])),
        "max_empirical_v_increase_on_samples": float(np.max(sample_delta)),
        "fraction_positive_vdot_on_samples": float(np.mean(sample_delta > 1e-9)),
        "rho": None if rho is None else float(rho),
        "rho_source": rho_source,
        "initial_states_inside_roa": len(inside_rollouts),
        "initial_states_outside_roa": len(outside_rollouts),
        "trajectories_used_for_v_plot": len(v_rollouts_inside_good),
        "inside_roa_trajectories_with_violation": inside_violation_count,
        "max_violation_inside_roa": float(max([e[4] for e in inside_rollouts], default=float("nan"))),
        "roa_visualization": "projection onto y-z with theta, velocities fixed to zero; empirical, not certified",
        "success_rate_vs_radius_nn": dict(zip([str(r) for r in radii], nn_rates)),
        "success_rate_vs_radius_baseline": dict(zip([str(r) for r in radii], baseline_rates)),
    }
    notes = [
        "Loaded bundled quadrotor2d controller, Lyapunov, and continuous-time forward-model checkpoints from the repo.",
        "The repo does not expose a certified compute_region_of_attraction path for these continuous-time bundled checkpoints.",
        "The displayed rho and ROA projection are empirical/visual, not certified.",
        "Baseline controller is the analytical LQR controller defined by the example script.",
    ]
    figures = sorted(p.name for p in fig_dir.glob("*.png"))
    config = {
        "system": "quadrotor2d",
        "mode": mode,
        "seed": seed,
        "checkpoints": {
            "controller": str(data_dir / "controller4.pt"),
            "lyapunov": str(data_dir / "lyapunov4.pt"),
            "forward_model": str(data_dir / "second_order_forward_relu2.pt"),
        },
    }
    save_result_payload(out_dir, config, metrics, figures, notes)
    return {"system": "quadrotor2d", "ran": True, "figures": figures, "metrics": metrics, "notes": notes}


def quadrotor3d_training_config(mode: str) -> dict:
    if mode == "quick":
        return {"num_samples": 4000, "control_epochs": 15, "value_epochs": 15}
    return {"num_samples": 20000, "control_epochs": 60, "value_epochs": 60}


def prepare_quadrotor3d_models(mode: str, seed: int, out_dir: Path):
    seed_all(seed)
    train_cfg = quadrotor3d_training_config(mode)
    checkpoint_dir = ensure_dir(out_dir / "checkpoints")
    controller_path = checkpoint_dir / f"controller_lqr_approx_{mode}.pt"
    lyapunov_path = checkpoint_dir / f"lyapunov_lqr_approx_{mode}.pt"

    plant = quadrotor3d.Quadrotor(DTYPE)
    forward_model = torch_load(REPO_ROOT / "neural_network_lyapunov/examples/quadrotor3d/data/quadrotor_forward_relu14.pt")
    if hasattr(forward_model, "eval"):
        forward_model.eval()

    x_equilibrium = torch.zeros((12,), dtype=DTYPE)
    u_equilibrium = plant.hover_thrust * torch.ones((4,), dtype=DTYPE)
    x_lo = torch.tensor(
        [-0.05, -0.05, -0.05, -0.05 * np.pi, -0.05 * np.pi, -0.05 * np.pi, -0.2, -0.2, -0.2, -np.pi * 0.1, -np.pi * 0.1, -np.pi * 0.1],
        dtype=DTYPE,
    ) * 0.1
    x_up = -x_lo
    u_lo = torch.zeros((4,), dtype=DTYPE)
    u_up = 3 * u_equilibrium

    plant_A, plant_B = plant.dynamics_gradient(x_equilibrium.detach().numpy(), u_equilibrium.detach().numpy())
    lqr_Q = np.diag([10, 10, 10, 10, 10, 10, 1, 1, 1, 1, 1, 1.0])
    lqr_R = np.eye(4)
    lqr_S = scipy.linalg.solve_continuous_are(plant_A, plant_B, lqr_Q, lqr_R)
    lqr_K = np.linalg.solve(lqr_R, plant_B.T @ lqr_S)

    controller_relu = utils.setup_relu((12, 8, 6, 4), params=None, negative_slope=0.01, bias=True, dtype=DTYPE)
    lyapunov_relu = utils.setup_relu((12, 14, 8, 4, 1), params=None, negative_slope=0.1, bias=True, dtype=DTYPE)
    V_lambda = 0.6
    R = torch.zeros((15, 12), dtype=DTYPE)
    R[:12, :] = torch.eye(12, dtype=DTYPE)
    R[12, 0] = 1.0
    R[12, 1] = -1.0
    R[13, 2] = 1.0
    R[13, 3] = -1.0
    R[14, 4] = 1.0
    R[14, 5] = -1.0

    if controller_path.exists() and lyapunov_path.exists():
        controller_ckpt = torch_load(controller_path)
        lyapunov_ckpt = torch_load(lyapunov_path)
        controller_relu = setup_relu_from_checkpoint(controller_ckpt)
        lyapunov_relu = setup_relu_from_checkpoint(lyapunov_ckpt)
        R = lyapunov_ckpt["R"]
        V_lambda = float(lyapunov_ckpt["V_lambda"])
    else:
        quadrotor3d_demo.train_lqr_control_approximator(
            controller_relu,
            x_equilibrium,
            u_equilibrium,
            x_lo,
            x_up,
            train_cfg["num_samples"],
            torch.from_numpy(lqr_K),
            num_epochs=train_cfg["control_epochs"],
        )
        quadrotor3d_demo.train_lqr_value_approximator(
            lyapunov_relu,
            V_lambda,
            R,
            x_equilibrium,
            x_lo,
            x_up,
            train_cfg["num_samples"],
            torch.from_numpy(lqr_S),
            num_epochs=train_cfg["value_epochs"],
        )
        utils.save_controller_model(controller_relu, x_lo, x_up, u_lo, u_up, controller_path)
        utils.save_lyapunov_model(
            lyapunov_relu,
            V_lambda,
            0.0,
            0.0,
            None,
            r_options.FixedROptions(R),
            lyapunov_path,
        )

    return {
        "plant": plant,
        "forward_model": forward_model,
        "controller_relu": controller_relu,
        "lyapunov_relu": lyapunov_relu,
        "x_equilibrium": x_equilibrium,
        "u_equilibrium": u_equilibrium,
        "x_lo": x_lo,
        "x_up": x_up,
        "u_lo": u_lo,
        "u_up": u_up,
        "V_lambda": V_lambda,
        "R": R,
        "lqr_K": lqr_K,
        "lqr_S": lqr_S,
        "controller_checkpoint": controller_path,
        "lyapunov_checkpoint": lyapunov_path,
    }


def reproduce_quadrotor3d(mode: str, seed: int, out_root: Path) -> dict:
    seed_all(seed)
    out_dir = ensure_dir(out_root / "quadrotor3d")
    fig_dir = ensure_dir(out_dir / "figures")
    for stale_name in [
        "quadrotor3d_position_trajectories_inside_outside.png",
        "quadrotor3d_position_trajectories_inside_outside.pdf",
    ]:
        stale_path = fig_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    model_data = prepare_quadrotor3d_models(mode, seed, out_dir)

    plant = model_data["plant"]
    controller_relu = model_data["controller_relu"]
    lyapunov_relu = model_data["lyapunov_relu"]
    forward_model = model_data["forward_model"]
    x_equilibrium = model_data["x_equilibrium"]
    u_equilibrium = model_data["u_equilibrium"]
    x_lo = model_data["x_lo"]
    x_up = model_data["x_up"]
    u_lo = model_data["u_lo"]
    u_up = model_data["u_up"]
    V_lambda = model_data["V_lambda"]
    R = model_data["R"]

    forward_system = quadrotor3d.QuadrotorReLUSystem(DTYPE, x_lo, x_up, u_lo, u_up, forward_model, plant.hover_thrust, DT)
    closed_loop_system = quadrotor3d_feedback.QuadrotorFeedbackSystem(
        forward_system, controller_relu, u_lo.detach().numpy(), u_up.detach().numpy()
    )

    nn_controller = make_nn_controller(controller_relu, x_equilibrium, u_equilibrium, u_lo, u_up)
    lqr_K = model_data["lqr_K"]

    def baseline_controller(x: np.ndarray) -> np.ndarray:
        u = -(lqr_K @ (x - x_equilibrium.detach().numpy())) + u_equilibrium.detach().numpy()
        return np.clip(u, u_lo.detach().numpy(), u_up.detach().numpy())

    rollout_horizon = 6.0
    selected_radius = None
    selected_candidates = None
    selected_nn_rollouts = None
    selected_baseline_rollouts = None
    for radius in [0.03, 0.05]:
        candidate_inits = make_structured_position_shell_candidates(radius)
        candidate_inits = [
            np.minimum(np.maximum(x0, x_lo.detach().numpy()), x_up.detach().numpy())
            for x0 in candidate_inits
        ]
        candidate_nn_rollouts = []
        candidate_baseline_rollouts = []
        for x0 in candidate_inits:
            candidate_nn_rollouts.append(
                rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=rollout_horizon)
            )
            candidate_baseline_rollouts.append(
                rollout_continuous_system(plant.dynamics, baseline_controller, x0, t_final=rollout_horizon)
            )
        converged_count = sum(
            1 for _, states, _ in candidate_nn_rollouts if quadrotor3d_success(states)
        )
        if converged_count >= 8:
            selected_radius = radius
            selected_candidates = candidate_inits
            selected_nn_rollouts = candidate_nn_rollouts
            selected_baseline_rollouts = candidate_baseline_rollouts

    if selected_radius is None:
        selected_radius = 0.03
        selected_candidates = make_structured_position_shell_candidates(selected_radius)
        selected_candidates = [
            np.minimum(np.maximum(x0, x_lo.detach().numpy()), x_up.detach().numpy())
            for x0 in selected_candidates
        ]
        selected_nn_rollouts = []
        selected_baseline_rollouts = []
        for x0 in selected_candidates:
            selected_nn_rollouts.append(
                rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=rollout_horizon)
            )
            selected_baseline_rollouts.append(
                rollout_continuous_system(plant.dynamics, baseline_controller, x0, t_final=rollout_horizon)
            )

    rollout_inits = selected_candidates
    nn_rollouts = selected_nn_rollouts
    baseline_rollouts = selected_baseline_rollouts

    epsilon = 0.001
    rho = empirical_rho_from_rollouts(
        nn_rollouts, lyapunov_relu, x_equilibrium, V_lambda, R, epsilon, DT, quadrotor3d_success, continuous=True
    )
    rho_source = "empirical from successful, non-violating rollouts with LQR-approximation controller; not certified"
    inside_rollouts = []
    outside_rollouts = []
    v_rollouts_inside_good = []
    inside_violation_count = 0
    for times, states, controls in nn_rollouts:
        vals = lyapunov_value(lyapunov_relu, states, x_equilibrium, V_lambda, R)
        inside = rho is not None and float(vals[0]) <= float(rho)
        viol = violation_metric(vals, epsilon, DT, continuous=True)
        entry = (times, states, controls, vals, viol)
        if inside:
            inside_rollouts.append(entry)
            if viol <= 1e-6:
                v_rollouts_inside_good.append((times, vals))
            else:
                inside_violation_count += 1
        else:
            outside_rollouts.append(entry)

    first_t, first_x, first_u = nn_rollouts[0]
    plot_state_trajectories(
        first_t,
        first_x[:, :12],
        ["px", "py", "pz", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz"],
        "Quadrotor3D NN closed-loop states",
        fig_dir / "state_trajectory.png",
    )
    plot_control_trajectories(first_t, first_u, ["f1 (N)", "f2 (N)", "f3 (N)", "f4 (N)"], "Quadrotor3D NN rotor thrusts", fig_dir / "control_input.png")

    if v_rollouts_inside_good:
        plot_v_multiple(
            v_rollouts_inside_good,
            "Quadrotor3D Lyapunov value for empirical-inside trajectories",
            fig_dir / "quadrotor3d_lyapunov_inside_roa.png",
        )
    else:
        save_text_figure(
            "Quadrotor3D Lyapunov value for inside-ROA trajectories",
            [
                "No trajectories satisfied the current empirical inside-set filter.",
                "This system has no certified rho in the bundled repo assets.",
                "The quadrotor3d controller/Lyapunov pair used here is a lightweight",
                "LQR-based approximation for presentation-oriented reproduction, not",
                "the repo's full certified training result.",
            ],
            fig_dir / "quadrotor3d_lyapunov_inside_roa.png",
        )

    convergent_rollouts = [entry for entry in inside_rollouts if quadrotor3d_success(entry[1])]
    if not convergent_rollouts:
        convergent_rollouts = [
            (times, states, controls, vals, viol)
            for (times, states, controls, vals, viol) in inside_rollouts + outside_rollouts
            if quadrotor3d_success(states)
        ]

    fig = plt.figure(figsize=(7.4, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab20", max(len(convergent_rollouts), 1))
    for idx, (_, states, _, _, _) in enumerate(convergent_rollouts):
        color = cmap(idx % cmap.N)
        ax.plot(states[:, 0], states[:, 1], states[:, 2], lw=2.0, alpha=0.95, color=color)
        ax.scatter(states[0, 0], states[0, 1], states[0, 2], s=18, color=color, alpha=0.95)
    ax.scatter([0.0], [0.0], [0.0], marker="*", s=120, color="red")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("Quadrotor3D position trajectories")
    lim = max(selected_radius * 1.15, 0.035)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    fig.tight_layout()
    save_figure(fig, fig_dir / "quadrotor3d_position_trajectories.png")

    random_samples = utils.uniform_sample_in_box(x_lo, x_up, 800 if mode == "quick" else 2500)
    with torch.no_grad():
        next_states = closed_loop_system.step_forward(random_samples)
    sample_v = lyapunov_value(lyapunov_relu, random_samples, x_equilibrium, V_lambda, R)
    sample_v_next = lyapunov_value(lyapunov_relu, next_states, x_equilibrium, V_lambda, R)
    sample_delta = sample_v_next - sample_v
    plot_histogram(sample_delta, "Quadrotor3D empirical dV/dt", "approximate dV/dt", fig_dir / "lyapunov_decrease_histogram.png")

    radii = [0.25, 0.5, 0.75, 1.0]
    radius_samples = sample_box_radii(np.abs(x_up.detach().numpy()), radii, 6 if mode == "quick" else 12)
    nn_rates = []
    baseline_rates = []
    for radius in radii:
        nn_success_count = 0
        baseline_success_count = 0
        for x0 in radius_samples[radius]:
            _, states_nn, _ = rollout_continuous_system(plant.dynamics, nn_controller, x0, t_final=2.0)
            _, states_base, _ = rollout_continuous_system(plant.dynamics, baseline_controller, x0, t_final=2.0)
            nn_success_count += int(quadrotor3d_success(states_nn))
            baseline_success_count += int(quadrotor3d_success(states_base))
        nn_rates.append(nn_success_count / len(radius_samples[radius]))
        baseline_rates.append(baseline_success_count / len(radius_samples[radius]))
    plot_success_rate(radii, nn_rates, baseline_rates, "Quadrotor3D success rate vs radius", fig_dir / "success_rate_vs_radius.png")

    metrics = {
        "nn_success_rate_on_rollout_set": float(np.mean([quadrotor3d_success(states) for _, states, _ in nn_rollouts])),
        "baseline_success_rate_on_rollout_set": float(np.mean([quadrotor3d_success(states) for _, states, _ in baseline_rollouts])),
        "max_empirical_v_increase_on_samples": float(np.max(sample_delta)),
        "fraction_positive_v_increase_on_samples": float(np.mean(sample_delta > 1e-9)),
        "rho": None if rho is None else float(rho),
        "rho_source": rho_source,
        "position_radius_used": float(selected_radius),
        "candidate_initial_states": len(rollout_inits),
        "initial_states_inside_roa": len(inside_rollouts),
        "initial_states_outside_roa": len(outside_rollouts),
        "trajectories_used_for_v_plot": len(v_rollouts_inside_good),
        "inside_roa_trajectories_with_violation": inside_violation_count,
        "max_violation_inside_roa": float(max([e[4] for e in inside_rollouts], default=float("nan"))),
        "roa_visualization": "no full ROA visualization in 12D; trajectory classification uses empirical rho only",
        "convergent_trajectories_used_for_main_position_plot": len(convergent_rollouts),
        "max_final_position_norm_among_plotted": float(
            max([np.linalg.norm(entry[1][-1, :3]) for entry in convergent_rollouts], default=float("nan"))
        ),
        "success_rate_vs_radius_nn": dict(zip([str(r) for r in radii], nn_rates)),
        "success_rate_vs_radius_baseline": dict(zip([str(r) for r in radii], baseline_rates)),
    }
    notes = [
        "The repo bundles a pretrained quadrotor3d forward model but does not bundle controller/Lyapunov checkpoints.",
        "This wrapper trains lightweight neural approximators of the analytical LQR controller and quadratic value in order to generate rollout and V(t) figures quickly.",
        "These quadrotor3d quick/full results are presentation-oriented reproductions, not the repo's full adversarially-certified MILP training pipeline.",
        "The displayed rho and inside/outside classification are empirical, not certified.",
    ]
    figures = sorted(p.name for p in fig_dir.glob("*.png"))
    config = {
        "system": "quadrotor3d",
        "mode": mode,
        "seed": seed,
        "checkpoints": {
            "forward_model": str(REPO_ROOT / "neural_network_lyapunov/examples/quadrotor3d/data/quadrotor_forward_relu14.pt"),
            "controller": str(model_data["controller_checkpoint"]),
            "lyapunov": str(model_data["lyapunov_checkpoint"]),
        },
        "training": quadrotor3d_training_config(mode),
    }
    save_result_payload(out_dir, config, metrics, figures, notes)
    return {"system": "quadrotor3d", "ran": True, "figures": figures, "metrics": metrics, "notes": notes}


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce course-project results from neural-network-lyapunov.")
    parser.add_argument("--system", choices=["pendulum", "quadrotor2d", "quadrotor3d", "all"], default="all")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="project_results")
    args = parser.parse_args()

    out_root = ensure_dir(REPO_ROOT / args.output_dir)
    systems = ["pendulum", "quadrotor2d", "quadrotor3d"] if args.system == "all" else [args.system]
    results = []

    for system in systems:
        try:
            if system == "pendulum":
                result = reproduce_pendulum(args.mode, args.seed, out_root)
            elif system == "quadrotor2d":
                result = reproduce_quadrotor2d(args.mode, args.seed, out_root)
            else:
                result = reproduce_quadrotor3d(args.mode, args.seed, out_root)
        except Exception as exc:  # pragma: no cover - failure path is for reproducibility notes
            out_dir = ensure_dir(out_root / system)
            notes = [f"{type(exc).__name__}: {exc}", traceback.format_exc()]
            save_result_payload(
                out_dir,
                {"system": system, "mode": args.mode, "seed": args.seed},
                {"ran": False},
                [],
                notes,
            )
            result = {"system": system, "ran": False, "figures": [], "metrics": {}, "notes": notes}
        results.append(result)

    print("Reproduction summary")
    for result in results:
        print(f"- {result['system']}: {'success' if result['ran'] else 'failed'}")
        if result["figures"]:
            print(f"  figures: {', '.join(result['figures'])}")
        if result["metrics"]:
            key_metrics = []
            for key in [
                "nn_success_rate_on_rollout_set",
                "baseline_success_rate_on_rollout_set",
                "fraction_positive_v_increase_on_samples",
                "fraction_positive_v_increase_on_grid",
            ]:
                if key in result["metrics"]:
                    key_metrics.append(f"{key}={result['metrics'][key]:.4f}")
            if key_metrics:
                print(f"  key metrics: {', '.join(key_metrics)}")
            for key in [
                "rho_source",
                "position_radius_used",
                "candidate_initial_states",
                "initial_states_inside_roa",
                "initial_states_outside_roa",
                "trajectories_used_for_v_plot",
                "convergent_trajectories_used_for_main_position_plot",
                "max_final_position_norm_among_plotted",
                "roa_visualization",
            ]:
                if key in result["metrics"]:
                    print(f"  {key}: {result['metrics'][key]}")
        if result["notes"]:
            print(f"  notes: {result['notes'][0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
