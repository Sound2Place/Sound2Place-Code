from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from ikpy.chain import Chain

try:
    from .config import TASK_CFG
except ImportError:
    from config import TASK_CFG


_IK_CHAIN = None
_IK_MASK = None


def _get_ik_chain():
    global _IK_CHAIN, _IK_MASK
    if _IK_CHAIN is None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Link .* is of type 'fixed'.*")
            _IK_CHAIN = Chain.from_urdf_file(
                str(Path(TASK_CFG.urdf_path)),
                base_elements=["robot_base"],
            )
        mask = []
        for link in _IK_CHAIN.links:
            mask.append(getattr(link, "joint_type", None) != "fixed")
        for i, link in enumerate(_IK_CHAIN.links):
            if link.name in {"Base link", "tcp_fixed", "base", "robot_base"}:
                mask[i] = False
        _IK_CHAIN.active_links_mask = mask
        _IK_MASK = np.array(mask, dtype=bool)
    return _IK_CHAIN, _IK_MASK


def world_to_ik(
    world_xyz: np.ndarray | list[float],
    robot_base_z: float | None = None,
) -> np.ndarray:
    xyz = np.asarray(world_xyz, dtype=np.float64).copy()
    if robot_base_z is None:
        robot_base_z = TASK_CFG.robot_base_z
    xyz[2] -= float(robot_base_z)
    return xyz


def ik_to_world(
    ik_xyz: np.ndarray | list[float],
    robot_base_z: float | None = None,
) -> np.ndarray:
    xyz = np.asarray(ik_xyz, dtype=np.float64).copy()
    if robot_base_z is None:
        robot_base_z = TASK_CFG.robot_base_z
    xyz[2] += float(robot_base_z)
    return xyz


def axis_from_roll_pitch(roll: float, pitch: float) -> np.ndarray:
    """Return the target tool Y-axis used by ikpy orientation_mode='Y'."""
    sx = math.sin(pitch)
    sy = -math.sin(roll)
    z_sq = max(1e-8, 1.0 - sx * sx - sy * sy)
    axis = np.array([sx, sy, math.sqrt(z_sq)], dtype=np.float64)
    return axis / (np.linalg.norm(axis) + 1e-9)


def solve_ik(
    target_xyz: np.ndarray | list[float],
    initial_active: np.ndarray | list[float] | None = None,
    yaw_deg: float | None = 15.0,
    orient_axis: str = "Y",
    axis_down: np.ndarray | list[float] | None = None,
    max_attempts: int = 4,
) -> tuple[np.ndarray, float]:
    chain, mask = _get_ik_chain()
    n_act = int(mask.sum())
    q0 = np.zeros(len(chain.links), dtype=np.float64)
    if initial_active is not None:
        q0[mask] = np.asarray(initial_active, dtype=np.float64)
    q0 = _clip_full_to_bounds(chain, q0)

    target = np.asarray(target_xyz, dtype=np.float64)
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if axis_down is not None:
        axis = np.asarray(axis_down, dtype=np.float64)
        axis /= np.linalg.norm(axis) + 1e-9

    best_q = None
    best_err = float("inf")
    for attempt in range(max_attempts):
        qi = q0.copy()
        if attempt > 0:
            noise = np.zeros_like(qi)
            noise[mask] = np.random.uniform(-0.16, 0.16, n_act)
            qi += noise
        qi = _clip_full_to_bounds(chain, qi)
        qf = chain.inverse_kinematics(
            target_position=target,
            target_orientation=axis,
            orientation_mode=orient_axis,
            initial_position=qi,
        )
        for i, link in enumerate(chain.links):
            lo, hi = getattr(link, "bounds", (-np.inf, np.inf))
            if np.isfinite(lo) or np.isfinite(hi):
                qf[i] = np.clip(qf[i], lo, hi)
        err = float(np.linalg.norm(chain.forward_kinematics(qf)[:3, 3] - target))
        if err < best_err:
            best_err = err
            best_q = qf

    if best_q is None:
        raise RuntimeError("IK failed to return a solution")
    qa = best_q[mask].copy()
    if qa.size > 0 and yaw_deg is not None:
        qa[-1] += np.deg2rad(yaw_deg)
        full = best_q.copy()
        full[mask] = qa
        full = _clip_full_to_bounds(chain, full)
        qa = full[mask].copy()
    return qa, best_err


def _clip_full_to_bounds(chain: Chain, q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    for i, link in enumerate(chain.links):
        lo, hi = getattr(link, "bounds", (-np.inf, np.inf))
        if np.isfinite(lo) or np.isfinite(hi):
            out[i] = np.clip(out[i], lo, hi)
    return out


def pose_traj(
    start_q: np.ndarray,
    target_xyz: np.ndarray,
    axis_down: np.ndarray,
    steps: int = 40,
    yaw_deg: float | None = 15.0,
) -> list[np.ndarray]:
    chain, mask = _get_ik_chain()
    qfull = np.zeros(len(chain.links), dtype=np.float64)
    qfull[mask] = np.asarray(start_q, dtype=np.float64)
    fk = chain.forward_kinematics(qfull)
    start_pos = fk[:3, 3].copy()
    start_axis = fk[:3, :3][:, 1].copy()
    start_axis /= np.linalg.norm(start_axis) + 1e-9
    target_axis = np.asarray(axis_down, dtype=np.float64)
    target_axis /= np.linalg.norm(target_axis) + 1e-9

    path = []
    cur = np.asarray(start_q, dtype=np.float64).copy()
    for i in range(1, steps + 1):
        a = i / steps
        pos = (1.0 - a) * start_pos + a * np.asarray(target_xyz, dtype=np.float64)
        axis = (1.0 - a) * start_axis + a * target_axis
        axis /= np.linalg.norm(axis) + 1e-9
        cur, _ = solve_ik(
            pos,
            initial_active=cur,
            yaw_deg=yaw_deg,
            axis_down=axis,
            max_attempts=3,
        )
        path.append(cur.copy())
    return path


def interp_joint_path(q_from: np.ndarray, q_to: np.ndarray, steps: int) -> list[np.ndarray]:
    q_from = np.asarray(q_from, dtype=np.float64)
    q_to = np.asarray(q_to, dtype=np.float64)
    return [((1.0 - (i + 1) / steps) * q_from + ((i + 1) / steps) * q_to) for i in range(steps)]
