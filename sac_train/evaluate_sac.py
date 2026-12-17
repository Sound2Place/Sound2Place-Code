from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

try:
    from .config import SAC_CFG, TASK_CFG
    from .env import AdaptivePlaceEnv
    from .train_sac import SACAgent, run_episode
except ImportError:
    from config import SAC_CFG, TASK_CFG
    from env import AdaptivePlaceEnv
    from train_sac import SACAgent, run_episode


def evaluate(
    ckpt: str,
    episodes: int,
    record: bool,
    robot_base_offset_z: float,
    camera: str = "agentview",
    use_cem: bool = True,
    eval_tool_roll_deg: float = 0.0,
    eval_tool_pitch_deg: float = 0.0,
    input_modality: str | None = None,
    summary_path: str | None = None,
):
    clean_modality = str(input_modality or getattr(SAC_CFG, "input_modality", "vision_audio")).strip()
    sac_cfg = replace(SAC_CFG, input_modality=clean_modality)
    agent = SACAgent(sac_cfg=sac_cfg)
    ep = agent.load(ckpt, load_buffer=False)
    print(f"loaded checkpoint ep={ep}: {ckpt}")
    print(f"input_modality={clean_modality}")

    cem_residual = None
    if use_cem and bool(getattr(agent, "flat_refine_frozen", False)):
        best = getattr(agent.cem_refiner, "best_residual", None)
        if best is not None:
            cem_residual = np.asarray(best, dtype=np.float32)
            print(f"applying flat CEM best residual {cem_residual.tolist()} to deterministic eval")

    eval_cfg = replace(
        TASK_CFG,
        robot_base_offset_z=robot_base_offset_z,
        nominal_tool_roll_deg=float(eval_tool_roll_deg),
        nominal_tool_pitch_deg=float(eval_tool_pitch_deg),
        initial_tool_tilt_deg=0.0,
    )
    print(
        f"robot_base_z={eval_cfg.robot_base_z + eval_cfg.robot_base_offset_z:.3f} "
        f"(offset {eval_cfg.robot_base_offset_z:+.3f})"
    )
    print(
        f"eval_tool_tilt roll={float(eval_tool_roll_deg):+.2f}deg "
        f"pitch={float(eval_tool_pitch_deg):+.2f}deg"
    )
    print("mode=zero-audio deterministic MuJoCo rollout; this checks release behavior, not ReCAudio audio success")

    returns = []
    release_rates = []
    release_steps = []
    terminal_gates = []
    gate_levels = []
    drop_heights = []
    paper_gentle = []
    paper_stable = []
    paper_overall = []
    for idx in range(episodes):
        video_path = None
        if record:
            Path(eval_cfg.video_dir).mkdir(parents=True, exist_ok=True)
            suffix = f"_basez{robot_base_offset_z:+.3f}".replace("+", "p").replace("-", "m")
            if abs(float(eval_tool_roll_deg)) > 1e-6 or abs(float(eval_tool_pitch_deg)) > 1e-6:
                roll_tag = f"_roll{float(eval_tool_roll_deg):+.1f}".replace("+", "p").replace("-", "m").replace(".", "p")
                pitch_tag = f"_pitch{float(eval_tool_pitch_deg):+.1f}".replace("+", "p").replace("-", "m").replace(".", "p")
                suffix += roll_tag + pitch_tag
            cam_tag = f"_{camera}" if camera != "agentview" else ""
            video_path = str(Path(eval_cfg.video_dir) / f"eval_ckpt{ep}_run{idx + 1}{suffix}{cam_tag}.mp4")
        env = AdaptivePlaceEnv(
            eval_cfg,
            record_video=record,
            video_path=video_path,
            video_camera=camera,
            record_full_episode=record,
            seed=idx,
        )
        traj, ret, info = run_episode(env, agent, warmup=False, deterministic=True, cem_residual=cem_residual)
        env.close()
        metrics = info.get("placement_metrics", {})
        returns.append(ret)
        released = bool(metrics.get("released", False))
        release_rates.append(float(released))
        gate_level = int(metrics.get("gate_level", info.get("gate_level", 1 if released else 0)) or 0)
        gate_levels.append(gate_level)
        release_steps.append(float(info.get("step_count", eval_cfg.max_episode_steps)))
        terminal_gate = float(traj[-1]["action"][-1]) if traj else 0.0
        terminal_gates.append(terminal_gate)
        audio_collision = info.get("audio_collision", {})
        drop_height = float(audio_collision.get("drop_height_mm", 0.0) or 0.0)
        drop_heights.append(drop_height)
        paper_gentle.append(float(bool(metrics.get("paper_physics_gentle", False))))
        paper_stable.append(float(bool(metrics.get("paper_physics_stable", False))))
        paper_overall.append(float(bool(metrics.get("paper_physics_success", False))))
        release_tilt = metrics.get("release_tilt_deg")
        final_tilt = metrics.get("final_tilt_deg")
        reset_info = info.get("reset_info", {})
        print(
            f"[eval {idx + 1:02d}] return={ret:.2f} "
            f"released={released} step={info.get('step_count', 0)} "
            f"drop={drop_height:.1f}mm "
            f"start_tilt={float(reset_info.get('start_object_tilt_deg', 0.0) or 0.0):.2f}deg "
            f"release_tilt={float(release_tilt or 0.0):.2f}deg "
            f"final_tilt={float(final_tilt or 0.0):.2f}deg "
            f"paper(g/s/o)={int(paper_gentle[-1])}/{int(paper_stable[-1])}/{int(paper_overall[-1])} "
            f"terminal_gate={terminal_gate:.3f} proc_gate={gate_level} "
            f"timeout={metrics.get('timeout', False)}"
        )
        if video_path:
            print(f"  video -> {video_path}")

    print(
        f"\nsummary: return={np.mean(returns):.2f} "
        f"release_rate={np.mean(release_rates):.3f} "
        f"mean_release_step={np.mean(release_steps):.1f} "
        f"mean_drop_height={np.mean(drop_heights):.1f}mm "
        f"mean_terminal_gate={np.mean(terminal_gates):.3f} "
        f"mean_proc_gate={np.mean(gate_levels):.2f} "
        f"paper_gentle/stable/overall="
        f"{np.mean(paper_gentle):.3f}/{np.mean(paper_stable):.3f}/{np.mean(paper_overall):.3f}"
    )
    if gate_levels:
        hist = {level: gate_levels.count(level) for level in range(6)}
        print(f"process gate histogram: {hist}")
    else:
        hist = {}

    if summary_path:
        summary = {
            "checkpoint": str(ckpt),
            "checkpoint_ep": int(ep),
            "episodes": int(episodes),
            "input_modality": clean_modality,
            "return_mean": float(np.mean(returns)) if returns else float("nan"),
            "release_rate": float(np.mean(release_rates)) if release_rates else float("nan"),
            "mean_release_step": float(np.mean(release_steps)) if release_steps else float("nan"),
            "mean_drop_height_mm": float(np.mean(drop_heights)) if drop_heights else float("nan"),
            "mean_terminal_gate": float(np.mean(terminal_gates)) if terminal_gates else float("nan"),
            "mean_proc_gate": float(np.mean(gate_levels)) if gate_levels else float("nan"),
            "process_gate_histogram": hist,
            "paper_physics_gentle_rate": float(np.mean(paper_gentle)) if paper_gentle else float("nan"),
            "paper_physics_stable_rate": float(np.mean(paper_stable)) if paper_stable else float("nan"),
            "paper_physics_overall_rate": float(np.mean(paper_overall)) if paper_overall else float("nan"),
        }
        out_path = Path(summary_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"summary json -> {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to SAC checkpoint (e.g., checkpoints/sac_best.pt)")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--record", action="store_true", help="Record an mp4 for each eval episode")
    parser.add_argument("--camera", type=str, default="third_person", help="Camera name for video")
    parser.add_argument("--robot-base-offset-z", type=float, default=0.0)
    parser.add_argument("--no-cem", action="store_true", help="Disable applying flat CEM best residual during deterministic eval")
    parser.add_argument("--eval-tool-roll-deg", type=float, default=TASK_CFG.nominal_tool_roll_deg)
    parser.add_argument("--eval-tool-pitch-deg", type=float, default=TASK_CFG.nominal_tool_pitch_deg)
    parser.add_argument(
        "--input-modality",
        choices=("vision_audio", "vision_only", "audio_only"),
        default=getattr(SAC_CFG, "input_modality", "vision_audio"),
        help="Apply the same SAC input mask used by the trained modality setting.",
    )
    parser.add_argument("--summary-json", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        args.ckpt,
        args.episodes,
        args.record,
        args.robot_base_offset_z,
        args.camera,
        use_cem=not args.no_cem,
        eval_tool_roll_deg=args.eval_tool_roll_deg,
        eval_tool_pitch_deg=args.eval_tool_pitch_deg,
        input_modality=args.input_modality,
        summary_path=args.summary_json or None,
    )
