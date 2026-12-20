"""Run the frozen policy exactly once per requested seed and record evidence."""

import argparse
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .release import enter_release, sha256, verify, write_json


OFFICIAL_SEEDS = tuple(range(10))


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


class Episode:
    """One deterministic reset and rollout shared by evaluation and Viewer."""

    def __init__(self, env, policy, seed):
        self.env, self.policy, self.seed = env, policy, seed
        self.obs, self.info = env.reset(seed=seed)
        self.initial_pose = list(self.info["initial_cube_pose"])
        self.initial_joints = self.joints()
        self.done = False
        self.steps = 0
        self.total_reward = 0.0
        self.last_drop = None
        self.cube = env.model.geom("object_cube_geom").id

    @property
    def time(self):
        return float(self.info.get("sim_time", self.env.data.time))

    def joints(self):
        return self.env.joint_positions.tolist()

    def state(self):
        data = self.env.data
        sample = self.env.last_sample or {}
        physical_keys = (
            "cube_pos", "cube_rot", "hand_pos", "bilateral_contact", "opposed_contact",
            "between_jaws", "floor_contact", "robot_cube_contact", "gripper_open", "released",
        )
        judge_keys = (
            "grasp_valid", "lift_valid", "transport_valid", "release_valid", "stable_on_surface",
            "footprint_inside", "event_times", "failure_stage",
        )
        return {
            "sim_time": self.time, "command": self.env.control_targets.tolist(),
            "joints_rad": self.joints(),
            "cube_xyz_m": data.geom_xpos[self.cube].tolist(),
            "cube_rotation": data.geom_xmat[self.cube].tolist(),
            "phase": self.info.get("phase"), "hold_seconds": self.info.get("hold_time", 0),
            "events": self.info.get("events", []), "reason": self.info.get("reason"),
            "physics_sample_base_frame": plain({key: sample[key] for key in physical_keys if key in sample}),
            "judgment": plain({key: self.info[key] for key in judge_keys if key in self.info}),
        }

    def step(self):
        observation = plain(self.obs)
        previous_phase = self.info.get("phase", "")
        previous_time = self.time
        action = self.policy.predict(self.obs)
        policy_control = getattr(self.policy, "last_control_info", {})
        if self.env.servo_mode == "policy":
            tick = self.env.step(action, servo_fraction=policy_control["policy_servo_fraction"])
        else:
            tick = self.env.step(action)
        self.obs, reward, terminated, truncated, self.info = tick
        if "drop" in self.info.get("events", ()):
            self.last_drop = {
                "phase_before_tick": previous_phase,
                "control_interval_seconds": [previous_time, self.time],
            }
        self.done = bool(terminated or truncated)
        self.steps += 1
        self.total_reward += float(reward)
        return {
            **self.state(), "policy_input": observation, "policy_output": plain(action),
            "normalized_actuator_action": plain(action),
            "actor_task_space": plain(policy_control),
            "last_drop": self.last_drop,
            "reward": float(reward), "terminated": bool(terminated), "truncated": bool(truncated),
            "control": plain({key: value for key, value in self.info.items()
                              if "ik_" in key or key.startswith("gripper")
                              or key == "servo_fraction"}),
        }

    def outcome(self):
        x, y, yaw = self.initial_pose
        success = bool(self.info["success"])
        tracker_phase = self.info.get("failure_stage", "") or ""
        failure_stage = tracker_phase
        failure_stage_basis = "terminal_tracker_phase" if tracker_phase else ""
        if not success and tracker_phase == "approach" and self.last_drop:
            phase = self.last_drop["phase_before_tick"]
            if phase and phase != "approach":
                failure_stage = phase
                failure_stage_basis = "phase_at_start_of_last_drop_tick"
        return {
            "seed": self.seed, "x_m": x, "y_m": y, "yaw_rad": yaw,
            "initial_joints_rad": json.dumps(self.initial_joints),
            "success": success, "elapsed_seconds": round(self.time, 6),
            "hold_seconds": round(float(self.info.get("hold_time", 0)), 6),
            "reason": self.info["reason"], "failure_stage": failure_stage,
            "failure_stage_basis": failure_stage_basis, "tracker_failure_stage": tracker_phase,
            "last_drop": json.dumps(self.last_drop),
            "events_seconds": json.dumps(plain(self.info.get("event_times", {}))),
            "steps": self.steps, "total_reward": self.total_reward,
        }


def report_with_previews(output, summary, rows, previews):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 480, 252
    sheet = Image.new("RGB", (2 * width, ((len(rows) + 1) // 2) * height), "#101a25")
    draw = ImageDraw.Draw(sheet)
    for i, (row, preview) in enumerate(zip(rows, previews)):
        x, y = i % 2 * width, i // 2 * height
        sheet.paste(preview.resize((width, 224), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 12, y + 229), f"Seed {row['seed']:02d} | {row['reason']} | "
                  f"{row['elapsed_seconds']:.3f} s", fill="#e6f4fc", font=ImageFont.load_default(15))
    sheet.save(output / "preview.jpg", quality=91)
    links = [
        "| Seed | Start X, Y (m) | Yaw (rad) | Result | Time (s) | End | Failure stage | Video |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        result = "PASS" if row["success"] else "FAIL"
        links.append(
            f"| {row['seed']} | {row['x_m']:.5f}, {row['y_m']:.5f} | {row['yaw_rad']:.4f} | "
            f"{result} | {row['elapsed_seconds']:.3f} | {row['reason']} | "
            f"{row['failure_stage'] or '—'} | [MP4]({row['video']}) |"
        )
    (output / "REPORT.md").write_text(
        f"# {summary['result_label']}\n\n{summary['successes']}/{summary['episodes']} complete successes.\n\n"
        f"[Combined video](all_trials.mp4) · [CSV](episodes.csv) · [Summary](summary.json)\n\n"
        + "\n".join(links) + "\n\n![Actual rollout frames](preview.jpg)\n", encoding="utf-8",
    )


def evaluate(policy_path, manifest, output, seeds, recording, official, *, replay=False):
    from .env import AdvancedEnv
    from .policy import load_actor

    env = AdvancedEnv()
    policy = load_actor(policy_path, env)
    output.mkdir(parents=True, exist_ok=False)
    rows, previews, timeline = [], [], []
    label = "OFFICIAL EVALUATION" if official else "VIEWER REPLAY" if replay else "DEVELOPMENT EVALUATION"
    fps = round(1 / env.control_dt)
    if recording and abs(fps * env.control_dt - 1.0) > 1e-9:
        raise ValueError("Renderer requires an integral control frame rate")
    with ExitStack() as stack:
        stack.callback(env.close)
        if recording:
            from .record import Video
            from .rendering import Scene, result_card

            scene = Scene(env)
            stack.callback(scene.close)
            combined = stack.enter_context(Video(output / "all_trials.mp4", fps))
            (output / "videos").mkdir()
            (output / "previews").mkdir()
        (output / "traces").mkdir()
        for index, seed in enumerate(seeds, 1):
            episode = Episode(env, policy, seed)
            stem = f"seed_{seed:02d}"
            trace_path = output / "traces" / f"{stem}.jsonl.gz"
            start_frame = combined.frames if recording else 0
            preview_frame = 0
            best_height = float("-inf")
            with ExitStack() as trial, gzip.open(trace_path, "wt", encoding="utf-8") as trace:
                trace.write(json.dumps(plain(episode.state())) + "\n")
                if recording:
                    video = trial.enter_context(Video(output / "videos" / f"{stem}.mp4", fps))
                while True:
                    if recording:
                        height = float(env.data.geom_xpos[episode.cube][2])
                        if height > best_height:
                            best_height, preview_frame = height, video.frames
                        frame = scene.frame(manifest, index, seed, episode.initial_pose, episode.info, label)
                        video.append(frame)
                        combined.append(frame)
                    if episode.done:
                        break
                    trace.write(json.dumps(plain(episode.step())) + "\n")
            row = {
                "trial": index, **episode.outcome(), "policy_sha256": manifest["policy_sha256"],
                "trace": trace_path.relative_to(output).as_posix(),
                "video": f"videos/{stem}.mp4" if recording else "",
            }
            if recording:
                preview = video.verify(preview_frame)
                preview.save(output / "previews" / f"{stem}.jpg", quality=91)
                previews.append(preview)
                timeline.append({
                    "seed": seed, "video": row["video"], "start_frame": start_frame,
                    "end_frame_exclusive": combined.frames, "frames": video.frames,
                    "start_seconds": start_frame / fps, "end_seconds": combined.frames / fps,
                    "physical_seconds": row["elapsed_seconds"],
                })
            rows.append(row)
            print(f"seed {seed}: {row['reason']} at {row['elapsed_seconds']:.3f}s", flush=True)
        times = [row["elapsed_seconds"] for row in rows if row["success"]]
        result_label = "VIEWER REPLAY" if replay else "DEVELOPMENT"
        if official:
            result_label = "PERFORMANCE GATE PASSED" if len(times) >= 8 else "PERFORMANCE BELOW TARGET"
        summary = {
            "release_id": manifest["release_id"], "policy_sha256": manifest["policy_sha256"],
            "action": manifest["action"], "observation": manifest["observation"],
            "official": official, "replay": replay, "seeds": list(seeds), "episodes": len(rows),
            "successes": len(times), "success_rate": len(times) / len(rows),
            "success_mean_seconds": mean(times) if times else None, "result_label": result_label,
            "video_fps": fps if recording else None, "runtime": manifest.get("runtime"),
        }
        if recording:
            card = result_card(summary, rows)
            for _ in range(fps * 3):
                combined.append(card)
    if recording:
        combined.verify()
        write_json(output / "video_index.json", {"fps": fps, "timeline": timeline})
        report_with_previews(output, summary, rows, previews)
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "summary.json", summary)
    if official:
        verify(policy_path.parent)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--release", type=Path)
    policy.add_argument("--policy", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    official = seeds == OFFICIAL_SEEDS
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("Seeds must be distinct nonnegative integers")
    if set(seeds) & set(OFFICIAL_SEEDS) and not (official and args.release and args.record_video):
        parser.error("Official evaluation requires a frozen release, videos and Seeds 0–9 in order")
    if args.release:
        manifest = enter_release(args.release, "evaluate")
        policy_path = args.release / manifest["policy_file"]
    else:
        policy_path = args.policy
        manifest = {
            "release_id": policy_path.parent.name, "policy_sha256": sha256(policy_path),
            "action": "Learned arm + gripper", "observation": "Exact simulator state",
        }
    evaluate(policy_path, manifest, args.output, seeds, args.record_video, official)


if __name__ == "__main__":
    main()
