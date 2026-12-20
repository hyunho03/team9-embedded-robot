"""Re-run a saved policy and inspect both MuJoCo views."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

from .evaluate import Episode, evaluate, plain
from .release import enter_release, write_json


def show(policy_path, manifest, seed, trace_path, smoke_path):
    import tkinter as tk
    from PIL import ImageTk

    from .env import AdvancedEnv
    from .policy import load_actor
    from .rendering import Scene

    env = AdvancedEnv()
    policy = load_actor(policy_path, env)
    root = tk.Tk()
    root.title("Advanced pick and place · Saved policy Viewer")
    scene = Scene(env)
    episode = None
    after = None
    trace = None
    paused = False
    deadline = 0.0
    replay_count = 0
    seed_value = tk.StringVar(value=str(seed))
    toolbar = tk.Frame(root)
    toolbar.pack(fill="x", padx=10, pady=6)
    tk.Label(toolbar, text="Seed").pack(side="left")
    tk.Entry(toolbar, textvariable=seed_value, width=8).pack(side="left", padx=5)
    status = tk.StringVar()
    canvas = tk.Label(root)
    canvas.pack()
    tk.Label(root, textvariable=status).pack(pady=4)

    def draw():
        frame = scene.frame(manifest, 1, episode.seed, episode.initial_pose, episode.info, "VIEWER REPLAY")
        canvas.image = ImageTk.PhotoImage(frame)
        canvas.configure(image=canvas.image)

    def log(value):
        if trace:
            trace.write(json.dumps(plain(value)) + "\n")
            trace.flush()

    def tick():
        nonlocal after, deadline
        after = None
        if paused or episode.done:
            return
        log(episode.step())
        draw()
        if episode.done:
            status.set(f"Finished: {episode.info['reason']} at {episode.time:.3f} s")
            return
        deadline += env.control_dt
        after = root.after(max(0, round(1000 * (deadline - perf_counter()))), tick)

    def restart():
        nonlocal episode, after, paused, deadline, replay_count
        try:
            selected = int(seed_value.get())
            if selected < 0:
                raise ValueError
        except ValueError:
            status.set("Enter a nonnegative integer seed.")
            return
        if after is not None:
            root.after_cancel(after)
        episode = Episode(env, policy, selected)
        replay_count += 1
        log({"seed": selected, "replay": replay_count, "initial_pose": episode.initial_pose, **episode.state()})
        paused = False
        status.set("Running")
        pause_button.configure(text="Pause")
        draw()
        deadline = perf_counter() + env.control_dt
        after = root.after(round(1000 * env.control_dt), tick)

    def pause():
        nonlocal paused, after, deadline
        if episode.done:
            return
        paused = not paused
        if paused and after is not None:
            root.after_cancel(after)
            after = None
        if not paused:
            deadline = perf_counter() + env.control_dt
            after = root.after(round(1000 * env.control_dt), tick)
        pause_button.configure(text="Continue" if paused else "Pause")
        status.set("Paused" if paused else "Running")

    def smoke():
        first_state = episode.state()
        first_pose = episode.initial_pose
        pause()
        root.after(2 * round(1000 * env.control_dt), lambda: check_and_restart(first_state, first_pose))

    def check_and_restart(first_state, first_pose):
        pause_ok = episode.state() == first_state
        restart()
        restart_ok = episode.time == 0 and episode.initial_pose == first_pose
        write_json(smoke_path, {"pause_preserved_state": pause_ok, "same_seed_restarted": restart_ok,
                                "initial_pose": first_pose, "seed": episode.seed})
        root.quit()

    tk.Button(toolbar, text="Run / restart", command=restart).pack(side="left", padx=5)
    pause_button = tk.Button(toolbar, text="Pause", command=pause)
    pause_button.pack(side="left", padx=5)
    tk.Button(toolbar, text="Close", command=root.quit).pack(side="right")
    root.bind("<space>", lambda _: pause())
    root.bind("<Escape>", lambda _: root.quit())
    root.protocol("WM_DELETE_WINDOW", root.quit)
    try:
        if trace_path:
            trace = gzip.open(trace_path, "xt", encoding="utf-8")
        restart()
        if smoke_path:
            root.after(3 * round(1000 * env.control_dt), smoke)
        root.mainloop()
        if smoke_path:
            result = json.loads(smoke_path.read_text(encoding="utf-8"))
            if not result["pause_preserved_state"] or not result["same_seed_restarted"]:
                raise RuntimeError("Viewer pause/restart smoke check failed")
    finally:
        if trace:
            trace.close()
        scene.close()
        env.close()
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="Render a labeled replay to a new directory")
    parser.add_argument("--smoke-output", type=Path, help="Verify the live window's pause and restart")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    manifest = enter_release(args.release, "view")
    policy_path = args.release / manifest["policy_file"]
    if args.export:
        evaluate(policy_path, manifest, args.export, (args.seed,), True, False, replay=True)
    else:
        show(policy_path, manifest, args.seed, args.trace, args.smoke_output)


if __name__ == "__main__":
    main()
