"""Keep the verified direct-hover planner loaded for a sequence of trials."""

import json
import math
import os
import signal
import sys

from run_jetson import JsonProcess


PROTOCOL = "direct_session_planner_v1"


class SessionPlanner:
    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.process = None
        self.metadata = None

    def start(self, timeout=60.):
        _check_timeout(timeout)
        if self.process is not None:
            self.check()
            return self.metadata.copy()
        self.process = JsonProcess(self.interpreter, "session_planner.py")
        try:
            reply = self.process.receive(timeout)
            if (reply.get("event") != "ready" or reply.get("protocol") != PROTOCOL
                    or reply.get("pid") != self.process.proc.pid):
                raise RuntimeError("Invalid session planner readiness reply")
            self.metadata = reply
            self.check()
        except BaseException:
            self.close()
            raise
        return self.metadata.copy()

    def check(self):
        if self.process is None or self.metadata is None:
            raise RuntimeError("Session planner has not started")
        if self.process.proc.poll() is not None:
            raise RuntimeError("Session planner exited")

    def plan(self, trial_id, request, timeout):
        self.check()
        _check_timeout(timeout)
        payload = _payload(trial_id, request)
        try:
            reply = self.process.request(payload, timeout)
            if reply.get("trial_id") != trial_id:
                raise RuntimeError("Session planner replied for a different trial")
            event = reply.get("event")
            if event == "rejected" and isinstance(reply.get("reason"), str):
                rejection = reply["reason"]
            elif event == "planned" and isinstance(reply.get("plan"), dict):
                self.check()
                return reply["plan"]
            else:
                raise RuntimeError("Invalid session planner response")
            self.check()
        except BaseException:
            # One request can be in flight. A late response after an interrupted
            # request has no place in another trial, so retire that process.
            self.close()
            raise
        raise ValueError(rejection)

    def geometry(self, trial_id, goal, measured, timeout=2.):
        self.check()
        _check_timeout(timeout)
        try:
            reply = self.process.request(dict(operation="fix7_geometry", trial_id=trial_id,
                                              goal=goal, measured=measured), timeout)
            if reply.get("event") != "geometry" or reply.get("trial_id") != trial_id:
                raise RuntimeError("Invalid fix7 geometry response")
            return reply["points"]
        except BaseException:
            self.close()
            raise

    def close(self):
        process, self.process = self.process, None
        self.metadata = None
        if process is not None:
            process.close()


def _check_timeout(timeout):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0.:
        raise ValueError("Session planner timeout must be finite and positive")


def _payload(trial_id, request):
    if not isinstance(trial_id, str) or not trial_id:
        raise ValueError("Session planner trial ID must be a nonempty string")
    if not isinstance(request, dict):
        raise ValueError("Session planner request must be an object")
    return {
        "trial_id": trial_id,
        "start_rad": request["start_rad"],
        "pose": request["pose"],
        "elbow_correction": request.get("elbow_correction", False),
        **({"fix6": request["fix6"]} if "fix6" in request else {}),
    }


def _serve(runner, planner, emit, requests):
    for line in requests:
        request = json.loads(line)
        trial_id = request["trial_id"]
        if request.get("operation") == "fix7_geometry":
            from fix7_geometry import landmarks
            points = {key: landmarks(runner.env, request[key]) for key in ("goal", "measured")}
            emit(dict(event="geometry", trial_id=trial_id, points=points))
            continue
        request = _payload(trial_id, request)
        runner.observation.fill(0.)
        runner.initial_pose = runner.previous = runner.elapsed_s = None
        runner.actor.last_context = None
        runner.actor.last_segment = None
        # direct_plan resets MuJoCo using this request's measured start and
        # pose. Its first policy tick resets the actor's IK at elapsed zero.
        try:
            result = planner(request, runner)
        except ValueError as exc:
            emit(dict(event="rejected", trial_id=trial_id, reason=str(exc)))
        else:
            emit(dict(event="planned", trial_id=trial_id, plan=result))


def main():
    os.environ["MUJOCO_GL"] = "disable"
    from direct_plan import APP, plan
    from policy_runner import POLICY_SHA256, PolicyRunner, emit

    runner = PolicyRunner(APP / "motion_001")
    try:
        emit(dict(event="ready", protocol=PROTOCOL, pid=os.getpid(),
                  release="motion_001", policy_sha256=POLICY_SHA256,
                  control_period_s=runner.env.control_dt))
        _serve(runner, plan, emit, sys.stdin)
    finally:
        runner.env.close()
    return 0


if __name__ == "__main__":
    def _interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _interrupt)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
