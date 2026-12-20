"""Summarize completed or interrupted fix6 attempts. Local files only."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
attempts = sorted((root/"logs").glob("fix6_*/trial_*/attempt.json"),key=lambda p:p.stat().st_mtime_ns)
for path in attempts:
    result = json.loads(path.read_bytes())
    if result.get("status") == "unused":
        continue
    print("\n",path.relative_to(root),flush=True)
    print({k:result.get(k) for k in ("mode","stage","status","reason","request_to_plan_s","approval_to_command_s","max_command_interval_s")})
    log = path.parent/"motion/direct.jsonl"
    if not log.is_file():
        print("Missing motion log")
        continue
    events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    plans = [e for e in events if e["event"]=="direct_path_checked"]
    if plans:
        plan = plans[-1]
        print("fix6",plan["summary"].get("fix6"),"pose",plan["pose"],"planned_s",plan["planned_s"])
    pace = [e for e in events if e["event"]=="fix6_pace"]
    sent = [e for e in events if e["event"]=="sent"]
    feedback = [e for e in events if e["event"]=="direct_settle_feedback"]
    print("published",len(sent),"paced_decisions",sum(e["fraction"]<1 for e in pace))
    if sent:
        print("peak_sent_elbow_gap_deg",round(math.degrees(max(abs(e["command_rad"][2]-e["joints_rad"][2]) for e in sent)),3))
    if feedback:
        print("correction_started",feedback[-1]["correction_started"],"last_settle_elbow_error_deg",
              round(math.degrees(feedback[-1]["error_rad"][2]),3))
    for e in events:
        if e["event"] in ("direct_post_hold_status","finished","direct_command_interrupted"):
            print({k:e[k] for k in ("event","status","reason","trial_elapsed_s") if k in e})
