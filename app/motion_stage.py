"""Commanded phase boundaries for the frozen motion_001 policy."""

# The ordered targets in advanced_pick_place/train.py are approach, descend,
# close, lift, carry. The frozen release preserves those five prefix targets.
STOP_REASONS = {2: "before_closing", 4: "before_carry"}
STOP_SEGMENTS = {"approach": 2, "lift": 4}
STAGES = (*STOP_SEGMENTS, "full")
MAX_DIAGNOSTIC_POLICY_S = 60.0


def stage_stop_reason(until, segment):
    boundary = STOP_SEGMENTS.get(until)
    if boundary is not None and segment >= boundary:
        return STOP_REASONS[boundary]
    return None
