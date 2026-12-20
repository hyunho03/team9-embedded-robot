"""Shared, bounded six-axis interpolation for the fix6 hover candidate."""
import math

ELBOW = 2
SLOW_FROM = .064
HOLD_AT = .073
STALL_S = .75
PERIOD = .05


def interpolate(path, index):
    left = min(int(index),len(path)-1)
    if index == left:
        return list(path[left])
    return [a+(index-left)*(b-a) for a,b in zip(path[left],path[left+1], strict=True)]


def transition(start, commands):
    """Keep the lift-off pulse, halve path speed over frames 12..18, then resume."""
    path=[start,*commands]
    out=[]
    for i in range(1,len(path)):
        if 12<i<=18:
            out.append(interpolate(path,i-.5))
        out.append(list(path[i]))
    return out


def advance(path, progress, measured):
    """Use one scalar to preserve the relation among the six axes."""
    ahead=min(len(path)-1,progress+1.)
    gap=abs(interpolate(path,ahead)[ELBOW]-measured[ELBOW])
    if not math.isfinite(gap):
        raise ValueError("Invalid elbow tracking measurement")
    fraction=max(0.,min(1.,(HOLD_AT-gap)/(HOLD_AT-SLOW_FROM)))
    return min(len(path)-1,progress+fraction),fraction
