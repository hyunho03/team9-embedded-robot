"""Offline alignment and locally linear imitation of direct-joint demonstrations."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def examples():
    rows = []
    for path in sorted((ROOT.parent / "term_project/outputs/direct_demonstrations").glob("direct_demo_*.npz")):
        with np.load(path) as archive:
            metadata = json.loads(archive["provenance"].item())
            actions, seeds = archive["actions"], archive["episode_seeds"]
            for record in metadata["attempts"]:
                if not record["success"]:
                    continue
                a = actions[seeds == record["seed"]]
                if not len(a):
                    continue
                changes = np.r_[0, np.where(abs(np.diff(a[:,6])) > .04)[0] + 1]
                moves = changes[a[changes,6] > -.97]
                first_open = np.flatnonzero((a[moves,5] > -.5) & (np.arange(len(moves)) > 4))
                if len(first_open) == 0:
                    continue
                k = first_open[0]
                if k < 7 or np.min(a[moves[k:],5]) < -.57 or k > 18:
                    continue
                # Direct targets at approach, descent, preload, lift, carry,
                # last supported touchdown and withdrawal in one physical attempt.
                ids = moves[[0,1,3,4,5,k-1,k]]
                if a[ids[3],5] > -.55 or abs(a[ids[5],0]) > .12:
                    continue
                y = a[ids].copy()
                y[2,6] = a[moves[2],6]  # jaw travels at demonstrated closing speed
                rows.append((record["initial_pose"], y, record["seed"]))
    return tuple(np.asarray(v) for v in zip(*rows))


class AlignedPolicy:
    """Locally weighted polynomial actor with duration-normalized learned targets."""
    def __init__(self, poses, targets, offsets, durations, theta=None):
        self.poses, self.targets = poses, targets
        self.offsets, self.ends = offsets, np.cumsum(durations)
        self.theta = np.zeros(5) if theta is None else theta
        self.key = self.prediction = None

    @classmethod
    def from_file(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: data[k] for k in ("poses", "targets", "offsets", "durations", "theta")})

    def targets_for(self, ob):
        x, y, sn, cs = ob[1:5]
        yaw = np.arctan2(sn, cs) / 4
        dx = (self.poses[:,0] - x) / .03
        dy = (self.poses[:,1] - y) / .06
        dyaw = np.angle(np.exp(4j * (self.poses[:,2] - yaw))) / 2
        d = dx*dx + dy*dy + dyaw*dyaw
        anchor = self.targets[d.argmin()]
        # IK may give several feasible postures at the same xyz. Fit nearby
        # demonstrations from the same posture branch as the nearest example.
        deviation = np.sum(((self.targets[:,0,:5]-anchor[0,:5]) /
                            [.25,.35,.50,.40,.35]) ** 2, axis=1)
        weights = np.exp(-2*d - 1.8*deviation)
        X = np.stack((np.ones_like(dx),dx,dy,dyaw,dx*dx,dx*dy,dx*dyaw,
                      dy*dy,dy*dyaw,dyaw*dyaw), axis=1)
        shape = anchor.shape
        Y = self.targets.reshape(len(weights), -1)
        lhs = X.T @ (weights[:,None]*X) + np.diag([.00001]+[.0001]*3+[.002]*6)
        rhs = X.T @ (weights[:,None]*(Y-anchor.reshape(-1)))
        prediction = np.linalg.solve(lhs,rhs)[0].reshape(shape) + anchor + self.offsets
        # Low-dimensional action basis optimized against complete physical returns.
        descent, withdrawal, closure, release_rate, lowering_rate = self.theta
        prediction[2:6,5] += closure
        prediction[5,:5] += descent * (prediction[5,:5] - prediction[4,:5])
        prediction[6,:5] += withdrawal * (prediction[6,:5] - prediction[5,:5])
        prediction[6,6] += release_rate
        prediction[5,6] += lowering_rate
        return prediction

    def predict(self, ob):
        key = tuple(ob[1:5])
        if key != self.key:
            self.prediction = self.targets_for(ob)
            self.key = key
        index = min(np.searchsorted(self.ends,ob[0]),len(self.ends)-1)
        return np.clip(self.prediction[index],-1,1).astype(np.float32)


def rollout(policy, env, seed):
    ob, info = env.reset(seed=int(seed))
    total = 0.
    while True:
        ob, r, done, trunc, info = env.step(policy.predict(ob))
        total += r
        if done or trunc:
            return dict(seed=int(seed),success=bool(info["success"]),reason=info["reason"],
                        events=info.get("event_times"),return_sum=total,time=env.elapsed,
                        final_cube=env.last_sample["cube_pos"].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--start",type=int,default=44500)
    parser.add_argument("--count",type=int,default=6)
    args = parser.parse_args()
    from .env import AdvancedEnv
    args.output.mkdir(parents=True,exist_ok=False)
    poses,targets,seeds = examples()
    durations=np.array([2.3,1.1,1.8,1.1,3.8,1.6,30.])
    offsets=np.zeros((7,7))
    np.savez(args.output/"actor.npz",poses=poses,targets=targets,seeds=seeds,offsets=offsets,durations=durations)
    print("demonstrations",len(poses),flush=True)
    actor=AlignedPolicy(poses,targets,offsets,durations)
    env=AdvancedEnv()
    with (args.output/"results.jsonl").open("x") as stream:
        for seed in range(args.start,args.start+args.count):
            result=rollout(actor,env,seed)
            print(json.dumps(result),flush=True)
            print(json.dumps(result),file=stream,flush=True)


if __name__=="__main__":
    main()
