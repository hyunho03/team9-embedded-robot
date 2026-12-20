"""Episodic cross-entropy policy search in the learned direct-action basis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np

from .aligned import AlignedPolicy, ROOT, examples, rollout

ENV = DATA = None


def setup(model):
    global ENV, DATA
    from .env import AdvancedEnv
    ENV = AdvancedEnv()
    with np.load(model) as z:
        DATA = {k:z[k] for k in ("poses","targets","durations","offsets")}


def episode(job):
    theta, seed = job
    actor = AlignedPolicy(**DATA,theta=np.array(theta))
    return rollout(actor, ENV, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--first",type=int,default=45100)
    parser.add_argument("--population",type=int,default=6)
    parser.add_argument("--cases",type=int,default=5)
    parser.add_argument("--rounds",type=int,default=2)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    src=out/"source"
    src.mkdir()
    for p in ROOT.glob("*.py"):
        shutil.copy2(p,src/p.name)
    poses,targets,seeds=examples()
    shared=dict(format="aligned_abs_joints_v1",poses=poses,targets=targets,seeds=seeds,
                durations=np.array([2.3,1.1,1.8,1.1,3.8,1.6,30.]),offsets=np.zeros((7,7)))
    best=np.zeros(5)
    if args.parent:
        with np.load(args.parent) as p:
            best=p["theta"].copy()
    np.savez_compressed(out/"initial.npz",**shared,theta=best)
    dev=list(range(41000,41020))
    scales=np.array([.23,.50,.004,.10,.08])
    rng=np.random.default_rng(args.first)
    config=dict(method="episodic CEM, undiscounted physical reward; BC aligned initialization",
                train_seeds=[args.first,args.first+args.rounds*args.cases-1],
                development=dev, demonstrations=seeds.tolist(),population=args.population,
                cases=args.cases,rounds=args.rounds,scale=scales.tolist(),parent=str(args.parent))
    (out/"config.json").write_text(json.dumps(config),encoding="utf-8")
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(out/"initial.npz",)) as pool:
        with (out/"search.jsonl").open("x") as log:
            for gen in range(args.rounds):
                batch=range(args.first+gen*args.cases,args.first+(gen+1)*args.cases)
                options=[best,*list(best+rng.normal(size=(args.population-1,5))*scales)]
                jobs=[(theta.tolist(),seed) for theta in options for seed in batch]
                all_rows=list(pool.map(episode,jobs))
                scores=[]
                for idx,theta in enumerate(options):
                    rows=all_rows[idx*args.cases:(idx+1)*args.cases]
                    ret=float(np.mean([r["return_sum"] for r in rows]))
                    scores.append(ret)
                    print(json.dumps(dict(generation=gen,theta=theta.tolist(),episodes=rows,score=ret)),file=log,flush=True)
                rank=np.argsort(scores)[::-1]
                best=options[rank[0]].copy()
                scales=.7*scales+.3*np.std(np.array(options)[rank[:3]],axis=0)
                np.savez_compressed(out/f"round_{gen}.npz",**shared,theta=best)
                print("CEM",gen,"scores",scores,"selected",int(rank[0]),"wall",time.monotonic()-start,flush=True)
        policy=out/"policy.npz"
        np.savez_compressed(policy,**shared,theta=best)
        dev_rows=list(pool.map(episode,[(best.tolist(),s) for s in dev]))
        result=dict(episodes=dev_rows,successes=sum(r["success"] for r in dev_rows),count=len(dev),
                    theta=best.tolist(),sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                    wall_s=time.monotonic()-start)
        (out/"development.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("development",result["successes"],len(dev),flush=True)


if __name__=="__main__":
    main()
