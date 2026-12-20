"""Fit transport speed, travel time and a seated dwell using episode returns."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

from . import conservative_train as base
from .ee_policy import DURATION, RATE, load_ee_policy
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode


# Fraction of original carry rate, substep blend, seating depth (mm),
# additional controlled seating time (s) and X correction (mm).
CHOICES = ((1., 0., 0., 0., 0.), (.8, .15, -.4, .45, .6),
           (.65, .25, -.65, .65, .6), (.72, .40, -.45, .75, .8),
           (.85, .50, -.25, .9, 1.), (.68, .20, -.9, 1.15, .5),
           (.82, .20, .0, .75, .4), (.7, .33, -.55, 1.2, 1.))
TRAIN = tuple(range(55100, 55112))


def transfer(parent, params, env=None):
    speed, blend, depth, dwell, center = params
    actor = base.actor_from_gains(parent, (blend, 0., depth, 0., 0., dwell, 0., center), env)
    # Keep nominal travel distance available while allowing time for the
    # slower motion. Only the actor's stored direct outputs are changed.
    actor.trajectories[:, 4, RATE] *= speed
    actor.offsets[4, RATE] *= speed
    actor.trajectories[:, 4, DURATION] /= speed
    actor.offsets[4, DURATION] /= speed
    return actor


def rollout(job):
    params, seed = job
    return run_episode(base.ENV, transfer(base.PARENT, params, base.ENV), seed)


def main():
    out = Path('runs/transfer_rate_001')
    out.mkdir(exist_ok=False)
    source = out / 'source'
    source.mkdir()
    for script in Path(__file__).parent.glob('*.py'):
        shutil.copy2(script, source / script.name)
    parent = out / 'stage1_input.npz'
    shutil.copy2('runs/stage1_001/policy.npz', parent)
    base.dump(out / 'config.json', dict(choices=CHOICES, training=TRAIN,
              development=DEVELOPMENT_SEEDS, parent_sha256=base.digest(parent),
              selection='maximize successful trials first, followed by physical return and motion quality'))
    records = []
    with ProcessPoolExecutor(2, initializer=base.setup, initargs=(parent,)) as pool:
        with (out / 'training.jsonl').open('x') as log:
            for i, params in enumerate(CHOICES):
                rows = list(pool.map(rollout, [(params, seed) for seed in TRAIN]))
                rec = dict(index=i, parameters=params, **base.stats(rows), rows=rows)
                print(json.dumps(rec), file=log, flush=True)
                records.append(rec)
        for rank, rec in enumerate(sorted(records[1:], key=base.ranking, reverse=True)[:2], 1):
            model = out / f'rate_{rank:02}.npz'
            transfer(load_ee_policy(parent), rec['parameters']).save(model)
            rows = list(pool.map(base.reloaded, [(model, seed) for seed in DEVELOPMENT_SEEDS]))
            base.dump(model.with_suffix('.json'), dict(parameters=rec['parameters'],
                      **base.stats(rows), policy_sha256=base.digest(model), rows=rows))


if __name__ == '__main__':
    main()
