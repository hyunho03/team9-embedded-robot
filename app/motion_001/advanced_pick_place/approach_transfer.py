"""Revalidate the learned approach clearance against the refined landing actor."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np
from . import conservative_train as base
from .ee_policy import load_ee_policy
from .motion_metrics import DEVELOPMENT_SEEDS


def main():
    out = Path('runs/approach_transfer_001')
    out.mkdir(exist_ok=False)
    src = out / 'source'
    src.mkdir()
    for script in Path(__file__).parent.glob('*.py'):
        shutil.copy2(script, src / script.name)
    inputs = [Path('runs/stage1_001/policy.npz'), Path('runs/stage1_001/screen_best.npz'),
              Path('runs/deposition_002/refinement_01.npz')]
    for name, path in zip(('approach', 'clearance', 'placement'), inputs):
        shutil.copy2(path, out / (name + '.npz'))
    standard, cleared, landing = map(load_ee_policy, inputs)
    change = cleared.trajectories[:, :3] - standard.trajectories[:, :3]
    assert np.array_equal(landing.contexts, standard.contexts)
    seeds = tuple(range(55500, 55514))
    proposals = [(0., 0.), (.4, 0.), (.75, 0.), (1., 0.), (.65, .65), (1., 1.), (.4, 1.)]
    base.dump(out / 'configuration.json', dict(training_seeds=seeds, development_seeds=DEVELOPMENT_SEEDS,
        parameters=['learned approach difference fraction', 'learned closing difference fraction'],
        proposals=proposals, input_sha256=[base.digest(path) for path in inputs]))
    records = []
    with ProcessPoolExecutor(2, initializer=base.setup, initargs=(inputs[-1],)) as pool:
        with (out / 'optimization.jsonl').open('x') as log:
            for i, (approach, closure) in enumerate(proposals):
                policy = load_ee_policy(inputs[-1])
                policy.trajectories[:, 1] += approach * change[:, 1]
                policy.trajectories[:, 2] += closure * change[:, 2]
                path = out / f'proposal_{i:02}.npz'
                policy.save(path)
                rows = list(pool.map(base.reloaded, [(path, seed) for seed in seeds]))
                record = dict(index=i, policy=path.name, **base.stats(rows), rows=rows)
                record['quality'] = record['score'] - 1.5 * np.mean([r['preclose_xy_max_mm'] for r in rows])
                records.append(record)
                print(json.dumps(record), file=log, flush=True)
        for record in sorted(records[1:], key=lambda a:(a['completed'],a['quality']), reverse=True)[:2]:
            path = out / record['policy']
            rows = list(pool.map(base.reloaded, [(path, seed) for seed in DEVELOPMENT_SEEDS]))
            base.dump(path.with_suffix('.json'), dict(policy_sha256=base.digest(path),
                      parent_sha256=base.digest(inputs[-1]), parameters=proposals[record['index']],
                      **base.stats(rows), rows=rows))


if __name__ == '__main__':
    main()
