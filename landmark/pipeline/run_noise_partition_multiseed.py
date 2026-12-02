#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.jobs import run_jobs

METHODS = ('flow', 'imle', 'drift', 'mosdot')


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--artifact-root', default='outputs/artifacts')
    p.add_argument('--gpus', default='0', help='comma-separated GPU ids')
    p.add_argument('--num-noise', type=int, default=8192)
    p.add_argument('--noise-seed', type=int, default=20260419)
    p.add_argument('--smoke-steps', type=int, default=0)
    args = p.parse_args(argv)

    root = Path(args.artifact_root)
    jobs = []
    for method in args.methods:
        for seed in args.seeds:
            cmd = [sys.executable, str(ROOT / 'pipeline' / 'analyze_landmark_noise_partition.py'),
                   '--method', method, '--seed', str(seed), '--artifact-root', str(root / f'seed_{seed:03d}'),
                   '--num-noise', str(args.num_noise), '--noise-seed', str(args.noise_seed),
                   '--smoke-steps', str(args.smoke_steps)]
            jobs.append((f'{method} seed {seed}', cmd, root / 'logs' / f'{method}_seed{seed:03d}.log'))
    run_jobs(jobs, args.gpus)

    rows = []
    for method in args.methods:
        cells = []
        for seed in args.seeds:
            summary = json.loads((root / f'seed_{seed:03d}' / method / f'noise_partition_summary_{method}.json').read_text())
            cells += [(a['valid_fraction'], a['balance']) for a in summary['per_agent']]
        fan_free, balance = np.array(cells).T
        rows.append({'method': method, 'n_seed_agent': len(cells),
                     'valid_fraction_mean': fan_free.mean(), 'valid_fraction_std': fan_free.std(ddof=1) if len(cells) > 1 else 0.0,
                     'balance_mean': balance.mean(), 'balance_std': balance.std(ddof=1) if len(cells) > 1 else 0.0})
    with (root / 'noise_partition_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {root}')


if __name__ == '__main__':
    main()
