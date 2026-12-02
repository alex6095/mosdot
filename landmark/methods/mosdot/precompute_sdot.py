#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import jax
import jax.numpy as jnp

from methods.common.data import dataset_from_config
from methods.common.train import REPO_ROOT, load_config
from methods.mosdot.sdot import nearest_mode, rebalance, solve_dual


def mode_support(actions: np.ndarray, decimals: int = 6):
    rounded = np.round(actions.astype(np.float64), decimals=decimals)
    _, rep, inverse, counts = np.unique(rounded, axis=0, return_index=True, return_inverse=True, return_counts=True)
    return actions[rep], rep.astype(np.int32), inverse.reshape(-1).astype(np.int32), counts.astype(np.int64)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', default='', help='default: the path named in methods/mosdot/config.json')
    p.add_argument('--num-pairs', type=int, default=65536)
    p.add_argument('--num-steps', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=10.0)
    p.add_argument('--eps-entropic', type=float, default=0.01)
    p.add_argument('--ema', type=float, default=0.9999)
    args = p.parse_args(argv)

    cfg = load_config('mosdot', args.seed)
    dataset = dataset_from_config(cfg)
    targets = np.asarray(dataset['actions'], dtype=np.float32)[:, 0]
    obs_t0 = np.asarray(dataset['observations'], dtype=np.float32)[:, 0]
    num_agents, action_dim = targets.shape[1:]

    modes, rep, row_to_mode, counts = mode_support(targets.reshape(targets.shape[0], -1))
    dual, mre, l1 = solve_dual(modes, lr=args.lr, steps=args.num_steps, batch_size=args.batch_size,
                               eps=args.eps_entropic, ema=args.ema, seed=args.seed)
    dual = np.asarray(dual, dtype=np.float32)

    key = jax.random.PRNGKey(args.seed + 7919)
    noise = np.asarray(jax.random.normal(key, (args.num_pairs, num_agents * action_dim), dtype=jnp.float32))
    idx = np.concatenate([
        np.asarray(nearest_mode(jnp.asarray(noise[s:s + 2048]), jnp.asarray(modes), jnp.asarray(dual)))
        for s in range(0, args.num_pairs, 2048)
    ])
    idx_rebalanced, changed, counts_after = rebalance(idx, modes.shape[0], seed=args.seed)

    out = Path(args.output) if args.output else REPO_ROOT / cfg['sdot_cache'].format(seed=args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, targets=targets, targets_flat=modes, obs_t0=obs_t0, dual_weight=dual,
        noise=noise.reshape(args.num_pairs, num_agents, action_dim),
        target_idx=rep[idx], target_idx_rebalanced=rep[idx_rebalanced],
        support_idx=idx.astype(np.int32), support_idx_rebalanced=idx_rebalanced,
        counts_before=np.bincount(idx, minlength=modes.shape[0]).astype(np.int64), counts_after=counts_after,
        mode_representative_idx=rep, source_to_mode=row_to_mode, mode_source_counts=counts,
        num_rebalance_support_targets=np.asarray(modes.shape[0], dtype=np.int32),
        rebalance_changed_frac=np.asarray(changed, dtype=np.float32),
        mre_list=mre, l1_list=l1,
    )
    print(f'wrote {out}: {modes.shape[0]} modes, {changed:.2%} of pairs changed by rebalancing')


if __name__ == '__main__':
    main()
