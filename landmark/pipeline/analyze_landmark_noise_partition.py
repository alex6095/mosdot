#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp

from methods.common import train as T
from methods.common.data import add_agent_ids, build_obs, dataset_from_config
from methods.common.labels import ANGLE_THRESHOLD_DEG, branch_directions, label_actions


def sample_teacher(agent, landmarks, num_noise: int, noise_seed: int, eval_batch: int):
    n_agents, action_dim = int(agent.config['num_agents']), int(agent.config['action_dim'])
    obs = add_agent_ids(jnp.asarray(build_obs(np.zeros((n_agents, 2), np.float32), landmarks)))
    noises = jax.random.normal(jax.random.PRNGKey(noise_seed), (num_noise, 1, n_agents, action_dim))
    actions = []
    for start in range(0, num_noise, eval_batch):
        z = noises[start:start + eval_batch]
        actions.append(np.asarray(agent.teacher_actions(jnp.repeat(obs, z.shape[0], axis=0), z)[:, 0], dtype=np.float32))
    return np.asarray(noises[:, 0], dtype=np.float32), np.concatenate(actions, axis=0)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=T.METHODS, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--artifact-root', required=True)
    p.add_argument('--num-noise', type=int, default=8192)
    p.add_argument('--noise-seed', type=int, default=20260419)
    p.add_argument('--eval-batch', type=int, default=2048)
    p.add_argument('--smoke-steps', type=int, default=0, help='train this many steps on 1024 episodes instead')
    args = p.parse_args(argv)

    overrides = {'steps': args.smoke_steps, 'n_dataset': 1024} if args.smoke_steps > 0 else {}
    cfg = T.load_config(args.method, args.seed, **overrides)
    dataset = dataset_from_config(cfg)
    agent = T.train(cfg, dataset)

    landmarks = np.asarray(dataset['landmarks'], dtype=np.float32)
    group_ids = np.asarray(dataset['landmark_group_ids'], dtype=np.int32)
    noises, actions = sample_teacher(agent, landmarks, args.num_noise, args.noise_seed, args.eval_batch)
    child_indices, child_dirs = branch_directions(landmarks, group_ids)
    labels = label_actions(actions, child_dirs)

    out_dir = Path(args.artifact_root) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f'noise_partition_samples_{args.method}.npz',
        noises=noises, actions=actions, landmarks=landmarks, landmark_group_ids=group_ids,
        child_indices=child_indices, child_dirs=child_dirs, **labels,
    )
    mode = labels['mode_label']
    per_agent = []
    for i in range(mode.shape[1]):
        n0, n1 = int((mode[:, i] == 0).sum()), int((mode[:, i] == 1).sum())
        per_agent.append({
            'agent': i, 'count_mode0': n0, 'count_mode1': n1, 'count_fan': int((mode[:, i] < 0).sum()),
            'valid_fraction': (n0 + n1) / mode.shape[0], 'balance': 2 * min(n0, n1) / max(n0 + n1, 1),
        })
    T.write_json(out_dir / f'noise_partition_summary_{args.method}.json', {
        'config': cfg, 'num_noise': args.num_noise, 'noise_seed': args.noise_seed,
        'angle_threshold_deg': ANGLE_THRESHOLD_DEG, 'per_agent': per_agent,
    })
    print(f'[{args.method} seed {args.seed}] wrote {out_dir}')


if __name__ == '__main__':
    main()
