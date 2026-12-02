#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = ('flow', 'imle', 'drift', 'mosdot')
EPS = 1e-12


def score(agent, method: str, seed: int, args):
    import jax
    import jax.numpy as jnp

    from methods.common.data import add_agent_ids, build_landmarks, build_obs
    from methods.common.labels import branch_directions, label_actions

    n_agents, action_dim = int(agent.config['num_agents']), int(agent.config['action_dim'])
    _, landmarks, group_ids = build_landmarks()
    obs = add_agent_ids(jnp.asarray(build_obs(np.zeros((n_agents, 2), np.float32), landmarks)))
    _, directions = branch_directions(landmarks, group_ids)

    def teacher_endpoint(z):
        z = z.reshape((1, 1, n_agents, action_dim))
        if method == 'drift':
            out = agent.network.select('actor_drift_teacher')(obs, z)
        else:
            out = agent.euler_actions(obs, z)
        return out[0, 0].reshape(-1)

    def student_endpoint(z):
        z = z.reshape((1, 1, n_agents, action_dim))
        return agent.network.select('actor_onestep_flow')(obs, z)[0, 0].reshape(-1)

    key = jax.random.PRNGKey(int(args.noise_seed) + 1009 * seed)
    key, jac_key, cf_key = jax.random.split(key, 3)
    m, k = int(args.jacobian_samples), int(args.counterfactuals_per_sample)

    z_jac = jax.random.normal(jac_key, (m, n_agents * action_dim))
    jac_rows = []
    for source, fn in (('teacher_unclipped_endpoint', teacher_endpoint), ('student_onestep', student_endpoint)):
        jac = np.asarray(jax.jit(jax.vmap(jax.jacfwd(fn)))(z_jac))
        block = jac.reshape((m, n_agents, action_dim, n_agents, action_dim))
        norms = np.sqrt(np.sum(block ** 2, axis=(2, 4)))
        same = np.eye(n_agents, dtype=bool)
        diag, offdiag = float(norms[:, same].mean()), float(norms[:, ~same].mean())
        jac_rows.append({
            'method': method, 'seed': seed, 'source': source, 'diag_jac_norm_mean': diag,
            'offdiag_jac_norm_mean': offdiag, 'offdiag_ratio': offdiag / max(diag, EPS), 'samples': m,
        })

    def teacher_actions(noises):
        out = []
        for start in range(0, int(noises.shape[0]), int(args.eval_batch)):
            z = noises[start:start + int(args.eval_batch)]
            out.append(np.asarray(agent.teacher_actions(jnp.repeat(obs, z.shape[0], axis=0), z[:, None])[:, 0], dtype=np.float32))
        return np.concatenate(out, axis=0)

    base_noises = jax.random.normal(cf_key, (m, n_agents, action_dim))
    base_labels = label_actions(teacher_actions(base_noises), directions)['mode_label']
    cf_rows = []
    for i in range(n_agents):
        key, sub = jax.random.split(key)
        cf = jax.random.normal(sub, (m, k, n_agents, action_dim))
        cf = cf.at[:, :, i, :].set(base_noises[:, None, i, :])
        actions = teacher_actions(cf.reshape((m * k, n_agents, action_dim)))
        labels = label_actions(actions, directions)['mode_label'].reshape((m, k, n_agents))[:, :, i]
        base = np.broadcast_to(base_labels[:, i][:, None], labels.shape)
        valid = (labels >= 0) & (base >= 0)
        cf_rows.append({
            'method': method, 'seed': seed, 'action_agent': i, 'fixed_noise_agent': i, 'base_samples': m,
            'counterfactuals_per_sample': k,
            'mode_flip_rate': float((labels[valid] != base[valid]).mean()) if np.any(valid) else 0.0,
            'valid_label_fraction': float(valid.mean()),
        })
    return jac_rows, cf_rows


def run_one(method: str, seed: int, args) -> None:
    import jax.numpy as jnp

    from methods.common import train as T
    from methods.common.data import build_landmarks, build_obs, dataset_from_config

    root = Path(args.aggregate_root)
    if args.score_pretrained:
        cfg = T.load_config(method, seed)
        n_agents = build_landmarks()[0].shape[0]
        obs = jnp.asarray(build_obs(np.zeros((n_agents, 2), np.float32), build_landmarks()[1]))
        agent = T.create_agent(cfg, obs, jnp.zeros((1, 1, n_agents, 2), jnp.float32))
        agent = T.load_checkpoint(agent, T.checkpoint_path(args.pretrained_root, method, seed))
    else:
        overrides = {'steps': args.smoke_steps, 'n_dataset': 1024} if args.smoke_steps > 0 else {}
        cfg = T.load_config(method, seed, **overrides)
        agent = T.train(cfg, dataset_from_config(cfg))
        path = T.checkpoint_path(root / 'checkpoints', method, seed)
        T.save_checkpoint(agent, path)
        agent = T.load_checkpoint(agent, path)
    jac_rows, cf_rows = score(agent, method, seed, args)
    T.write_json(root / 'scores' / f'{method}_seed{seed:03d}.json', {'jacobian': jac_rows, 'counterfactual': cf_rows})
    print(f'[{method} seed {seed}] scored', flush=True)


def write_csv(path: Path, rows) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--aggregate-root', required=True)
    p.add_argument('--score-pretrained', action='store_true')
    p.add_argument('--pretrained-root', default=str(ROOT / 'pretrained' / 'mlp'))
    p.add_argument('--gpus', default='0', help='comma-separated GPU ids, used when training')
    p.add_argument('--jacobian-samples', type=int, default=512)
    p.add_argument('--counterfactuals-per-sample', type=int, default=32)
    p.add_argument('--noise-seed', type=int, default=20260419)
    p.add_argument('--eval-batch', type=int, default=1024)
    p.add_argument('--smoke-steps', type=int, default=0, help='train this many steps on 1024 episodes instead')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker:
        run_one(args.methods[0], args.seeds[0], args)
        return
    root = Path(args.aggregate_root)
    root.mkdir(parents=True, exist_ok=True)
    pairs = [(m, s) for m in args.methods for s in args.seeds]
    if args.score_pretrained:
        for method, seed in pairs:
            run_one(method, seed, args)
    else:
        from pipeline.jobs import run_jobs

        jobs = []
        for method, seed in pairs:
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--methods', method, '--seeds', str(seed),
                   '--aggregate-root', str(root), '--jacobian-samples', str(args.jacobian_samples),
                   '--counterfactuals-per-sample', str(args.counterfactuals_per_sample),
                   '--noise-seed', str(args.noise_seed), '--eval-batch', str(args.eval_batch),
                   '--smoke-steps', str(args.smoke_steps)]
            jobs.append((f'{method} seed {seed}', cmd, root / 'logs' / f'{method}_seed{seed:03d}.log'))
        run_jobs(jobs, args.gpus)

    results = [json.loads((root / 'scores' / f'{m}_seed{s:03d}.json').read_text()) for m, s in pairs]
    write_csv(root / 'mlp_jacobian_summary.csv', [r for x in results for r in x['jacobian']])
    write_csv(root / 'mlp_counterfactual_summary.csv', [r for x in results for r in x['counterfactual']])
    print(f'wrote {root}')


if __name__ == '__main__':
    main()
