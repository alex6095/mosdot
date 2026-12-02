import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from agents import MACFlowAgent, MoSDOTAgent, add_agent_ids


def make_dataset(n, seed):
    u = np.random.default_rng(seed).random((n, 2))
    joint = np.where(u[:, 1:] < 0.5, [[1.0, -1.0]], [[-1.0, 1.0]]).astype(np.float32)
    terminals = np.zeros((n, 2, 2), dtype=np.float32)
    terminals[:, 1] = 1.0
    return {
        'observations': jnp.zeros((n, 2, 2, 1), dtype=jnp.float32),
        'actions': jnp.array(np.repeat(joint[:, None, :, None], 2, axis=1)),
        'rewards': jnp.ones((n, 2, 2), dtype=jnp.float32),
        'terminals': jnp.array(terminals),
    }


def draw(policy, agent, key, n):
    obs = add_agent_ids(jnp.zeros((1, 1, 2, 1), dtype=jnp.float32))
    out = []
    for _ in range(n):
        key, sub = jax.random.split(key)
        out.append(np.array(policy(agent, obs, sub)[0, 0]).reshape(-1))
    return np.asarray(out)


def teacher(agent, obs, key):
    return agent.compute_flow_actions(obs, jax.random.normal(key, (1, 1, 2, 1)))


def student(agent, obs, key):
    return agent.sample_actions(obs, seed=key)


def xor_reward(samples):
    return float(np.mean(np.sign(samples[:, 0]) != np.sign(samples[:, 1])))


def train(agent, data, steps, seed, batch_size=64, log_every=200, n_samples=2000):
    batches = np.random.RandomState(seed)
    key = jax.random.PRNGKey(seed)
    for step in range(steps):
        idx = batches.randint(0, data['actions'].shape[0], size=batch_size)
        agent, _ = agent.update({k: v[idx] for k, v in data.items()})
        if step % log_every == 0 or step == steps - 1:
            key, k_teacher, k_student = jax.random.split(key, 3)
            samples = {'teacher': draw(teacher, agent, k_teacher, n_samples),
                       'student': draw(student, agent, k_student, n_samples)}
            print(f'step {step:4d}  reward: teacher {xor_reward(samples["teacher"]):.3f}'
                  f'  student {xor_reward(samples["student"]):.3f}', flush=True)
    return agent, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['macflow', 'mosdot', 'mosdot_no_shared'], default='mosdot')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--out-dir', default='outputs/samples')
    args = parser.parse_args()

    data = make_dataset(50000, args.seed)
    ex_obs, ex_act = data['observations'][:1, :1], data['actions'][:1, :1]
    if args.method == 'macflow':
        agent = MACFlowAgent.create(args.seed, ex_obs, ex_act)
    else:
        agent = MoSDOTAgent.create(args.seed, ex_obs, ex_act, data['actions'], shared_signal=args.method == 'mosdot')

    start = time.time()
    _, samples = train(agent, data, args.steps, args.seed)
    out = Path(args.out_dir) / f'{args.method}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **samples)
    print(f'wrote {out} ({time.time() - start:.0f} s)')


if __name__ == '__main__':
    main()
