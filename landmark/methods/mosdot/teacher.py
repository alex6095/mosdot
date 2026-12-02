from functools import partial
from pathlib import Path
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from methods.common.agent import step_with_extra_loss


def load_cache(path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SDOT cache not found: {path}. Build it with methods/mosdot/precompute_sdot.py.")
    with np.load(path, allow_pickle=False) as data:
        cache = {
            'targets': np.asarray(data['targets'], dtype=np.float32),
            'obs_t0': np.asarray(data['obs_t0'], dtype=np.float32),
            'noise': np.asarray(data['noise'], dtype=np.float32),
            'target_idx': np.asarray(data['target_idx_rebalanced'], dtype=np.int32),
        }
        print(
            f"[mosdot] SDOT cache: {cache['noise'].shape[0]} pairs, {int(data['num_rebalance_support_targets'])} modes, "
            f"{float(data['rebalance_changed_frac']):.2%} of pairs changed by rebalancing"
        )
    return cache


def sample_cache(cache: Dict[str, np.ndarray], step: int, batch_size: int) -> Dict[str, np.ndarray]:
    num_pairs = cache['noise'].shape[0]
    pair_idx = (np.arange(batch_size, dtype=np.int64) + (int(step) * batch_size) % num_pairs) % num_pairs
    target_idx = cache['target_idx'][pair_idx]
    return {
        'observations': cache['obs_t0'][target_idx],
        'noises': cache['noise'][pair_idx],
        'targets': cache['targets'][target_idx],
    }


def assigned_flow_matching_loss(agent, pairs, grad_params, rng):
    obs = jnp.asarray(pairs['observations'], dtype=jnp.float32)
    x_0 = jnp.asarray(pairs['noises'], dtype=jnp.float32)
    x_1 = jnp.asarray(pairs['targets'], dtype=jnp.float32)
    t = jax.random.uniform(rng, (*x_1.shape[:-1], 1))
    x_t = (1.0 - t) * x_0 + t * x_1
    vel = x_1 - x_0
    B, N = obs.shape[:2]
    agent_ids = jax.nn.one_hot(jnp.arange(N), N, dtype=obs.dtype)
    agent_ids = jnp.broadcast_to(agent_ids[None, :, :], (B, N, N))
    obs = jnp.concatenate([agent_ids, obs], axis=-1)
    pred = agent.network.select('actor_bc_flow')(obs, x_t, agent.time_embed(t), params=grad_params)
    return jnp.mean((pred - vel) ** 2)


@partial(jax.jit, static_argnames=('max_norm',))
def _update(agent, batch, pairs, rng, max_norm):
    rng, actor_rng, critic_rng, pair_rng = jax.random.split(rng, 4)

    def extra_loss(prepared, grad_params):
        return assigned_flow_matching_loss(agent, pairs, grad_params, pair_rng)

    network, info = step_with_extra_loss(agent, batch, (actor_rng, critic_rng), extra_loss, max_norm, 'mosdot')
    return agent.replace(network=network), info


def update(agent, batch, step, cfg, cache: Dict[str, Any]):
    pairs = sample_cache(cache, step, int(cfg['mosdot_batch_size']))
    new_rng, rng = jax.random.split(agent.rng)
    agent, info = _update(agent, batch, pairs, rng, max_norm=float(cfg['mosdot_grad_max_norm']))
    return agent.replace(rng=new_rng), info
