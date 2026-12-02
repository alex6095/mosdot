# rs_imle_loss is adapted from IMLE Policy (https://github.com/krishanrana/imle_policy), MIT License.
# See THIRD_PARTY_NOTICES.md.

from functools import partial

import jax
import jax.numpy as jnp

from methods.common.agent import step_with_extra_loss


def rs_imle_loss(real_actions, candidate_actions, epsilon):
    diff = candidate_actions - real_actions[:, None, :]
    distances = jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + 1e-8)
    valid = (distances > epsilon).astype(jnp.float32)
    dist_max = jnp.max(distances)
    masked = distances + (1.0 - valid) * dist_max
    min_distances = jnp.min(masked, axis=-1)
    valid_real = (min_distances < dist_max).astype(jnp.float32)
    valid_sum = jnp.sum(valid_real)
    return jnp.where(valid_sum > 0, jnp.sum(min_distances * valid_real) / valid_sum, 0.0)


def rs_imle_objective(agent, prepared, grad_params, rng, K, prefix_steps, epsilon):
    obs = prepared['observations'][:prefix_steps]
    acts = prepared['actions'][:prefix_steps]
    ps, bsz, n_ag, D = acts.shape
    noises = jax.random.normal(rng, (K, *acts.shape))

    def rollout(noise):
        return jnp.clip(agent.euler_actions(obs, noise, params=grad_params), -1, 1)

    candidates = jax.vmap(rollout)(noises)
    real = jnp.transpose(acts, (1, 2, 0, 3)).reshape(bsz, n_ag * ps * D)
    cand = jnp.transpose(candidates, (2, 3, 0, 1, 4))
    cand = cand.transpose(0, 2, 1, 3, 4).reshape(bsz, K, n_ag * ps * D)
    return rs_imle_loss(real, cand, epsilon)


@partial(jax.jit, static_argnames=('K', 'prefix_steps', 'epsilon', 'max_norm'))
def _update(agent, batch, step, rng, K, prefix_steps, epsilon, max_norm):
    rng, actor_rng, critic_rng = jax.random.split(rng, 3)
    rs_rng = jax.random.fold_in(rng, step)

    def extra_loss(prepared, grad_params):
        return rs_imle_objective(agent, prepared, grad_params, rs_rng, K, prefix_steps, epsilon)

    network, info = step_with_extra_loss(agent, batch, (actor_rng, critic_rng), extra_loss, max_norm, 'rs_imle')
    return agent.replace(network=network), info


def update(agent, batch, step, cfg):
    new_rng, rng = jax.random.split(agent.rng)
    agent, info = _update(
        agent, batch, step, rng,
        K=int(cfg['rs_imle_K']),
        prefix_steps=int(cfg['rs_imle_prefix_steps']),
        epsilon=float(cfg['rs_imle_epsilon']),
        max_norm=float(cfg['rs_imle_grad_max_norm']),
    )
    return agent.replace(rng=new_rng), info
