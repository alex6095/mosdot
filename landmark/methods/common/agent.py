# Adapted from FQL (https://github.com/seohongpark/fql), MIT License. See THIRD_PARTY_NOTICES.md.

import copy
from typing import Any, Mapping

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from methods.common.data import add_agent_ids, prepare_batch
from methods.common.flax_utils import ModuleDict, TrainState, nonpytree_field
from methods.common.networks import ActorVectorField, JointActorVectorField, Value

DEFAULTS = dict(
    lr=3e-4,
    hidden_dims=(512, 512, 512, 512),
    discount=0.995,
    tau=0.005,
    alpha=3.0,
    flow_steps=10,
    t_embed_frequencies=8,
    critic_bootstrap_policy='teacher',
    q_loss_weight=0.0,
)


class LandmarkAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def teacher_actions(self, observations, noises):
        raise NotImplementedError

    def actor_loss(self, batch, grad_params, rng):
        raise NotImplementedError

    def _sample_bootstrap_actions(self, observations, rng):
        if self.config['critic_bootstrap_policy'] == 'teacher':
            noises = jax.random.normal(rng, (*observations.shape[:3], self.config['action_dim']))
            actions = self.teacher_actions(observations, noises)
        else:
            actions = self.sample_actions(observations, seed=rng)
        return jnp.clip(actions, -1, 1)

    def critic_loss(self, batch, grad_params, rng):
        _, key = jax.random.split(rng)
        next_actions = self._sample_bootstrap_actions(batch['observations'][1:], key)
        next_q = self.network.select('target_critic')(batch['observations'][1:], actions=next_actions).mean(axis=0)
        target = batch['rewards'][:-1] + self.config['discount'] * (1.0 - batch['terminals'][1:]) * next_q
        q = self.network.select('critic')(batch['observations'][:-1], actions=batch['actions'][:-1], params=grad_params)
        loss = jnp.square(q - target).mean()
        return loss, {'critic_loss': loss, 'q_mean': q.mean()}

    def student_losses(self, obs, noises, grad_params):
        target = self.teacher_actions(obs, noises)
        actions = self.network.select('actor_onestep_flow')(obs, noises, params=grad_params)
        distill_loss = jnp.mean((actions - target) ** 2)
        q = self.network.select('critic')(obs, actions=jnp.clip(actions, -1, 1)).mean(axis=0).mean(axis=-1)
        q_loss = -q.mean()
        return distill_loss, jax.lax.stop_gradient(1 / jnp.abs(q).mean()) * q_loss

    @jax.jit
    def total_loss(self, batch, grad_params, rng):
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        batch = prepare_batch(batch)
        info = {}
        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        info.update({f'critic/{k}': v for k, v in critic_info.items()})
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            network.params[f'modules_{module_name}'],
            network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, seed):
        key, _ = jax.random.split(seed)
        noises = jax.random.normal(key, (*observations.shape[:3], self.config['action_dim']))
        return jnp.clip(self.network.select('actor_onestep_flow')(observations, noises), -1, 1)

    @classmethod
    def create(cls, seed: int, ex_observations, ex_actions, config: Mapping[str, Any]):
        config = {**DEFAULTS, **config}
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        action_dim = ex_actions.shape[-1]
        config['action_dim'] = action_dim
        config['num_agents'] = ex_actions.shape[-2]
        hidden_dims = tuple(config['hidden_dims'])
        ex_obs = add_agent_ids(ex_observations)

        critic_def = Value(hidden_dims=hidden_dims, num_ensembles=2)
        teacher_def = JointActorVectorField(hidden_dims=hidden_dims, action_dim=action_dim)
        student_def = ActorVectorField(hidden_dims=hidden_dims, action_dim=action_dim)
        network_info = {
            'critic': (critic_def, (ex_obs, ex_actions)),
            'target_critic': (copy.deepcopy(critic_def), (ex_obs, ex_actions)),
            cls.teacher_module: (teacher_def, cls.teacher_example_inputs(ex_obs, ex_actions, config)),
            'actor_onestep_flow': (student_def, (ex_obs, ex_actions)),
        }
        network_def = ModuleDict({k: v[0] for k, v in network_info.items()})
        network_params = network_def.init(init_rng, **{k: v[1] for k, v in network_info.items()})['params']
        network = TrainState.create(network_def, network_params, tx=optax.adam(learning_rate=config['lr']))
        network.params['modules_target_critic'] = network.params['modules_critic']
        return cls(rng=rng, network=network, config=flax.core.FrozenDict(**config))


class FlowTeacherAgent(LandmarkAgent):
    teacher_module = 'actor_bc_flow'

    @staticmethod
    def teacher_example_inputs(ex_obs, ex_actions, config):
        ex_times = jnp.zeros((*ex_actions.shape[:-1], 2 * int(config['t_embed_frequencies'])), dtype=jnp.float32)
        return ex_obs, ex_actions, ex_times

    def time_embed(self, t):
        freqs = jnp.asarray(2.0 ** np.arange(int(self.config['t_embed_frequencies'])), dtype=t.dtype) * jnp.pi
        ang = t * freqs
        return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)

    def euler_actions(self, observations, noises, params=None):
        flow_steps = int(self.config['flow_steps'])
        actions = noises
        for i in range(flow_steps):
            t = jnp.full((*observations.shape[:-1], 1), i / flow_steps)
            vels = self.network.select('actor_bc_flow')(observations, actions, self.time_embed(t), params=params)
            actions = actions + vels / flow_steps
        return actions

    @jax.jit
    def teacher_actions(self, observations, noises):
        return jnp.clip(self.euler_actions(observations, noises), -1, 1)

    def flow_matching_loss(self, obs, actions, grad_params, rng):
        _, x_rng, t_rng = rng
        x_0 = jax.random.normal(x_rng, (*actions.shape[:-1], self.config['action_dim']))
        t = jax.random.uniform(t_rng, (*actions.shape[:-1], 1))
        x_t = (1 - t) * x_0 + t * actions
        vel = actions - x_0
        pred = self.network.select('actor_bc_flow')(obs, x_t, self.time_embed(t), params=grad_params)
        sq_err = (pred - vel) ** 2
        weight = self.config['flow_t0_weight']
        if weight is None:
            return jnp.mean(sq_err)
        w = jnp.where(jnp.arange(sq_err.shape[0]) == 0, float(weight), 1.0)[:, None, None, None]
        num = (sq_err * w).sum()
        denom = w.sum() * sq_err.shape[1] * sq_err.shape[2] * sq_err.shape[3]
        return num / (denom + 1e-8)

    def actor_loss(self, batch, grad_params, rng):
        obs, actions = batch['observations'][:-1], batch['actions'][:-1]
        keys = jax.random.split(rng, 3)
        flow_loss = self.flow_matching_loss(obs, actions, grad_params, keys)

        _, noise_rng = jax.random.split(keys[0])
        noises = jax.random.normal(noise_rng, (*actions.shape[:-1], self.config['action_dim']))
        distill_loss, q_loss = self.student_losses(obs, noises, grad_params)
        loss = flow_loss + self.config['alpha'] * distill_loss + float(self.config['q_loss_weight']) * q_loss
        return loss, {'actor_loss': loss, 'flow_loss': flow_loss, 'distill_loss': distill_loss, 'q_loss': q_loss}


def clip_by_global_norm(grads, max_norm):
    leaves = jax.tree_util.tree_leaves(grads)
    norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in leaves) + 1e-12)
    scale = jnp.minimum(1.0, max_norm / norm)
    return jax.tree_util.tree_map(lambda g: g * scale, grads), norm


def step_with_extra_loss(agent, batch, rng_parts, extra_loss_fn, max_norm, name):
    actor_rng, critic_rng = rng_parts
    prepared = prepare_batch(batch)

    def main_loss_fn(grad_params):
        critic_loss, critic_info = agent.critic_loss(prepared, grad_params, critic_rng)
        actor_loss, actor_info = agent.actor_loss(prepared, grad_params, actor_rng)
        info = {f'critic/{k}': v for k, v in critic_info.items()}
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

    main_grads, info = jax.grad(main_loss_fn, has_aux=True)(agent.network.params)
    extra_grads, extra_loss = jax.grad(lambda p: (extra_loss_fn(prepared, p),) * 2, has_aux=True)(agent.network.params)
    extra_grads, extra_norm = clip_by_global_norm(extra_grads, max_norm)
    grads = jax.tree_util.tree_map(lambda m, e: m + e, main_grads, extra_grads)
    network = agent.network.apply_gradients(grads=grads)
    agent.target_update(network, 'critic')
    info[f'teacher/{name}_loss'] = extra_loss
    info[f'teacher/{name}_grad_norm'] = extra_norm
    return network, info
