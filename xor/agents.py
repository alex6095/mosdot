# Adapted from FQL (https://github.com/seohongpark/fql), MIT License. See THIRD_PARTY_NOTICES.md.

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from flax_utils import ModuleDict, TrainState, nonpytree_field
from networks import ActorVectorField, JointActorVectorField, Value
from sdot import cell_index, solve_dual

CONFIG = dict(
    lr=3e-4,
    hidden_dims=(512, 512, 512, 512),
    discount=0.995,
    tau=0.005,
    alpha=3.0,
    flow_steps=10,
)


def add_agent_ids(obs):
    n = obs.shape[2]
    ids = jax.nn.one_hot(jnp.arange(n), n, dtype=obs.dtype)
    return jnp.concatenate([jnp.broadcast_to(ids, (*obs.shape[:2], n, n)), obs], axis=-1)


def time_major(x):
    return jnp.transpose(x, (1, 0, *range(2, x.ndim)))


def prepare_batch(batch):
    return {
        'observations': time_major(add_agent_ids(batch['observations'])),
        'actions': time_major(batch['actions']),
        'rewards': time_major(batch['rewards']),
        'terminals': time_major(jnp.array(batch['terminals'], 'float32')),
    }


class XorAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        _, key = jax.random.split(rng)
        next_actions = jnp.clip(self.sample_actions(batch['observations'][1:], seed=key), -1, 1)
        next_q = self.network.select('target_critic')(batch['observations'][1:], actions=next_actions).mean(axis=0)
        target = batch['rewards'][:-1] + self.config['discount'] * (1.0 - batch['terminals'][1:]) * next_q
        q = self.network.select('critic')(batch['observations'][:-1], actions=batch['actions'][:-1], params=grad_params)
        target = target.mean(axis=-1)
        q_team = q.mean(axis=-1)
        loss = jnp.square(q_team - target).mean()
        return loss, {
            'critic_loss': loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'mixed_q': q_team.mean(),
        }

    def student_loss(self, obs, actions, target):
        distill_loss = jnp.mean((actions - target) ** 2)
        q = jnp.mean(self.network.select('critic')(obs, actions=jnp.clip(actions, -1, 1)), axis=0)
        q_team = q.mean(axis=-1)
        q_loss = -q_team.mean()
        q_loss = jax.lax.stop_gradient(1 / jnp.abs(q_team).mean()) * q_loss
        return distill_loss, q_loss, q, q_team

    def actor_info(self, batch, rng, flow_loss, distill_loss, q_loss, q, q_team):
        loss = flow_loss + self.config['alpha'] * distill_loss + q_loss
        mse = jnp.mean((self.sample_actions(batch['observations'], seed=rng) - batch['actions']) ** 2)
        return loss, {
            'actor_loss': loss,
            'bc_flow_loss': flow_loss,
            'distill_loss': distill_loss,
            'q_loss': q_loss,
            'q': q.mean(),
            'mixed_q': q_team.max(),
            'mse': mse,
        }

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def compute_flow_actions(self, observations, noises):
        actions = noises
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_bc_flow')(observations, actions, t)
            actions = actions + vels / self.config['flow_steps']
        return jnp.clip(actions, -1, 1)

    @staticmethod
    def build(seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)
        action_dim = ex_actions.shape[-1]
        hidden_dims = config['hidden_dims']
        ex_obs = add_agent_ids(ex_observations)

        critic_def = Value(hidden_dims=hidden_dims, num_ensembles=2)
        network_info = dict(
            critic=(critic_def, (ex_obs, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_obs, ex_actions)),
            actor_bc_flow=(JointActorVectorField(hidden_dims, action_dim), (ex_obs, ex_actions, ex_actions[..., :1])),
            actor_onestep_flow=(ActorVectorField(hidden_dims, action_dim), (ex_obs, ex_actions)),
        )
        network_def = ModuleDict({k: v[0] for k, v in network_info.items()})
        params = network_def.init(init_rng, **{k: v[1] for k, v in network_info.items()})['params']
        network = TrainState.create(network_def, params, tx=optax.adam(learning_rate=config['lr']))
        network.params['modules_target_critic'] = network.params['modules_critic']

        config = {**config, 'action_dim': action_dim, 'num_agents': ex_actions.shape[-2]}
        return rng, network, flax.core.FrozenDict(**config)


class MACFlowAgent(XorAgent):
    def actor_loss(self, batch, grad_params, rng):
        rng, x_rng, t_rng = jax.random.split(rng, 3)
        x_1 = batch['actions']
        x_0 = jax.random.normal(x_rng, (*x_1.shape[:-1], self.config['action_dim']))
        t = jax.random.uniform(t_rng, (*x_1.shape[:-2], 1, 1))
        t = jnp.broadcast_to(t, (*x_1.shape[:-1], 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0
        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
        flow_loss = jnp.mean((pred - vel) ** 2)

        rng, noise_rng = jax.random.split(rng)
        noises = jax.random.normal(noise_rng, (*x_1.shape[:-1], self.config['action_dim']))
        target = self.compute_flow_actions(batch['observations'], noises=noises)
        actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
        return self.actor_info(batch, rng, flow_loss, *self.student_loss(batch['observations'], actions, target))

    @jax.jit
    def total_loss(self, batch, grad_params, rng):
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        batch = prepare_batch(batch)
        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        info = {f'critic/{k}': v for k, v in critic_info.items()}
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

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
    def create(cls, seed, ex_observations, ex_actions):
        rng, network, config = cls.build(seed, ex_observations, ex_actions, CONFIG)
        return cls(rng=rng, network=network, config=config)


class MoSDOTAgent(XorAgent):
    modes: Any
    dual: Any

    def student_actions(self, observations, z, params=None):
        actions = self.network.select('actor_onestep_flow')(observations, z, params=params)
        if not self.config['shared_signal']:
            return actions
        n, dim = z.shape[-2:]
        cell = cell_index(z.reshape((-1, n * dim)), self.modes, self.dual)
        return self.modes[cell].reshape(z.shape) + actions

    def actor_loss(self, batch, grad_params, rng, noise, target):
        rng, t_rng, z_rng = jax.random.split(rng, 3)
        n_steps, n_batch, n, _ = batch['actions'].shape
        t = jax.random.uniform(t_rng, (n_steps, n_batch, 1, 1))
        t = jnp.broadcast_to(t, (n_steps, n_batch, n, 1))
        x_t = (1.0 - t) * noise + t * target
        vel = target - noise
        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
        flow_loss = jnp.mean((pred - vel) ** 2)

        z = jax.random.normal(z_rng, (n_steps, n_batch, n, self.config['action_dim']))
        teacher = self.compute_flow_actions(batch['observations'], noises=z)
        actions = self.student_actions(batch['observations'], z, params=grad_params)
        return self.actor_info(batch, rng, flow_loss, *self.student_loss(batch['observations'], actions, teacher))

    @jax.jit
    def total_loss(self, batch, grad_params, rng, noise, target):
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        batch = prepare_batch(batch)
        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng, noise, target)
        info = {f'critic/{k}': v for k, v in critic_info.items()}
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

    def paired_noise(self, batch, key):
        n_batch, n_steps, n, dim = batch['actions'].shape
        z = jax.random.normal(key, (n_steps, n_batch, n, dim))
        cell = np.asarray(cell_index(z.reshape(n_steps * n_batch, n * dim), self.modes, self.dual))
        return z, self.modes[cell].reshape(n_steps, n_batch, n, dim)

    def update(self, batch):
        new_rng, rng, key = jax.random.split(self.rng, 3)
        noise, target = self.paired_noise(batch, key)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng, noise, target)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, seed):
        key, _ = jax.random.split(seed)
        z = jax.random.normal(key, (*observations.shape[:-2], self.config['num_agents'], self.config['action_dim']))
        return jnp.clip(self.student_actions(observations, z), -1, 1)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, dataset_actions, shared_signal=True):
        n, dim = ex_actions.shape[-2:]
        modes, counts = np.unique(np.asarray(dataset_actions).reshape(-1, n * dim), axis=0, return_counts=True)
        mass = counts.astype(np.float32) / float(counts.sum())
        dual = solve_dual(jnp.asarray(modes, dtype=jnp.float32), jnp.asarray(mass), jax.random.PRNGKey(seed + 31337))
        rng, network, config = cls.build(seed, ex_observations, ex_actions, {**CONFIG, 'shared_signal': shared_signal})
        return cls(rng=rng, network=network, config=config, modes=jnp.asarray(modes, dtype=jnp.float32), dual=dual)
