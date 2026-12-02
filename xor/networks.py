# Adapted from FQL (https://github.com/seohongpark/fql), MIT License. See THIRD_PARTY_NOTICES.md.

from typing import Any, Sequence

import flax.linen as nn
import jax.numpy as jnp


def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims):
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x


class Value(nn.Module):
    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        self.value_net = mlp_class((*self.hidden_dims, 1), layer_norm=self.layer_norm)

    def __call__(self, observations, actions):
        inputs = jnp.concatenate([observations, actions], axis=-1)
        return self.value_net(inputs).squeeze(-1)


class ActorVectorField(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim))

    @nn.compact
    def __call__(self, observations, actions, times=None):
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            inputs = jnp.concatenate([observations, actions, times], axis=-1)
        return self.mlp(inputs)


class JointActorVectorField(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int

    @nn.compact
    def __call__(self, observations, actions, times=None):
        num_agents = actions.shape[-2]
        leading_shape = actions.shape[:-2]
        inputs = [
            jnp.reshape(observations, (*leading_shape, -1)),
            jnp.reshape(actions, (*leading_shape, -1)),
        ]
        if times is not None:
            inputs.append(jnp.reshape(times, (*leading_shape, -1)))
        joint_inputs = jnp.concatenate(inputs, axis=-1)
        v = MLP((*self.hidden_dims, num_agents * self.action_dim))(joint_inputs)
        return jnp.reshape(v, (*leading_shape, num_agents, self.action_dim))
