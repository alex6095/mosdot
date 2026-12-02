import functools

import jax
import jax.numpy as jnp
import optax


def cell_index(x, modes, dual):
    cost = jnp.sum((x[:, None, :] - modes[None, :, :]) ** 2, axis=-1)
    return jnp.argmin(cost - dual[None, :], axis=1).astype(jnp.int32)


@functools.partial(jax.jit, static_argnames=('steps', 'batch_size', 'lr', 'ema'))
def solve_dual(modes, mass, key, steps=200, batch_size=128, lr=0.5, ema=0.99):
    k, dim = modes.shape
    opt = optax.adam(lr)

    def step(carry, _):
        dual, dual_avg, state, key = carry
        key, sub = jax.random.split(key)
        x = jax.random.normal(sub, (batch_size, dim))
        share = jnp.bincount(cell_index(x, modes, dual), length=k).astype(jnp.float32) / batch_size
        updates, state = opt.update(share - mass, state, dual)
        dual = optax.apply_updates(dual, updates)
        return (dual, ema * dual_avg + (1.0 - ema) * dual, state, key), None

    dual = jnp.zeros(k, dtype=jnp.float32)
    (_, dual_avg, _, _), _ = jax.lax.scan(step, (dual, dual, opt.init(dual), key), length=steps)
    return dual_avg
