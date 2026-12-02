import jax
import jax.numpy as jnp
import numpy as np
import optax


def sq_dist(x, y):
    xx = jnp.sum(x * x, axis=-1, keepdims=True)
    yy = jnp.sum(y * y, axis=-1)[None, :]
    return jnp.clip(xx + yy - 2.0 * (x @ y.T), min=0.0)


def nearest_mode(x, modes, dual):
    return jnp.argmin(sq_dist(x, modes) - dual, axis=-1)


def solve_dual(modes, lr=10.0, steps=2000, batch_size=128, eps=0.01, ema=0.9999, seed=0):
    modes = jnp.asarray(modes, dtype=jnp.float32)
    k, dim = modes.shape
    nu = jnp.ones((k,), dtype=jnp.float32) / k
    opt = optax.adam(lr)
    dual = jnp.zeros((k,), dtype=jnp.float32)
    state = opt.init(dual)
    dual_avg = dual
    grad_avg = jnp.zeros_like(dual)
    key = jax.random.PRNGKey(seed)
    mre, l1 = [], []
    for step in range(steps):
        x = jax.random.normal(jax.random.fold_in(key, step), (batch_size, dim), dtype=jnp.float32)
        weights = jax.nn.softmax(-(sq_dist(x, modes) - dual) / eps, axis=-1)
        grad = jnp.mean(weights, axis=0) - nu
        updates, state = opt.update(grad, state, dual)
        dual = optax.apply_updates(dual, updates)
        grad_avg = ema * grad_avg + (1.0 - ema) * grad
        dual_avg = ema * dual_avg + (1.0 - ema) * dual
        mre.append(float(jnp.max(jnp.abs(grad_avg) / nu)))
        l1.append(float(jnp.sum(jnp.abs(grad_avg))))
    return dual_avg, np.asarray(mre, dtype=np.float32), np.asarray(l1, dtype=np.float32)


def rebalance(labels, k, seed=0):
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    out = labels.copy()
    moved = np.zeros(labels.size, dtype=bool)
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=k)
    mean = labels.size / k
    give = sorted(([j, int(counts[j] - mean)] for j in range(k) if counts[j] > mean), key=lambda p: -p[1])
    need = sorted(([j, int(mean - counts[j])] for j in range(k) if counts[j] < mean), key=lambda p: -p[1])
    while give and need:
        (src, extra), (dst, missing) = give[0], need[0]
        if extra <= 0:
            give.pop(0)
            continue
        if missing <= 0:
            need.pop(0)
            continue
        pool = np.flatnonzero((out == src) & ~moved)
        if pool.size == 0:
            give.pop(0)
            continue
        rng.shuffle(pool)
        n = min(extra, missing, pool.size)
        out[pool[:n]] = dst
        moved[pool[:n]] = True
        give[0][1] -= n
        need[0][1] -= n
    return out.astype(np.int32), moved.sum() / labels.size, np.bincount(out, minlength=k)
