from itertools import permutations
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

BASE_LANDMARKS = np.array([[-1.0, 1.0], [0.0, -1.0], [1.0, 1.0]], dtype=np.float32)
BATCH_KEYS = ('observations', 'actions', 'rewards', 'terminals')


def add_agent_ids(obs):
    n = obs.shape[2]
    ids = jax.nn.one_hot(jnp.arange(n), n, dtype=obs.dtype)
    return jnp.concatenate([jnp.broadcast_to(ids, (*obs.shape[:2], n, n)), obs], axis=-1)


def time_major(x):
    return jnp.transpose(x, (1, 0, *range(2, x.ndim)))


def prepare_batch(batch: Mapping[str, Any]) -> Dict[str, jnp.ndarray]:
    return {
        'observations': time_major(add_agent_ids(jnp.asarray(batch['observations']))),
        'actions': time_major(jnp.asarray(batch['actions'])),
        'rewards': time_major(jnp.asarray(batch['rewards'])),
        'terminals': time_major(jnp.asarray(batch['terminals'], dtype=jnp.float32)),
    }


def build_obs(positions: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    pos = np.asarray(positions, dtype=np.float32)
    if pos.ndim == 2:
        pos = pos[None, ...]
    B, N, _ = pos.shape
    lm_flat = np.asarray(landmarks, dtype=np.float32).reshape(1, -1)
    lm_block = np.repeat(lm_flat, B, axis=0)
    obs = np.zeros((B, 1, N, 2 + lm_flat.shape[1] + (N - 1) * 2), dtype=np.float32)
    for i in range(N):
        others = np.concatenate([pos[:, :i, :], pos[:, i + 1:, :]], axis=1).reshape(B, -1)
        obs[:, 0, i, :] = np.concatenate([pos[:, i, :], lm_block, others], axis=1)
    return obs


def build_landmarks(factor: int = 2):
    base = BASE_LANDMARKS.copy()
    N = base.shape[0]
    ring_r = float(np.mean(np.linalg.norm(base, axis=1)))
    angles = np.linspace(0.0, 2.0 * np.pi, num=N * factor, endpoint=False, dtype=np.float32)
    children = np.stack([ring_r * np.cos(angles), ring_r * np.sin(angles)], axis=1).astype(np.float32)
    group_ids = np.repeat(np.arange(N, dtype=np.int32), factor)
    return base, children, group_ids


def assign_to_base(pos, base):
    cost = np.sum((pos[:, None, :] - base[None]) ** 2, axis=-1).astype(np.float64)

    def key(perm):
        out, total = [], 0.0
        for i in reversed(range(len(perm))):
            total = cost[i, perm[i]] + total
            out = [total, perm[i]] + out
        return out

    return np.asarray(min(permutations(range(len(base)), len(pos)), key=key), dtype=np.int32)


class BalancedChildSampler:
    def __init__(self, group_ids: np.ndarray, rng: np.random.Generator):
        self.rng = rng
        self.orders = []
        for g in range(int(np.max(group_ids)) + 1):
            children = np.where(group_ids == g)[0].astype(np.int32)
            self.orders.append(rng.permutation(children).astype(np.int32))
        self.counts = np.zeros((len(self.orders),), dtype=np.int32)

    def __call__(self, g: int) -> int:
        order = self.orders[g]
        pos = int(self.counts[g] % order.size)
        if pos == 0 and self.counts[g] > 0:
            order = self.rng.permutation(order).astype(np.int32)
            self.orders[g] = order
        self.counts[g] += 1
        return int(order[pos])


def step_towards(pos, goals, speed_max):
    delta = np.zeros_like(pos)
    for i, d in enumerate(goals - pos):
        dist = float(np.linalg.norm(d))
        if dist >= 1e-8:
            delta[i] = d / dist * min(dist, speed_max)
    return delta


def make_dataset(n_episodes: int, T: int, seed: int, noise_sigma: float, reward_c: float,
                 speed_max: float) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    base, landmarks, group_ids = build_landmarks()
    n = base.shape[0]
    members = np.stack([np.flatnonzero(group_ids == g) for g in range(n)])
    pick_child = BalancedChildSampler(group_ids, rng)

    obs = np.zeros((n_episodes, T, n, 2 + landmarks.size + 2 * (n - 1)), dtype=np.float32)
    acts = np.zeros((n_episodes, T, n, 2), dtype=np.float32)
    rews = np.zeros((n_episodes, T, n), dtype=np.float32)
    terms = np.zeros((n_episodes, T, n), dtype=np.float32)
    terms[:, -1] = 1.0

    for b in range(n_episodes):
        pos = np.zeros((n, 2), dtype=np.float32)
        start = assign_to_base(pos, base)
        rng.random()
        goals = landmarks[[pick_child(int(g)) for g in start]]
        for t in range(T):
            obs[b, t] = build_obs(pos, landmarks)[0, 0]
            acts[b, t] = step_towards(pos, goals, speed_max)
            d = pos[:, None, :] - landmarks[members[assign_to_base(pos, base)]]
            rews[b, t] = -reward_c * np.min(np.sum(d * d, axis=-1), axis=1).astype(np.float64)
            pos = pos + acts[b, t]
            if noise_sigma > 0:
                pos = pos + rng.normal(0.0, noise_sigma, size=pos.shape).astype(np.float32)

    return {
        'observations': jnp.array(obs),
        'actions': jnp.array(acts),
        'rewards': jnp.array(rews),
        'terminals': jnp.array(terms),
        'landmarks': jnp.array(landmarks),
        'landmarks_base': jnp.array(base),
        'landmark_group_ids': jnp.array(group_ids, dtype=jnp.int32),
    }


def dataset_from_config(cfg: Mapping[str, Any]) -> Dict[str, jnp.ndarray]:
    return make_dataset(
        n_episodes=int(cfg['n_dataset']),
        T=int(cfg['horizon']),
        seed=int(cfg['seed']),
        noise_sigma=float(cfg['noise_sigma']),
        reward_c=float(cfg['reward_c']),
        speed_max=float(cfg['speed_max']),
    )
