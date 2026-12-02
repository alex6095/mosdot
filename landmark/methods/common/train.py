import json
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import flax
import jax
import numpy as np

from methods.common.agent import FlowTeacherAgent
from methods.common.data import BATCH_KEYS
from methods.drift.agent import DriftTeacherAgent
from methods.imle import rs_imle
from methods.mosdot import teacher as mosdot_teacher

REPO_ROOT = Path(__file__).resolve().parents[2]
METHODS = ('flow', 'imle', 'drift', 'mosdot')
AGENTS = {'flow': FlowTeacherAgent, 'imle': FlowTeacherAgent, 'drift': DriftTeacherAgent, 'mosdot': FlowTeacherAgent}
AGENT_KEYS = (
    'alpha', 'critic_bootstrap_policy', 'q_loss_weight', 'flow_t0_weight',
    'drift_weight', 'drift_G', 'drift_R_list', 'drift_norm_mode',
)
SAVED_MODULES = ('teacher', 'student')


def load_config(method: str, seed: int, **overrides: Any) -> Dict[str, Any]:
    with (REPO_ROOT / 'methods' / method / 'config.json').open() as f:
        cfg = json.load(f)
    cfg.update(overrides)
    cfg['method'] = method
    cfg['seed'] = int(seed)
    return cfg


def create_agent(cfg: Mapping[str, Any], ex_observations, ex_actions):
    agent_cfg = {k: (tuple(cfg[k]) if isinstance(cfg[k], list) else cfg[k]) for k in AGENT_KEYS if k in cfg}
    return AGENTS[cfg['method']].create(
        seed=int(cfg['seed']), ex_observations=ex_observations, ex_actions=ex_actions, config=agent_cfg)


def train(cfg: Mapping[str, Any], dataset: Mapping[str, Any], log_every: int = 2000):
    method = cfg['method']
    agent = create_agent(cfg, dataset['observations'][:1, :1], dataset['actions'][:1, :1])
    cache = None
    if method == 'mosdot':
        cache = mosdot_teacher.load_cache(REPO_ROOT / cfg['sdot_cache'].format(seed=cfg['seed']))

    data = {k: dataset[k] for k in BATCH_KEYS}
    num_episodes = data['actions'].shape[0]
    rng = np.random.RandomState(int(cfg['seed']))
    steps, start = int(cfg['steps']), time.time()
    for step in range(steps):
        idx = rng.randint(0, num_episodes, size=int(cfg['batch_size']))
        batch = {k: v[idx] for k, v in data.items()}
        if method == 'imle':
            agent, info = rs_imle.update(agent, batch, step, cfg)
        elif method == 'mosdot':
            agent, info = mosdot_teacher.update(agent, batch, step, cfg, cache)
        else:
            agent, info = agent.update(batch)
        if step % log_every == 0 or step == steps - 1:
            terms = ' '.join(f"{k.split('/')[-1]}={float(v):.4f}" for k, v in sorted(info.items())
                             if k.endswith('_loss'))
            print(f"[{method} seed {cfg['seed']}] step {step:05d} {terms} elapsed={time.time() - start:.0f}s", flush=True)
    return agent


def _module_names(agent) -> Dict[str, str]:
    return {'teacher': f'modules_{agent.teacher_module}', 'student': 'modules_actor_onestep_flow'}


def save_checkpoint(agent, path) -> None:
    arrays = {}
    for role, module in _module_names(agent).items():
        flat = flax.traverse_util.flatten_dict(flax.core.unfreeze(agent.network.params[module]), sep='/')
        arrays.update({f'{role}/{k}': np.asarray(v, dtype=np.float32) for k, v in flat.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_checkpoint(agent, path):
    params = dict(flax.core.unfreeze(agent.network.params))
    with np.load(path, allow_pickle=False) as data:
        for role, module in _module_names(agent).items():
            expected = flax.traverse_util.flatten_dict(flax.core.unfreeze(params[module]), sep='/')
            loaded = {k[len(role) + 1:]: data[k] for k in data.files if k.startswith(role + '/')}
            if loaded.keys() != expected.keys() or any(loaded[k].shape != expected[k].shape for k in expected):
                raise ValueError(f"{path} does not match the {role} network of this agent")
            params[module] = flax.traverse_util.unflatten_dict(
                {k: jax.numpy.asarray(v) for k, v in loaded.items()}, sep='/')
    return agent.replace(network=agent.network.replace(params=params))


def checkpoint_path(root, method: str, seed: int) -> Path:
    return Path(root) / method / f'seed_{seed:03d}.npz'


def samples_path(root, method: str, seed: int) -> Path:
    return Path(root) / f'seed_{seed:03d}' / method / f'noise_partition_samples_{method}.npz'


def write_json(path, obj: Optional[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
