from typing import Dict

import numpy as np

ANGLE_THRESHOLD_DEG = 10.0


def branch_directions(landmarks: np.ndarray, group_ids: np.ndarray):
    n_agents = int(np.max(group_ids)) + 1
    indices = np.stack([np.where(group_ids == i)[0][:2] for i in range(n_agents)]).astype(np.int32)
    points = np.asarray(landmarks)[indices]
    norms = np.linalg.norm(points, axis=-1, keepdims=True)
    return indices, (points / np.maximum(norms, 1e-8)).astype(np.float32)


def label_actions(actions: np.ndarray, directions: np.ndarray,
                  threshold_deg: float = ANGLE_THRESHOLD_DEG) -> Dict[str, np.ndarray]:
    norm = np.linalg.norm(actions, axis=-1)
    unit = actions / np.maximum(norm[..., None], 1e-8)
    angles = np.degrees(np.arccos(np.clip(np.einsum('sna,nca->snc', unit, directions), -1.0, 1.0)))
    nearest = np.argmin(angles, axis=-1).astype(np.int32)
    best = np.min(angles, axis=-1)
    fan = (best > threshold_deg) | (norm < 1e-6)
    return {
        'mode_label': np.where(fan, -1, nearest).astype(np.int32),
        'raw_nearest_label': nearest,
        'angles_deg': angles.astype(np.float32),
        'best_angle_deg': best.astype(np.float32),
        'action_norm': norm.astype(np.float32),
        'fan_mean': fan,
    }
