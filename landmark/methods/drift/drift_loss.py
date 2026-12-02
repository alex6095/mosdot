# Adapted from Drifting (https://github.com/lambertae/drifting), MIT License. See THIRD_PARTY_NOTICES.md.

from functools import partial

import jax
import jax.numpy as jnp


def _cdist(x, y, eps=1e-8):
    xydot = jnp.einsum('bnd,bmd->bnm', x, y)
    xnorms = jnp.einsum('bnd,bnd->bn', x, x)
    ynorms = jnp.einsum('bmd,bmd->bm', y, y)
    sq_dist = xnorms[:, :, None] + ynorms[:, None, :] - 2 * xydot
    return jnp.sqrt(jnp.clip(sq_dist, min=eps))


def _build_affinity(logits, norm_mode):
    if norm_mode == 'xy_softmax':
        affinity_y = jax.nn.softmax(logits, axis=-1)
        affinity_x = jax.nn.softmax(logits, axis=-2)
        return jnp.sqrt(jnp.clip(affinity_y * affinity_x, min=1e-6))
    if norm_mode == 'y_softmax':
        return jax.nn.softmax(logits, axis=-1)
    if norm_mode == 'none':
        return jnp.exp(jnp.clip(logits, min=-60.0, max=0.0))
    raise ValueError(f'Unknown norm_mode: {norm_mode}')


@partial(jax.jit, static_argnames=('R_list', 'norm_mode'))
def drift_loss(gen, fixed_pos, fixed_neg=None,
               weight_gen=None, weight_pos=None, weight_neg=None,
               R_list=(0.02, 0.05, 0.2), norm_mode='xy_softmax'):
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]

    if fixed_neg is None:
        fixed_neg = jnp.zeros_like(gen[:, :0, :])
    C_n = fixed_neg.shape[1]

    if weight_gen is None:
        weight_gen = jnp.ones_like(gen[:, :, 0])
    if weight_pos is None:
        weight_pos = jnp.ones_like(fixed_pos[:, :, 0])
    if weight_neg is None:
        weight_neg = jnp.ones_like(fixed_neg[:, :, 0])

    gen = gen.astype(jnp.float32)
    fixed_pos = fixed_pos.astype(jnp.float32)
    fixed_neg = fixed_neg.astype(jnp.float32)
    weight_gen = weight_gen.astype(jnp.float32)
    weight_pos = weight_pos.astype(jnp.float32)
    weight_neg = weight_neg.astype(jnp.float32)

    old_gen = jax.lax.stop_gradient(gen)
    targets = jnp.concatenate([old_gen, fixed_neg, fixed_pos], axis=1)
    targets_w = jnp.concatenate([weight_gen, weight_neg, weight_pos], axis=1)

    def calculate_scaled_goal_and_factor(old_gen_in, targets_in, targets_w_in):
        info = {}
        dist = _cdist(old_gen_in, targets_in)
        weighted_dist = dist * targets_w_in[:, None, :]
        scale = weighted_dist.mean() / targets_w_in.mean()
        info['scale'] = scale

        scale_inputs = jnp.clip(scale / jnp.sqrt(S), min=1e-3)
        old_gen_scaled = old_gen_in / scale_inputs
        targets_scaled = targets_in / scale_inputs

        dist_normed = dist / jnp.clip(scale, min=1e-3)

        mask_val = 100.0
        diag_mask = jnp.eye(C_g, dtype=jnp.float32)
        block_mask = jnp.pad(diag_mask, ((0, 0), (0, C_n + C_p)))
        block_mask = jnp.expand_dims(block_mask, 0)
        dist_normed = dist_normed + block_mask * mask_val

        force_across_R = jnp.zeros_like(old_gen_scaled)

        for R in R_list:
            logits = -dist_normed / R

            affinity = _build_affinity(logits, norm_mode)
            info[f'affinity_mean_{R}'] = affinity.mean()
            info[f'affinity_row_sum_{R}'] = affinity.sum(axis=-1).mean()
            info[f'affinity_col_sum_{R}'] = affinity.sum(axis=-2).mean()

            affinity = affinity * targets_w_in[:, None, :]

            split_idx = C_g + C_n
            aff_neg = affinity[:, :, :split_idx]
            aff_pos = affinity[:, :, split_idx:]

            sum_pos = jnp.sum(aff_pos, axis=-1, keepdims=True)
            r_coeff_neg = -aff_neg * sum_pos
            sum_neg = jnp.sum(aff_neg, axis=-1, keepdims=True)
            r_coeff_pos = aff_pos * sum_neg

            R_coeff = jnp.concatenate([r_coeff_neg, r_coeff_pos], axis=2)

            total_force_R = jnp.einsum('biy,byx->bix', R_coeff, targets_scaled)
            total_coeffs = R_coeff.sum(axis=-1)
            total_force_R = total_force_R - total_coeffs[..., None] * old_gen_scaled

            f_norm_val = (total_force_R ** 2).mean()
            info[f'loss_{R}'] = f_norm_val

            force_scale = jnp.sqrt(jnp.clip(f_norm_val, min=1e-8))
            force_across_R = force_across_R + total_force_R / force_scale

        goal_scaled = old_gen_scaled + force_across_R
        return goal_scaled, scale_inputs, info

    goal_scaled, scale_inputs, info = jax.lax.stop_gradient(
        calculate_scaled_goal_and_factor(old_gen, targets, targets_w)
    )
    gen_scaled = gen / scale_inputs
    diff = gen_scaled - goal_scaled
    loss = jnp.mean(diff ** 2, axis=(-1, -2))
    info = jax.tree.map(lambda x: x.mean(), info)
    return loss, info
