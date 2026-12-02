import jax
import jax.numpy as jnp

from methods.common.agent import LandmarkAgent
from methods.drift.drift_loss import drift_loss


class DriftTeacherAgent(LandmarkAgent):
    teacher_module = 'actor_drift_teacher'

    @staticmethod
    def teacher_example_inputs(ex_obs, ex_actions, config):
        return ex_obs, ex_actions

    @jax.jit
    def teacher_actions(self, observations, noises):
        return jnp.clip(self.network.select('actor_drift_teacher')(observations, noises), -1, 1)

    def actor_loss(self, batch, grad_params, rng):
        _, gen_rng, distill_rng, _ = jax.random.split(rng, 4)
        obs, actions = batch['observations'][:-1], batch['actions'][:-1]
        T, B, N, D = actions.shape
        G = int(self.config['drift_G'])

        noises = jax.random.normal(gen_rng, (G, T, B, N, D))
        gen = jax.vmap(lambda e: self.network.select('actor_drift_teacher')(obs, e, params=grad_params))(noises)
        gen = gen.transpose(1, 2, 0, 3, 4).reshape(T * B, G, N * D)
        pos = actions.reshape(T * B, 1, N * D)
        drift, _ = drift_loss(
            gen=gen, fixed_pos=pos, fixed_neg=None,
            R_list=tuple(self.config['drift_R_list']),
            norm_mode=self.config['drift_norm_mode'],
        )
        drift = drift.mean()

        noises = jax.random.normal(distill_rng, (*actions.shape[:-1], D))
        distill_loss, q_loss = self.student_losses(obs, noises, grad_params)
        loss = (
            float(self.config['drift_weight']) * drift
            + self.config['alpha'] * distill_loss
            + float(self.config['q_loss_weight']) * q_loss
        )
        return loss, {'actor_loss': loss, 'drift_loss': drift, 'distill_loss': distill_loss, 'q_loss': q_loss}
