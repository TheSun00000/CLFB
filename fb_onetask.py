"""
One-task fine-tuning of a pretrained forward-backward (FB) model. Clean rewrite of fb_continual.py / fb_continual_temp*.py for the
one-task setup only: ONE new reward arrives and the goal is to get better on it without forgetting the other tasks.
Everything that was tried and dropped (stream of tasks, L_FB, atoms alpha, anchors kd_*, whitened / B(s) / random-threshold latents,
critic / reward_critic / actor modes, diagnostics, eval-only mode, quadruped / antmaze / pointmaze) is NOT in this file; the old
scripts stay in the repo for reference.

Two stages, two commands. The pretrained model is `checkpoint=`.

  stage=1  (B stage)  B is re-fitted to the new reward while keeping the old reward family represented.
        python fb_onetask.py stage=1 env_name=walker checkpoint=<pretrained.pickle> tasks=run lr_coef=3
      Loss on F and B (theta_old = the pretrained model, frozen):
          Q loss (implicit reward B(s')^T Sigma^-1 z, Sigma on the batch)  +  ortho_coef * orthonormality of B
          + lam * L_rec  +  mu_b * R^B  +  mu_q * R^Q
        L_rec : mean (rbar - B(s)^T w_fit)^2 over a random minibatch (4096) of the labeled set, w_fit = Sigma_old^-1 z_run FIXED for the stage
        R^B   : closed form, how much of the old reward family the span of the new B loses (z ~ uniform sphere)
        R^Q   : values of the re-encoded old family matched between the old and the new F (z ~ uniform sphere)
      (L_FB is off: F and B only get the Q loss, the orthonormality loss and the three terms above.) Sigma_old for R^B / R^Q is re-estimated at
      every step on the same n_est states as Sigma_theta and A (est_same), no ridge. The actor is trained (TD3) with the same z as the Q loss.
      Writes <model_dir>/fb_stage_1_<task>.pickle (and a copy of the script in the log folder).

  stage=2  (F + actor stage)  B is frozen. F and the actor are the PRETRAINED nets seen through the linear adapter
        W = E[B0 B1^T] Sigma_1^-1 (B0 pretrained, B1 the B of b_checkpoint): pi'(s,z) = pi(s, sqrt(d) normalize(W z)),
        F'(s,a,z) = W^T F(s, a, sqrt(d) normalize(W z)), so that F'^T z = F^T (W z).
        python fb_onetask.py stage=2 env_name=walker checkpoint=<pretrained.pickle> b_checkpoint=<fb_stage_1_run.pickle> tasks=run
      F (Q loss only, reward B1(s')^T Sigma_1^-1 z) and the actor (TD3) are trained on z = the task latent with probability multi_task_frac,
      otherwise z uniform on the sphere. Without b_checkpoint, B1 = B0 (W = I): F and actor only, the pretrained B.
      Writes <model_dir>/fb_multi.pickle.

Flags (key=value, no dashes)
  required     stage=1|2  env_name=walker|cheetah|quadruped  checkpoint=<pretrained pickle>  tasks=<one label>
  stage 2      b_checkpoint=<stage-1 pickle>        (optional, see above)
  steps_per_stage=   updates of the stage (multiple of 1000). default 30000 (stage 1), 200000 (stage 2)
  n_labeled=100000   size of the labeled set of the task
  lam=100 mu_b=300 mu_q=0 ortho_coef=100    stage 1 only (mu_q is kept at 0 by default, to be tried)
  multi_task_frac=0.5                       stage 2 only: probability that z is the task latent
  lr=1e-4 lr_coef=1 b_cosine=1              lr of F and the actor; B (stage 1) at lr_coef * lr, with cosine decay over the stage if b_cosine=1
  num_evals=5                               episodes per task and evaluation
  eval_each_steps=0|5 eval_dense_until=0|50 eval_late_every=20   in chunks of 1000 updates. Stage 1 (default): evaluate only before and after.
                                             Stage 2 (default 5 / 50 / 20): every 5 chunks up to chunk 50, then every 20 chunks
  eval_baseline=1  eval_rollouts=1          evaluate the starting point (step 0); 0 = no rollouts, only reward-reconstruction columns
  bench=final|all                           tasks evaluated: the study list (walker: stand run flip supine jump_any kick_l split flamingo_r) or all
  seed=<int> (default random, in info.txt)  model_dir=<path> (default models/<run folder>)
Fixed (not flags): discount 0.95, batch 1024, tau 0.01, mix_ratio 0.5 (stage 1: a half of the z are B(s) of shuffled states), n_est 4096,
n_big 50000, rec_bs 4096, ridge 0, bc_coef 0, est_same on, fb_objective off, one scan chunk = 1000 updates.

Logs (./logs/<time>_FBcontinual-<env>-<task> for stage 1, FBfinetune-multi-<env>-<task>-nl<n_labeled> for stage 2):
  training_log.csv  per chunk, mean of the training metrics (columns not computed in a stage are NaN)
  eval_log.csv      per evaluation: <label>_fresh_{mean,std,rew_corr,eps} for every evaluated task (z inferred from fresh labels, as in the
                    pretraining script; eps = fraction of the reward energy not explained by B on held-out states), mean_fresh_all,
                    mean_fresh_tasks, and in stage 1 <task>_fit_{rew_corr,eps} (quality of B^T w_fit, the readout of the L_rec).
  info.txt, sigma_log.csv (stage 1: spectrum of Sigma at the end), rewards_and_correlations.png, a copy of this script.
"""
import os
LOCAL = 'nazim' in os.getcwd()
DATASET_FOLDER = '../offline_qd/datasets/d4rl/'
if not LOCAL:
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    DATASET_FOLDER = '../fre_experiments/datasets/'

import csv
import dataclasses
import math
import pickle
import shutil
import sys
import time
from datetime import datetime
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import serialization

from _utils.logs import parse_kwargs, resolve_seed, run_info

# ── Fixed hyper-parameters (they MUST be the ones of the pretraining run, except the ones of the method) ──────────────────────────────
DISCOUNT, BATCH_SIZE, TAU, MIX_RATIO = 0.95, 1024, 0.01, 0.5
HIDDEN_DIM, BACKWARD_HIDDEN_DIM, FEATURE_DIM, Z_DIM = 1024, 526, 512, 50      # (526 sic: same as the pretraining script)
STDDEV, STDDEV_CLIP = 0.2, 0.3
N_EST, N_BIG, REC_BS, EVAL_N, SCAN_LENGTH = 4096, 50_000, 4096, 10_000, 1000
RIDGE = 0.0

TRAIN_METRICS = ["fb_loss", "fb_diag", "fb_offdiag", "q_loss",
                 "orth_loss", "orth_loss_diag", "orth_loss_offdiag", "orth_linf", "orth_l2",
                 "target_M", "M1", "F1", "B", "B_norm", "z_norm", "next_Q", "q_reward",
                 "b_cov_eig_min", "b_cov_eig_max",
                 "actor_loss", "q", "bc_dist",
                 "total_loss", "new_reward_unexplained_fraction_training", "old_rewards_lost_fraction",
                 "old_rewards_value_change", "old_latent_length_ratio"]


# ── Small utilities ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    def __init__(self, filepath, fieldnames):
        self.filepath, self.fieldnames = filepath, fieldnames
        if not os.path.exists(filepath):
            with open(filepath, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict):
        with open(self.filepath, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


def parse_task_list(value):
    """tasks=run  |  tasks=[run]  ->  list of str."""
    items = [t.strip().strip('\'"') for t in str(value).strip().strip('[]()').split(',')]
    return [t for t in items if t]


# ── Pure helpers of the method (jnp only) ────────────────────────────────────────────────────────────────────────────────────────────

def normalize(x, eps=1e-12):
    """torch F.normalize(x, dim=-1)."""
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), eps)


def old_family_matrices(B_new, B_old, sigma_old_inv, ridge):
    """From B_new, B_old evaluated on the same n states of D (rows = states):
       Sigma_theta = B_new^T B_new / n (+ ridge I),  A = B_new^T B_old / n,  T = A Sigma_old^-1,
       M = Sigma_old^-1 - T^T Sigma_theta^-1 T.   Returns (Sigma_theta, T, M)."""
    n, d = B_new.shape
    Sigma_th = B_new.T @ B_new / n + ridge * jnp.eye(d)
    A = B_new.T @ B_old / n
    T = A @ sigma_old_inv
    M = sigma_old_inv - T.T @ jnp.linalg.solve(Sigma_th, T)
    M = 0.5 * (M + M.T)
    return Sigma_th, T, M


def retention_basis_loss(z, M, sigma_old_inv):
    """R^B = mean_z [ z^T M z / z^T Sigma_old^-1 z ]  (z: [batch, d])."""
    num = jnp.einsum('bi,ij,bj->b', z, M, z)
    den = jnp.einsum('bi,ij,bj->b', z, sigma_old_inv, z)
    return jnp.mean(num / den)


def sample_truncated_normal(mu, random_key, std, clip, low=-1.0, high=1.0, eps=1e-6):
    """torch TruncatedNormal.sample(clip): clipped Gaussian noise, output clamped with a straight-through gradient."""
    noise = jnp.clip(jax.random.normal(random_key, mu.shape) * std, -clip, clip)
    x = mu + noise
    clamped = jnp.clip(x, low + eps, high - eps)
    return x + jax.lax.stop_gradient(clamped - x)


def sample_z(random_key, size):
    """Uniform on the sphere of radius sqrt(d)."""
    return math.sqrt(Z_DIM) * normalize(jax.random.normal(random_key, (size, Z_DIM)))


# ── Reward functions (jnp ports of new_utils/benchmark.py). Signature fn(aux, param) -> array of shape aux.shape[:-1] ──────────────────

INF = float('inf')


def _sigmoid(x, value_at_1, sigmoid):
    if sigmoid == 'linear':
        scaled = x * (1.0 - value_at_1)
        return jnp.where(jnp.abs(scaled) < 1, 1.0 - scaled, 0.0)
    if sigmoid == 'gaussian':
        scale = math.sqrt(-2 * math.log(value_at_1))
        return jnp.exp(-0.5 * (x * scale) ** 2)
    raise NotImplementedError(sigmoid)


def tolerance(x, lower, upper, margin, sigmoid='linear', value_at_margin=0.0):
    in_bounds = jnp.logical_and(lower <= x, x <= upper)
    d = jnp.where(x < lower, lower - x, x - upper) / margin
    return jnp.where(in_bounds, 1.0, _sigmoid(d, value_at_margin, sigmoid))


def cheetah_reward(aux, param):          # aux = [horizontal_velocity, angmomentum]
    if param == 'flip':
        return tolerance(aux[..., 1], 5.0, INF, 5.0, 'linear', 0.0)
    velocity = aux[..., 0] * float(np.sign(param))
    bound = float(abs(param))
    return tolerance(velocity, bound, INF, bound, 'linear', 0.0)


def cheetah_new_reward(aux, param):      # aux = [horizontal_velocity, angmomentum, obs(17)], obs[0:8] = position, obs[8:17] = velocity
    o = aux[..., 2:19]
    if param == 'jump':           # upward velocity >= 3
        return tolerance(o[..., 9], 3.0, INF, 3.0)
    if param == 'kick_b':         # back thigh swinging forward >= 20 rad/s
        return tolerance(o[..., 11], 20.0, INF, 20.0)
    if param == 'spread':         # the two thighs far apart: |bthigh - fthigh| >= 1.2 rad
        return tolerance(jnp.abs(o[..., 2] - o[..., 5]), 1.2, INF, 0.8)
    raise NotImplementedError(param)


def walker_reward(aux, param):           # aux = [horizontal_velocity, torso_upright, torso_height, angmomentum, obs(24)]
    _STAND_HEIGHT = 1.2
    torso_upright, torso_height = aux[..., 1], aux[..., 2]
    standing = tolerance(torso_height, _STAND_HEIGHT, INF, _STAND_HEIGHT / 2, 'gaussian', 0.1)
    upright = (1 + torso_upright) / 2
    stand_reward = (3 * standing + upright) / 4
    if param == 'flip':
        move_reward = tolerance(aux[..., 3], 5.0, INF, 5.0, 'linear', 0.5)
    elif param == 0:   # standing: ignore `move_reward`
        move_reward = jnp.ones_like(stand_reward)
    else:
        move_reward = tolerance(aux[..., 0], float(param), INF, param / 2, 'linear', 0.5)
    return stand_reward * (5 * move_reward + 1) / 6


def _body_angle(o, i):
    return jnp.arctan2(o[..., 2 * i + 1], o[..., 2 * i])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def walker_new_reward(aux, param):
    """Walker tasks defined on the 24-d OBSERVATION (aux[..., 4:28]): obs[0:14] = (cos, sin) of the absolute angle of 7 bodies (torso, r.thigh,
    r.leg, r.foot, l.thigh, l.leg, l.foot), obs[14] = torso height, obs[15:24] = velocities (z, x, torso angular, then the 6 joint velocities)."""
    o = aux[..., 4:28]
    d = math.pi / 180
    if param == 'spin_back':      # torso angular velocity <= -8 rad/s
        return tolerance(-o[..., 17], 8.0, INF, 8.0)
    if param == 'kick_r':         # right hip velocity >= 20 rad/s
        return tolerance(o[..., 18], 20.0, INF, 20.0)
    if param == 'lean_a':         # torso tilted by 25..50 deg to one side
        return tolerance(-_body_angle(o, 0), 25 * d, 50 * d, 25 * d)
    if param == 'jump':           # upward velocity >= 3, not lying down
        return tolerance(o[..., 15], 3.0, INF, 3.0) * (1 + o[..., 0]) / 2
    if param == 'knees_bent':     # both knees bent >= 60 deg
        return (tolerance(jnp.abs(_wrap(_body_angle(o, 2) - _body_angle(o, 1))), 60 * d, INF, 40 * d)
                * tolerance(jnp.abs(_wrap(_body_angle(o, 5) - _body_angle(o, 4))), 60 * d, INF, 40 * d))
    if param == 'split':          # legs apart: |angle(r.thigh) - angle(l.thigh)| >= 60 deg
        return tolerance(jnp.abs(_wrap(_body_angle(o, 1) - _body_angle(o, 4))), 60 * d, INF, 40 * d)
    if param == 'kick_l':         # left hip velocity >= 20 rad/s
        return tolerance(o[..., 21], 20.0, INF, 20.0)
    if param == 'jump_any':       # upward velocity >= 3, any posture
        return tolerance(o[..., 15], 3.0, INF, 3.0)
    if param == 'supine':         # torso lying horizontal on one side (sin of the torso angle <= -0.8)
        return tolerance(-o[..., 1], 0.8, INF, 0.4)
    if param == 'flamingo_r':     # right foot >= 0.35 above the ground, left foot on the ground (hip 0.3, thigh 0.45, leg 0.5)
        hip_y = o[..., 14] - 0.3 * o[..., 0]
        ank_r = hip_y - 0.45 * o[..., 2] - 0.5 * o[..., 4]
        ank_l = hip_y - 0.45 * o[..., 8] - 0.5 * o[..., 10]
        return tolerance(ank_r, 0.35, INF, 0.25) * tolerance(ank_l, -INF, 0.12, 0.12)
    raise NotImplementedError(param)


BENCHMARKS = {
    'cheetah': [(cheetah_reward, 'vel10Back', -10), (cheetah_reward, 'vel2Back', -2), (cheetah_reward, 'vel2', 2),
                (cheetah_reward, 'vel10', 10), (cheetah_reward, 'flip', 'flip'),
                (cheetah_new_reward, 'jump', 'jump'), (cheetah_new_reward, 'kick_b', 'kick_b'), (cheetah_new_reward, 'spread', 'spread')],
    'walker': [(walker_reward, 'stand', 0), (walker_reward, 'walk', 2), (walker_reward, 'vel8', 8), (walker_reward, 'run', 10),
               (walker_reward, 'flip', 'flip')]
              + [(walker_new_reward, n, n) for n in ('spin_back', 'kick_r', 'lean_a', 'jump', 'knees_bent', 'split', 'kick_l',
                                                     'jump_any', 'supine', 'flamingo_r')],
}
FINAL_LISTS = {'walker': ['stand', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r'],
               'cheetah': ['vel10Back', 'vel10', 'flip', 'jump', 'kick_b', 'spread'],
               'quadruped': ['stand', 'walk', 'side_l', 'on_side', 'high', 'up_vel']}   # provisional (2026-12-16, tools/quadruped_design.py), to confirm with the user


# ── Offline data ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

class OfflineReplayBuffer(flax.struct.PyTreeNode):
    obs: jnp.ndarray
    actions: jnp.ndarray
    aux: jnp.ndarray
    valid_idx: jnp.ndarray
    size: int = flax.struct.field(pytree_node=False)

    @classmethod
    def init(cls, observations, actions, trajectory_len, aux):
        n_total = (len(observations) // trajectory_len) * trajectory_len
        idx = np.arange(n_total)
        valid_idx = idx[(idx % trajectory_len) != trajectory_len - 1]      # (i, i+1) is a transition iff i is not the last state of its trajectory
        return cls(obs=jnp.asarray(observations[:n_total], dtype=jnp.float32), actions=jnp.asarray(actions[:n_total], dtype=jnp.float32),
                   aux=jnp.asarray(aux[:n_total], dtype=jnp.float32), valid_idx=jnp.asarray(valid_idx, dtype=jnp.int32), size=len(valid_idx))

    def sample_indices(self, random_key, sample_size):
        return self.valid_idx[jax.random.randint(random_key, shape=(sample_size,), minval=0, maxval=self.size)]

    def sample(self, random_key, sample_size):
        """(obs, actions, next_obs, aux)."""
        i = self.sample_indices(random_key, sample_size)
        return self.obs[i], self.actions[i], self.obs[i + 1], self.aux[i]


def quadruped_reward(aux, param):        # aux = [torso_velocity(3), torso_upright, com_height, obs(78)] (built-ins as in fb_pretrain.py)
    up = tolerance(aux[..., 3], 1.0, INF, 2.0, 'linear', 0.0)
    if param == 'stand':
        return up
    if param == 'walk':
        return up * tolerance(aux[..., 0], 0.5, INF, 0.5, 'linear', 0.5)
    if param == 'run':
        return up * tolerance(aux[..., 0], 5.0, INF, 5.0, 'linear', 0.5)
    if param == 'jump':
        return up * tolerance(aux[..., 4], 1.0, INF, 1.0, 'linear', 0.5)
    # study tasks (tools/quadruped_design.py, 2026-12-16: |corr| <= 0.43 among the six of the study list; thresholds from dataset percentiles)
    if param == 'walk_back':      # upright, backward speed >= 0.5
        return up * tolerance(-aux[..., 0], 0.5, INF, 0.5, 'linear', 0.5)
    if param == 'side_l':         # upright, sideways speed >= 0.5
        return up * tolerance(aux[..., 1], 0.5, INF, 0.5, 'linear', 0.5)
    if param == 'on_side':        # torso on its side: |upright| <= 0.2
        return tolerance(jnp.abs(aux[..., 3]), -INF, 0.2, 0.4)
    if param == 'high':           # centre of mass >= 1.067 (90th percentile of the data; median 0.753)
        return tolerance(aux[..., 4], 1.067, INF, 0.314)
    if param == 'up_vel':         # upward torso speed >= 1
        return tolerance(aux[..., 2], 1.0, INF, 1.0)
    raise NotImplementedError(param)


BENCHMARKS['quadruped'] = [(quadruped_reward, n, n) for n in ('stand', 'walk', 'run', 'jump', 'walk_back', 'side_l', 'on_side', 'high', 'up_vel')]


def _state_aligned(phys):
    """walker / cheetah: the physics aux files describe the NEXT state (phys[:, t] goes with obs[:, t + 1], checked 2026-12-16 with
    tools/check_alignment.py). Shift them so that aux[t] describes obs[t]; obs[:, 0] has no record and takes phys[:, 0] (1 state in 1000)."""
    return np.concatenate((phys[:, :1], phys[:, :-1]), axis=1)


def load_dataset(env_name):
    """Returns (observations, actions, aux, trajectory_len, state_dim, action_dim); aux[i] describes obs[i] in every env, and
    (obs[i], actions[i], obs[i + 1]) is a transition. Walker aux = [vel, upright, height, angmom, obs(24)]."""
    if env_name == 'cheetah':
        state_dim, action_dim = 17, 6
        dataset = np.load(f'{DATASET_FOLDER}/cheetah_rnd.npy', allow_pickle=True).item()
        phys = np.concatenate((np.load(f'{DATASET_FOLDER}/aux_cheetah.npy').reshape(10000, 1000, 1),
                               np.load(f'{DATASET_FOLDER}/angmomentum_aux_cheetah.npy').reshape(10000, 1000, 1)), axis=-1)
        aux = np.concatenate((_state_aligned(phys), np.asarray(dataset['observations']).reshape(10000, 1000, 17)), axis=-1)
    elif env_name == 'quadruped':           # 10000 trajectories of 1001 states
        state_dim, action_dim = 78, 12
        dataset = np.load(f'{DATASET_FOLDER}/quadruped_rnd_without_physics.npy', allow_pickle=True).item()
        o = np.asarray(dataset['observations']).reshape(-1, state_dim)
        aux = np.concatenate((np.asarray(np.load(f'{DATASET_FOLDER}/aux_quadruped.npy', allow_pickle=True)).reshape(o.shape[0], -1), o),
                             axis=-1).astype(np.float32)        # aux_quadruped[t] already describes obs[t]
        # ExORL layout: actions[:, 0] = 0 and actions[:, t] led to obs[:, t]; the action of the transition obs[t] -> obs[t+1] is actions[:, t+1]
        a = np.asarray(dataset['actions']).reshape(-1, 1001, action_dim)
        assert np.all(a[:, 0] == 0), 'quadruped: expected actions[:, 0] = 0 (ExORL layout)'
        actions = np.concatenate((a[:, 1:], np.zeros_like(a[:, :1])), axis=1).reshape(-1, action_dim)   # last one unused (not a transition)
        return o, actions, aux, 1001, state_dim, action_dim
    else:
        state_dim, action_dim = 24, 6
        dataset = np.load(f'{DATASET_FOLDER}/walker_rnd.npy', allow_pickle=True).item()
        phys = np.concatenate((np.load(f'{DATASET_FOLDER}/aux_walker.npy').reshape(10000, 1000, 3),
                               np.load(f'{DATASET_FOLDER}/angmomentum_aux_walker.npy').reshape(10000, 1000, 1)), axis=-1)
        aux = np.concatenate((_state_aligned(phys), np.asarray(dataset['observations']).reshape(10000, 1000, 24)), axis=-1).astype(np.float32)
    obs = np.asarray(dataset['observations']).reshape(-1, state_dim)
    actions = np.asarray(dataset['actions']).reshape(-1, action_dim)
    return obs, actions, np.asarray(aux).reshape(obs.shape[0], -1), 1000, state_dim, action_dim


# ── Networks (identical to the pretraining script; parameter names must not change: checkpoints are pickles of these trees) ──────────

class TorchDense(nn.Module):
    """nn.Dense with torch's default nn.Linear init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for W and b."""
    features: int

    @nn.compact
    def __call__(self, x):
        fan_in = x.shape[-1]
        bound = 1.0 / math.sqrt(fan_in)
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(key, shape, dtype, -bound, bound)
        kernel = self.param('kernel', init, (fan_in, self.features))
        bias = self.param('bias', init, (self.features,))
        return x @ kernel + bias


class NTanh(nn.Module):
    """torch 'ntanh': LayerNorm followed by Tanh."""
    @nn.compact
    def __call__(self, x):
        return jnp.tanh(nn.LayerNorm(epsilon=1e-5)(x))


def adapt(module, z):
    """Stage 2 adapter: z -> sqrt(d) normalize(W z), W = frozen parameter 'adapter_W' (identity until set). Returns (z', W)."""
    W = jax.lax.stop_gradient(module.param('adapter_W', lambda key, shape: jnp.eye(shape[0]), (Z_DIM, Z_DIM)))
    return math.sqrt(Z_DIM) * normalize(z @ W.T), W


class ForwardMap(nn.Module):
    """torch ForwardMap (preprocess=True). Returns (F1, F2). adapter: F'(s,a,z) = W^T F(s, a, sqrt(d) normalize(W z)).
    NOTE: flax names the submodules (TorchDense_0, ...) in CONSTRUCTION order, so the layers below are built one statement at a time, in the
    order of the pretraining script: do not nest them in one expression, the parameter names of the checkpoints would change."""
    adapter: bool = False

    @nn.compact
    def __call__(self, obs, z, action):
        if self.adapter:
            z, W = adapt(self, z)
        oa = TorchDense(HIDDEN_DIM)(jnp.concatenate([obs, action], axis=-1))
        oa = NTanh()(oa)
        oa = nn.relu(TorchDense(FEATURE_DIM)(oa))
        oz = TorchDense(HIDDEN_DIM)(jnp.concatenate([obs, z], axis=-1))
        oz = NTanh()(oz)
        oz = nn.relu(TorchDense(FEATURE_DIM)(oz))
        h = jnp.concatenate([oa, oz], axis=-1)

        def head(h):
            x = nn.relu(TorchDense(HIDDEN_DIM)(h))
            return TorchDense(Z_DIM)(x)

        F1, F2 = head(h), head(h)
        if self.adapter:       # Q = F'^T z = F^T (W z): the output goes back to the coordinates of the new B
            return F1 @ W, F2 @ W
        return F1, F2


class BackwardMap(nn.Module):
    """torch BackwardMap: mlp(obs, hidden, 'ntanh', hidden, 'relu', z_dim), then sqrt(z_dim) * normalize."""
    @nn.compact
    def __call__(self, obs):
        x = NTanh()(TorchDense(BACKWARD_HIDDEN_DIM)(obs))
        x = nn.relu(TorchDense(BACKWARD_HIDDEN_DIM)(x))
        return math.sqrt(Z_DIM) * normalize(TorchDense(Z_DIM)(x))


class Actor(nn.Module):
    """torch Actor (preprocess=True): mean action tanh(policy(h)). adapter: pi'(s,z) = pi(s, sqrt(d) normalize(W z)). Same construction-order note as ForwardMap."""
    action_dim: int
    adapter: bool = False

    @nn.compact
    def __call__(self, obs, z):
        if self.adapter:
            z, _ = adapt(self, z)
        o = NTanh()(TorchDense(HIDDEN_DIM)(obs))
        o = nn.relu(TorchDense(FEATURE_DIM)(o))
        oz = NTanh()(TorchDense(HIDDEN_DIM)(jnp.concatenate([obs, z], axis=-1)))
        oz = nn.relu(TorchDense(FEATURE_DIM)(oz))
        h = jnp.concatenate([o, oz], axis=-1)
        h = nn.relu(TorchDense(HIDDEN_DIM)(h))
        return jnp.tanh(TorchDense(self.action_dim)(h))


# ── Agent ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

class TrainingState(flax.struct.PyTreeNode):
    fb_params: Any             # {'forward': ..., 'backward': ...}
    fb_target_params: Any
    actor_params: Any
    fb_optimizer_state: optax.OptState
    actor_optimizer_state: optax.OptState
    random_key: jnp.ndarray
    steps: jnp.ndarray


class StageData(flax.struct.PyTreeNode):
    """Everything frozen during a stage."""
    old_params: Any                # stage 1: theta_old = {'forward', 'backward'} (the pretrained model); stage 2: unused
    sigma_old_inv: jnp.ndarray     # [d, d] Sigma_old^-1 on n_big states
    lab_obs: jnp.ndarray           # [n_labeled, obs_dim]
    lab_r: jnp.ndarray             # [n_labeled] reward normalized to unit second moment
    w_fit: jnp.ndarray             # [d] Sigma_old^-1 z_run: fixed readout of the L_rec (stage 1)
    z_task: jnp.ndarray            # [d] sqrt(d) normalize(E[rbar B]): the latent of the task (stage 2)


@dataclasses.dataclass(frozen=True)
class Method:
    """The hyper-parameters of the method (the flags)."""
    stage: int
    lam: float = 100.0
    mu_b: float = 300.0
    mu_q: float = 0.0
    ortho_coef: float = 100.0
    multi_task_frac: float = 0.5
    lr: float = 1e-4
    lr_coef: float = 1.0
    b_decay_steps: int = 0         # > 0: cosine decay of the lr of B over this many updates (stage 1, b_cosine=1)


class Agent:
    def __init__(self, method: Method, obs_dim, action_dim):
        self.m, self.obs_dim, self.action_dim = method, obs_dim, action_dim
        adapter = method.stage == 2
        self.forward_net = ForwardMap(adapter)
        self.backward_net = BackwardMap()
        self.actor_net = Actor(action_dim, adapter)
        if method.stage == 1:       # F at lr, B at lr_coef * lr (same as the two torch param groups)
            b_lr = method.lr * method.lr_coef
            if method.b_decay_steps > 0:
                b_lr = optax.cosine_decay_schedule(b_lr, method.b_decay_steps)
            self.fb_optimizer = optax.multi_transform(
                {'forward': optax.adam(method.lr), 'backward': optax.adam(b_lr)},
                lambda params: {k: jax.tree_util.tree_map(lambda _: k, v) for k, v in params.items()})
        else:                       # B is frozen: only F is optimised (the optimiser state is that of the forward params)
            self.fb_optimizer = optax.adam(method.lr)
        self.actor_optimizer = optax.adam(method.lr)

    def init(self, random_key):
        random_key, kf, kb, ka = jax.random.split(random_key, 4)
        obs, action, z = jnp.zeros((1, self.obs_dim)), jnp.zeros((1, self.action_dim)), jnp.zeros((1, Z_DIM))
        fb_params = {'forward': self.forward_net.init(kf, obs, z, action)['params'], 'backward': self.backward_net.init(kb, obs)['params']}
        actor_params = self.actor_net.init(ka, obs, z)['params']
        return self.make_state(fb_params, actor_params, random_key)

    def make_state(self, fb_params, actor_params, random_key):
        """Fresh Adam states, target network = copy of the params."""
        opt_params = fb_params if self.m.stage == 1 else fb_params['forward']
        return TrainingState(fb_params=fb_params, fb_target_params=jax.tree_util.tree_map(jnp.copy, fb_params), actor_params=actor_params,
                             fb_optimizer_state=self.fb_optimizer.init(opt_params), actor_optimizer_state=self.actor_optimizer.init(actor_params),
                             random_key=random_key, steps=jnp.zeros((), dtype=jnp.int32))

    @partial(jax.jit, static_argnames=("self",))
    def act(self, actor_params, obs, z):
        """Deterministic action. Works on batches of (obs, z)."""
        return self.actor_net.apply({'params': actor_params}, obs, z)

    def _actor_step(self, ts, fb_params, obs, z, k_act):
        """TD3-like actor update with the freshly updated F: maximise min_head F(s, pi(s,z)+noise, z)^T z."""
        def loss_fn(actor_params):
            mu = self.actor_net.apply({'params': actor_params}, obs, z)
            a = sample_truncated_normal(mu, k_act, STDDEV, STDDEV_CLIP)
            F1, F2 = self.forward_net.apply({'params': fb_params['forward']}, obs, z, a)
            Q = jnp.minimum((F1 * z).sum(-1), (F2 * z).sum(-1))
            return -Q.mean(), Q.mean()
        (loss, q), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.actor_params)
        updates, actor_optimizer_state = self.actor_optimizer.update(grads, ts.actor_optimizer_state, ts.actor_params)
        return optax.apply_updates(ts.actor_params, updates), actor_optimizer_state, {'actor_loss': loss, 'q': q}

    def _finish(self, ts, fb_params, actor_params, fb_optimizer_state, actor_optimizer_state, random_key):
        fb_target_params = jax.tree_util.tree_map(lambda p, t: TAU * p + (1 - TAU) * t, fb_params, ts.fb_target_params)
        return ts.replace(fb_params=fb_params, fb_target_params=fb_target_params, actor_params=actor_params,
                          fb_optimizer_state=fb_optimizer_state, actor_optimizer_state=actor_optimizer_state,
                          random_key=random_key, steps=ts.steps + 1)

    # ── stage 1: F and B ─────────────────────────────────────────────────────────

    def _update_stage1(self, ts, replay_buffer, sd):
        m, bs, d = self.m, BATCH_SIZE, Z_DIM
        random_key, k_batch, k_z, k_perm, k_mix, k_next, k_act, k_est, k_ret = jax.random.split(ts.random_key, 9)
        obs, action, next_obs, _ = replay_buffer.sample(k_batch, bs)
        metrics = {k: jnp.full((), jnp.nan, dtype=jnp.float32) for k in TRAIN_METRICS}
        obs_est = replay_buffer.obs[replay_buffer.sample_indices(k_est, N_EST)]      # states of D to estimate Sigma_theta and A_theta

        # z of the Q loss, of the bootstrap and of the actor: uniform on the sphere, a MIX_RATIO of them replaced by B(s) of shuffled states
        z = sample_z(k_z, bs)
        mix_z = jax.lax.stop_gradient(self.backward_net.apply({'params': ts.fb_params['backward']}, obs[jax.random.permutation(k_perm, bs)]))
        z = jnp.where(jax.random.uniform(k_mix, (bs, 1)) < MIX_RATIO, mix_z, z)
        z_ret = jax.lax.stop_gradient(sample_z(k_ret, bs))          # z ~ nu (uniform sphere) of R^B and R^Q

        next_mu = self.actor_net.apply({'params': ts.actor_params}, next_obs, z)
        next_action = jax.lax.stop_gradient(sample_truncated_normal(next_mu, k_next, STDDEV, STDDEV_CLIP))
        tF1, tF2 = self.forward_net.apply({'params': ts.fb_target_params['forward']}, next_obs, z, next_action)
        next_Q = jax.lax.stop_gradient(jnp.minimum((tF1 * z).sum(-1), (tF2 * z).sum(-1)))
        off_diag = 1.0 - jnp.eye(bs)
        n_off = off_diag.sum()

        def loss_fn(fb_params):
            F1, F2 = self.forward_net.apply({'params': fb_params['forward']}, obs, z, action)
            B = self.backward_net.apply({'params': fb_params['backward']}, next_obs)
            # Q loss with the implicit reward B(s')^T Sigma^-1 z (Sigma on the batch)
            B_sg = jax.lax.stop_gradient(B)
            implicit_reward = ((B_sg @ jnp.linalg.inv(B_sg.T @ B_sg / bs)) * z).sum(-1)
            target_Q = jax.lax.stop_gradient(implicit_reward + DISCOUNT * next_Q)
            q_loss = jnp.mean(((F1 * z).sum(-1) - target_Q) ** 2) + jnp.mean(((F2 * z).sum(-1) - target_Q) ** 2)
            total = q_loss
            mt = {'q_loss': q_loss, 'next_Q': next_Q.mean(), 'q_reward': implicit_reward.mean()}

            if m.ortho_coef > 0:      # orthonormality of B
                Cov = B @ B.T
                o_diag = -2 * jnp.diag(Cov).mean()
                o_off = ((Cov ** 2) * off_diag).sum() / n_off
                total = total + m.ortho_coef * (o_off + o_diag)
                mt.update({'orth_loss': o_off + o_diag, 'orth_loss_diag': o_diag, 'orth_loss_offdiag': o_off})

            if m.lam > 0:             # L_rec on a random minibatch of the labeled set, fixed readout w_fit
                idx = jax.random.randint(jax.random.fold_in(random_key, 7), (REC_BS,), 0, sd.lab_obs.shape[0])
                B_lab = self.backward_net.apply({'params': fb_params['backward']}, sd.lab_obs[idx])
                l_rec = jnp.mean((sd.lab_r[idx] - B_lab @ sd.w_fit) ** 2)
                total = total + m.lam * l_rec
                mt['new_reward_unexplained_fraction_training'] = l_rec

            if m.mu_b > 0 or m.mu_q > 0:   # old-family matrices; Sigma_old on the SAME n_est states as Sigma_theta and A (T = I, M = 0 at theta_old)
                B_new_est = self.backward_net.apply({'params': fb_params['backward']}, obs_est)
                B_old_est = jax.lax.stop_gradient(self.backward_net.apply({'params': sd.old_params['backward']}, obs_est))
                sig_inv = jnp.linalg.inv(B_old_est.T @ B_old_est / N_EST + RIDGE * jnp.eye(d))
                _, T, M = old_family_matrices(B_new_est, B_old_est, sig_inv, RIDGE)
                if m.mu_b > 0:        # R^B (closed form, differentiated through A_theta and Sigma_theta)
                    r_b = retention_basis_loss(z_ret, M, sig_inv)
                    total = total + m.mu_b * r_b
                    mt['old_rewards_lost_fraction'] = r_b
                if m.mu_q > 0:        # R^Q: values of the re-encoded old family matched head by head, z' = sg(T z)
                    z_new = jax.lax.stop_gradient(z_ret @ T.T)
                    z_new_bar = math.sqrt(d) * normalize(z_new)
                    nF1, nF2 = self.forward_net.apply({'params': fb_params['forward']}, obs, z_new_bar, action)
                    oF1, oF2 = jax.lax.stop_gradient(self.forward_net.apply({'params': sd.old_params['forward']}, obs, z_ret, action))
                    r_q = 0.5 * (jnp.mean(((nF1 * z_new).sum(-1) - (oF1 * z_ret).sum(-1)) ** 2)
                                 + jnp.mean(((nF2 * z_new).sum(-1) - (oF2 * z_ret).sum(-1)) ** 2))
                    total = total + m.mu_q * r_q
                    mt.update({'old_rewards_value_change': r_q,
                               'old_latent_length_ratio': jnp.mean(jnp.linalg.norm(z_new, axis=-1) / jnp.linalg.norm(z_ret, axis=-1))})

            eye_diff = B_sg.T @ B_sg / bs - jnp.eye(d)
            eigs = jnp.linalg.eigvalsh(B_sg.T @ B_sg / bs)
            mt.update({'F1': F1.mean(), 'B': B_sg.mean(), 'B_norm': jnp.linalg.norm(B_sg, axis=-1).mean(), 'z_norm': jnp.linalg.norm(z, axis=-1).mean(),
                       'orth_linf': jnp.max(jnp.abs(eye_diff)), 'orth_l2': jnp.linalg.norm(eye_diff) / math.sqrt(d),
                       'b_cov_eig_min': eigs[0], 'b_cov_eig_max': eigs[-1], 'total_loss': total})
            return total, mt

        (_, mt), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.fb_params)
        updates, fb_optimizer_state = self.fb_optimizer.update(grads, ts.fb_optimizer_state, ts.fb_params)
        fb_params = optax.apply_updates(ts.fb_params, updates)
        actor_params, actor_optimizer_state, am = self._actor_step(ts, fb_params, obs, z, k_act)
        metrics.update(mt)
        metrics.update(am)
        return self._finish(ts, fb_params, actor_params, fb_optimizer_state, actor_optimizer_state, random_key), metrics

    # ── stage 2: F and actor, B frozen ───────────────────────────────────────────

    def _update_stage2(self, ts, replay_buffer, sd):
        m, bs, d = self.m, BATCH_SIZE, Z_DIM
        random_key, k_batch, k_next, k_act, k_r, k_u = jax.random.split(ts.random_key, 6)
        obs, action, next_obs, _ = replay_buffer.sample(k_batch, bs)
        metrics = {k: jnp.full((), jnp.nan, dtype=jnp.float32) for k in TRAIN_METRICS}

        # z = the task latent with probability multi_task_frac, otherwise uniform on the sphere
        z = jax.lax.stop_gradient(jnp.where(jax.random.uniform(k_u, (bs, 1)) < m.multi_task_frac, sd.z_task[None, :], sample_z(k_r, bs)))
        B_next = self.backward_net.apply({'params': ts.fb_params['backward']}, next_obs)
        reward = jax.lax.stop_gradient(((B_next @ sd.sigma_old_inv) * z).sum(-1))       # B(s')^T Sigma^-1 z
        next_mu = self.actor_net.apply({'params': ts.actor_params}, next_obs, z)
        next_action = jax.lax.stop_gradient(sample_truncated_normal(next_mu, k_next, STDDEV, STDDEV_CLIP))
        tF1, tF2 = self.forward_net.apply({'params': ts.fb_target_params['forward']}, next_obs, z, next_action)
        next_Q = jax.lax.stop_gradient(jnp.minimum((tF1 * z).sum(-1), (tF2 * z).sum(-1)))
        target_Q = jax.lax.stop_gradient(reward + DISCOUNT * next_Q)

        def q_loss_fn(f_params):
            F1, F2 = self.forward_net.apply({'params': f_params}, obs, z, action)
            return jnp.mean(((F1 * z).sum(-1) - target_Q) ** 2) + jnp.mean(((F2 * z).sum(-1) - target_Q) ** 2)

        q_loss, grads = jax.value_and_grad(q_loss_fn)(ts.fb_params['forward'])
        updates, fb_optimizer_state = self.fb_optimizer.update(grads, ts.fb_optimizer_state, ts.fb_params['forward'])
        fb_params = {'forward': optax.apply_updates(ts.fb_params['forward'], updates), 'backward': ts.fb_params['backward']}
        actor_params, actor_optimizer_state, am = self._actor_step(ts, fb_params, obs, z, k_act)
        metrics.update({'q_loss': q_loss, 'next_Q': next_Q.mean(), 'q_reward': reward.mean(), 'total_loss': q_loss})
        metrics.update(am)
        return self._finish(ts, fb_params, actor_params, fb_optimizer_state, actor_optimizer_state, random_key), metrics

    @partial(jax.jit, static_argnames=("self",))
    def update(self, ts, replay_buffer, sd):
        return self._update_stage1(ts, replay_buffer, sd) if self.m.stage == 1 else self._update_stage2(ts, replay_buffer, sd)


# ── Main ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def main():
    plt.switch_backend('Agg')          # script run: no display (the notebook imports this module and keeps its own backend)
    kwargs = parse_kwargs(sys.argv[1:])
    print(kwargs)
    print(jax.devices())
    for k in ('stage', 'env_name', 'checkpoint', 'tasks'):
        assert k in kwargs, f"{k}= is required"
    STAGE = int(kwargs['stage'])
    assert STAGE in (1, 2), "stage= must be 1 or 2"
    ENV_NAME = str(kwargs['env_name'])
    assert ENV_NAME in BENCHMARKS, f"env_name= must be one of {list(BENCHMARKS)}"
    CHECKPOINT = str(kwargs['checkpoint'])
    TASKS = parse_task_list(kwargs['tasks'])
    assert len(TASKS) == 1, f"tasks= must contain exactly one task (one-task setup), got {TASKS}"
    TASK = TASKS[0]
    B_CHECKPOINT = str(kwargs['b_checkpoint']) if 'b_checkpoint' in kwargs else None
    assert STAGE == 2 or B_CHECKPOINT is None, "b_checkpoint= is for stage=2"
    SEED = resolve_seed(kwargs)

    STEPS = int(kwargs['steps_per_stage']) if 'steps_per_stage' in kwargs else (30_000 if STAGE == 1 else 200_000)
    assert STEPS % SCAN_LENGTH == 0, "steps_per_stage must be a multiple of 1000"
    CHUNKS = STEPS // SCAN_LENGTH
    N_LABELED = int(kwargs['n_labeled']) if 'n_labeled' in kwargs else 100_000
    NUM_EVALS = int(kwargs['num_evals']) if 'num_evals' in kwargs else 5
    EVAL_EACH = int(kwargs['eval_each_steps']) if 'eval_each_steps' in kwargs else (0 if STAGE == 1 else 5)
    EVAL_DENSE_UNTIL = int(kwargs['eval_dense_until']) if 'eval_dense_until' in kwargs else (0 if STAGE == 1 else 50)
    EVAL_LATE_EVERY = int(kwargs['eval_late_every']) if 'eval_late_every' in kwargs else 20
    EVAL_BASELINE = bool(int(kwargs.get('eval_baseline', 1)))
    EVAL_ROLLOUTS = bool(int(kwargs.get('eval_rollouts', 1)))
    BENCH = str(kwargs.get('bench', 'final'))
    assert BENCH in ('final', 'all'), "bench= must be final or all"

    method = Method(stage=STAGE)
    for key, typ in (('lam', float), ('mu_b', float), ('mu_q', float), ('ortho_coef', float), ('multi_task_frac', float), ('lr', float), ('lr_coef', float)):
        if key in kwargs:
            method = dataclasses.replace(method, **{key: typ(kwargs[key])})
    if STAGE == 1 and bool(int(kwargs.get('b_cosine', 1))):
        method = dataclasses.replace(method, b_decay_steps=STEPS)

    # ── Logging ───────────────────────────────────────────────────────────────
    base_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + '_' + (
        f'FBcontinual-{ENV_NAME}-{TASK}' if STAGE == 1 else f'FBfinetune-multi-{ENV_NAME}-{TASK}-nl{N_LABELED}')
    suffix = 0
    while True:
        name = base_name if suffix == 0 else f"{base_name}_{suffix}"
        LOGS_FOLDER = f"./logs/{name}"
        try:
            os.makedirs(LOGS_FOLDER)      # atomic: fails if it already exists
            break
        except FileExistsError:
            suffix += 1
    MODEL_DIR = str(kwargs['model_dir']) if 'model_dir' in kwargs else f"./models/{name}"
    os.makedirs(MODEL_DIR, exist_ok=True)
    print('LOGS_FOLDER      :', LOGS_FOLDER)
    print('MODEL_SAVE_FOLDER:', MODEL_DIR)
    shutil.copy(os.path.abspath(__file__), os.path.join(LOGS_FOLDER, os.path.basename(__file__)))
    with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
        file.write(str(kwargs) + '\n' + run_info() + str(method) + '\n')

    # ── Data and tasks ────────────────────────────────────────────────────────
    from dm_control import suite
    obs_np, act_np, aux_np, traj_len, STATE_DIM, ACTION_DIM = load_dataset(ENV_NAME)
    replay_buffer = OfflineReplayBuffer.init(obs_np, act_np, traj_len, aux_np)
    print('transitions available for training:', replay_buffer.size)
    del obs_np, act_np, aux_np

    benchmarks = BENCHMARKS[ENV_NAME]
    if BENCH == 'final':
        benchmarks = [b for lab in FINAL_LISTS[ENV_NAME] for b in benchmarks if b[1] == lab]
    LABELS = [label for _, label, _ in benchmarks]
    assert TASK in LABELS, f"unknown task '{TASK}' for env {ENV_NAME} with bench={BENCH}; available: {LABELS}"
    TASK_IDX = LABELS.index(TASK)
    N_BENCH = len(benchmarks)
    print('task:', TASK, '| evaluated:', LABELS)

    EVAL_FIELDS = (["stage", "step", "tag", "mean_fresh_all", "mean_fresh_tasks"]
                   + [f"{label}_fresh_{s}" for label in LABELS for s in ("mean", "std", "rew_corr", "eps")]
                   + [f"{TASK}_fit_{s}" for s in ("rew_corr", "eps")] + ["time"])
    eval_logger = CSVLogger(f"{LOGS_FOLDER}/eval_log.csv", EVAL_FIELDS)
    train_logger = CSVLogger(f"{LOGS_FOLDER}/training_log.csv", ["stage", "step"] + TRAIN_METRICS + ["time"])

    agent = Agent(method, STATE_DIM, ACTION_DIM)
    eval_key = {'key': jax.random.PRNGKey(SEED + 10_000)}
    stage_key = {'key': jax.random.PRNGKey(SEED + 20_000)}

    def next_key(state):
        state['key'], sub = jax.random.split(state['key'])
        return sub

    @jax.jit
    def backward_apply(backward_params, obs):
        return agent.backward_net.apply({'params': backward_params}, obs)

    def big_backward(backward_params, obs, chunk=25_000):
        return jnp.concatenate([backward_apply(backward_params, obs[i:i + chunk]) for i in range(0, obs.shape[0], chunk)])

    def load_pickle_params(ts, path):
        """Params of a pickle with 'fb_params' and 'actor_params' (checked against the shapes of the networks of `ts`)."""
        with open(path, 'rb') as f:
            ckpt = pickle.load(f)
        def restore(template, state, what):
            restored = jax.tree_util.tree_map(jnp.asarray, serialization.from_state_dict(template, state))
            jax.tree_util.tree_map(lambda a, b: (a.shape == b.shape) or sys.exit(f"checkpoint mismatch in {what}"), template, restored)
            return restored
        return restore(ts.fb_params, ckpt['fb_params'], 'fb_params'), restore(ts.actor_params, ckpt['actor_params'], 'actor_params')

    # ── Labeled set of the task ───────────────────────────────────────────────
    def labeled_set(seed_offset):
        """n_labeled states ~ rho, rewards rescaled to unit second moment (no centering). Returns (obs, rbar, m2)."""
        reward_fn, label, param = benchmarks[TASK_IDX]
        sel = np.random.default_rng(SEED * 1000 + seed_offset).choice(replay_buffer.size, size=N_LABELED, replace=False)
        idx = replay_buffer.valid_idx[jnp.asarray(sel)]
        r = reward_fn(replay_buffer.aux[idx], param)
        m2 = float(jnp.mean(r ** 2))
        assert m2 > 0, f"task {label}: the reward is identically zero on the {N_LABELED} labeled states"
        print(f"task {label}: m2={m2:.4g}, fraction of non-zero rewards={float((r != 0).mean()):.4f}")
        return replay_buffer.obs[idx], r / math.sqrt(m2), m2

    def sigma_inv_of(backward_params):
        B = big_backward(backward_params, replay_buffer.obs[replay_buffer.sample_indices(next_key(stage_key), N_BIG)])
        return jnp.linalg.inv(B.T @ B / B.shape[0] + RIDGE * jnp.eye(Z_DIM))

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_envs, eval_history = [], []
    EVAL_STEPS = 1000

    def make_eval_env():
        return suite.load(domain_name=ENV_NAME, task_name='run', environment_kwargs=dict(flat_observation=True))

    def timestep2obs(timestep):
        return np.concatenate([v if len(v.shape) != 0 else v.reshape(-1) for k, v in timestep.observation.items()])

    def env_aux(e, state):
        physics = e.physics
        if ENV_NAME == 'walker':
            return np.concatenate([[physics.horizontal_velocity(), physics.torso_upright(), physics.torso_height(),
                                    physics.named.data.subtree_angmom['torso'][1]], np.asarray(state, dtype=np.float64)])
        if ENV_NAME == 'quadruped':
            return np.concatenate([physics.torso_velocity(), [physics.torso_upright(), physics.named.data.sensordata['center_of_mass'][2]],
                                   np.asarray(state, dtype=np.float64)])
        return np.concatenate([[physics.speed(), physics.named.data.subtree_angmom['torso'][1]], np.asarray(state, dtype=np.float64)])

    def rollout_batch(actor_params, zs):
        """Rolls out len(zs) envs in lock-step (one batched, jitted policy call per step); env i is conditioned on zs[i]. Returns aux (n, T, aux_dim)."""
        n = zs.shape[0]
        while len(eval_envs) < n:
            eval_envs.append(make_eval_env())
        envs = eval_envs[:n]
        states = [timestep2obs(e.reset()) for e in envs]
        aux_l = []
        for _ in tqdm(range(EVAL_STEPS), leave=False):
            aux_l.append(np.stack([env_aux(e, s) for e, s in zip(envs, states)]))
            actions = np.asarray(agent.act(actor_params, jnp.asarray(np.stack(states).astype(np.float32)), zs))
            states = [timestep2obs(e.step(a)) for e, a in zip(envs, actions)]
        return np.stack(aux_l).transpose(1, 0, 2)

    @jax.jit
    def encode_reward(backward_params, obs, r):
        """z = mean(rbar B) for the reward normalized to unit second moment. Returns (z, m2)."""
        B = backward_apply(backward_params, obs)
        m2 = jnp.mean(r ** 2)
        return jnp.mean((r / jnp.sqrt(m2 + 1e-12))[:, None] * B, axis=0), m2

    @jax.jit
    def recon_stats(backward_params, exp_obs, hold_obs, r_scaled, z, w=None):
        """Reconstruct r_hat = B^T w on held-out states, w = Sigma^-1 z (Sigma on exp_obs) unless a readout w is given.
        Returns (fraction of the energy of r_scaled not explained, correlation(r_scaled, r_hat))."""
        if w is None:
            B_exp = backward_apply(backward_params, exp_obs)
            w = jnp.linalg.solve(B_exp.T @ B_exp / B_exp.shape[0] + RIDGE * jnp.eye(Z_DIM), z)
        rec = backward_apply(backward_params, hold_obs) @ w
        eps = jnp.mean((r_scaled - rec) ** 2) / (jnp.mean(r_scaled ** 2) + 1e-12)
        rc, rr = rec - rec.mean(), r_scaled - r_scaled.mean()
        return eps, (rc * rr).sum() / (jnp.sqrt((rc ** 2).sum() * (rr ** 2).sum()) + 1e-12)

    def run_eval(ts, step, tag, w_fit=None, m2=None):
        """For every evaluated task: NUM_EVALS latents inferred from fresh EVAL_N labels, one episode each (zero-shot, as in the pretraining script).
        w_fit/m2 (stage 1): also the quality of B^T w_fit for the task (the fixed readout of the L_rec)."""
        start = time.time()
        bp = ts.fb_params['backward']
        items, stats = [], {}
        for b, (reward_fn, label, param) in enumerate(benchmarks):
            zs = []
            for _ in range(NUM_EVALS):
                fit_obs, _, _, fit_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
                z_raw, m2_fit = encode_reward(bp, fit_obs, reward_fn(fit_aux, param))
                zs.append(math.sqrt(Z_DIM) * normalize(z_raw))
            hold_obs, _, _, hold_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
            exp_obs = replay_buffer.sample(next_key(eval_key), EVAL_N)[0]
            eps, corr = recon_stats(bp, exp_obs, hold_obs, reward_fn(hold_aux, param) / jnp.sqrt(m2_fit + 1e-12), z_raw)   # last fit batch
            stats[b] = (float(eps), float(corr))
            items.append((b, jnp.stack(zs)))

        returns = {b: (float('nan'), float('nan')) for b, _ in items}
        if EVAL_ROLLOUTS:
            zs_all = jnp.concatenate([z for _, z in items], axis=0)       # all the tasks in parallel: N_BENCH * NUM_EVALS envs
            aux_traj = rollout_batch(ts.actor_params, zs_all)
            for j, (b, _) in enumerate(items):
                reward_fn, label, param = benchmarks[b]
                rets = np.asarray(reward_fn(jnp.asarray(aux_traj[j * NUM_EVALS:(j + 1) * NUM_EVALS], dtype=jnp.float32), param)).sum(axis=-1)
                print(f"{label}: mean {rets.mean():.3f}  std {rets.std(ddof=1):.3f}  {rets.tolist()}")
                returns[b] = (float(rets.mean()), float(rets.std(ddof=1)))

        row = {'stage': STAGE, 'step': step, 'tag': tag}
        if w_fit is not None:
            hold_obs, _, _, hold_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
            r_hold = benchmarks[TASK_IDX][0](hold_aux, benchmarks[TASK_IDX][2]) / math.sqrt(m2 + 1e-12)
            fe, fc = recon_stats(bp, hold_obs, hold_obs, r_hold, None, w_fit)
            row.update({f'{TASK}_fit_eps': float(fe), f'{TASK}_fit_rew_corr': float(fc)})
        means = np.array([returns[b][0] for b in range(N_BENCH)])
        for b, label in enumerate(LABELS):
            row.update({f'{label}_fresh_mean': returns[b][0], f'{label}_fresh_std': returns[b][1],
                        f'{label}_fresh_eps': stats[b][0], f'{label}_fresh_rew_corr': stats[b][1]})
        row['mean_fresh_all'], row['mean_fresh_tasks'] = float(means.mean()), float(means[TASK_IDX])
        row['time'] = time.time() - start
        eval_logger.log(row)
        print({k: v for k, v in row.items() if k.startswith('mean_')})
        eval_history.append(row)
        plot_rewards()

    def plot_rewards():
        """One column per evaluated task. Row 1: return (mean +/- std over the episodes). Row 2: reward-reconstruction correlation."""
        fig, axs = plt.subplots(2, N_BENCH, figsize=(N_BENCH * 4.5, 8), squeeze=False)
        xs = np.arange(len(eval_history))
        for i, label in enumerate(LABELS):
            m = np.array([r.get(f'{label}_fresh_mean', np.nan) for r in eval_history], dtype=float)
            s = np.array([r.get(f'{label}_fresh_std', np.nan) for r in eval_history], dtype=float)
            line, = axs[0, i].plot(xs, m)
            axs[0, i].fill_between(xs, m - s, m + s, color=line.get_color(), alpha=0.2)
            axs[1, i].plot(xs, [r.get(f'{label}_fresh_rew_corr', np.nan) for r in eval_history])
            axs[1, i].set_ylim(-0.1, 1.05)
            for a, ylabel in ((axs[0, i], 'return (mean ± std over episodes)'), (axs[1, i], 'reward reconstruction correlation')):
                a.set_title(label + (' (task)' if label == TASK else ''))
                a.set_xlabel('evaluation index')
                a.set_ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(f"{LOGS_FOLDER}/rewards_and_correlations.png")
        plt.close()

    def save_agent(ts, path, latents=None, m2s=None):
        state = serialization.to_state_dict(jax.device_get({'fb_params': ts.fb_params, 'fb_target_params': ts.fb_target_params,
                                                            'actor_params': ts.actor_params}))
        if latents is not None:       # stage 1: the latent of the task with this B, and its second moment
            state.update(latents=np.asarray(jnp.stack(latents)), m2s=np.asarray(m2s, dtype=np.float64), tasks=TASKS)
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @jax.jit
    def train_chunk(ts, replay_buffer, sd):
        return jax.lax.scan(lambda c, _: agent.update(c, replay_buffer, sd), ts, None, length=SCAN_LENGTH)

    def train(ts, sd, tag_mid):
        for chunk in tqdm(range(CHUNKS), desc=f'stage {STAGE}'):
            start = time.time()
            ts, mt = train_chunk(ts, replay_buffer, sd)
            mt = jax.device_get(mt)
            step = (chunk + 1) * SCAN_LENGTH
            train_logger.log({'stage': STAGE, 'step': step, 'time': float(time.time() - start), **{k: float(np.mean(mt[k])) for k in TRAIN_METRICS}})
            if EVAL_DENSE_UNTIL > 0 and chunk + 1 > EVAL_DENSE_UNTIL:
                do_eval = (chunk + 1) % EVAL_LATE_EVERY == 0
            else:
                do_eval = EVAL_EACH > 0 and (chunk + 1) % EVAL_EACH == 0
            if do_eval and chunk + 1 < CHUNKS:
                tag_mid(ts, step)
        return ts

    ts = agent.init(jax.random.PRNGKey(SEED))

    # ══ Stage 1: B ═══════════════════════════════════════════════════════════
    if STAGE == 1:
        fb_params, actor_params = load_pickle_params(ts, CHECKPOINT)
        ts = agent.make_state(fb_params, actor_params, ts.random_key)
        print('loaded pretrained FB from', CHECKPOINT)
        old_params = jax.tree_util.tree_map(jnp.copy, ts.fb_params)
        sigma_old_inv = sigma_inv_of(old_params['backward'])
        lab_obs, lab_r, m2 = labeled_set(seed_offset=1)
        z_run = jnp.mean(lab_r[:, None] * backward_apply(old_params['backward'], lab_obs), axis=0)
        sd = StageData(old_params=old_params, sigma_old_inv=sigma_old_inv, lab_obs=lab_obs, lab_r=lab_r, w_fit=sigma_old_inv @ z_run,
                       z_task=math.sqrt(Z_DIM) * normalize(z_run))
        if EVAL_BASELINE:
            run_eval(ts, 0, 'baseline', sd.w_fit, m2)
        ts = train(ts, sd, lambda t, step: run_eval(t, step, 'mid', sd.w_fit, m2))
        z_k = jnp.mean(sd.lab_r[:, None] * backward_apply(ts.fb_params['backward'], sd.lab_obs), axis=0)
        B_s = big_backward(ts.fb_params['backward'], replay_buffer.obs[replay_buffer.sample_indices(next_key(stage_key), N_BIG)])
        ev = np.asarray(jnp.linalg.eigvalsh(B_s.T @ B_s / B_s.shape[0]))      # spectrum of Sigma of the new B
        row = {'stage': 1, 'task': TASK, 'eig_min': float(ev.min()), 'eig_q10': float(np.quantile(ev, 0.1)), 'eig_median': float(np.median(ev)),
               'eig_max': float(ev.max()), 'trace_inv': float((1.0 / np.maximum(ev, 1e-12)).sum())}
        CSVLogger(f'{LOGS_FOLDER}/sigma_log.csv', list(row)).log(row)
        print('SIGMA_STAGE', row)
        save_agent(ts, f"{MODEL_DIR}/fb_stage_1_{TASK}.pickle", [z_k], [m2])
        run_eval(ts, STEPS, 'end', sd.w_fit, m2)
        return

    # ══ Stage 2: F + actor, B frozen, pretrained nets through the adapter ══════
    plain = Agent(dataclasses.replace(method, stage=1), STATE_DIM, ACTION_DIM)          # networks without adapter, to read the pretrained pickle
    ts_plain = plain.init(jax.random.PRNGKey(0))
    pre_fb, pre_actor = load_pickle_params(ts_plain, CHECKPOINT)                      # F0, pi0, B0
    B0 = pre_fb['backward']
    B1 = load_pickle_params(ts_plain, B_CHECKPOINT)[0]['backward'] if B_CHECKPOINT else B0
    obs_ad = replay_buffer.obs[replay_buffer.sample_indices(next_key(stage_key), 200_000)]
    B0a = np.asarray(big_backward(B0, obs_ad), dtype=np.float64)
    B1a = np.asarray(big_backward(B1, obs_ad), dtype=np.float64)
    n_ad = B0a.shape[0]
    W_np = (B0a.T @ B1a / n_ad) @ np.linalg.inv(B1a.T @ B1a / n_ad)                     # B0 ~ W B1 (least squares)
    sv = np.linalg.svd(W_np, compute_uv=False)
    msg = (f'adapter: W = E[B0 B1^T] Sigma1^-1 on {n_ad} states; singular values min {sv.min():.4f} median {np.median(sv):.4f} max {sv.max():.4f} '
           f'(cond {sv.max() / sv.min():.1f}); relative residual ||B0 - B1 W^T|| / ||B0|| = {np.linalg.norm(B0a - B1a @ W_np.T) / np.linalg.norm(B0a):.4f}; '
           f'F, actor <- {CHECKPOINT}, B <- {B_CHECKPOINT or CHECKPOINT}')
    print(msg)
    with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
        file.write(msg + '\n')
    W = jnp.asarray(W_np, dtype=jnp.float32)
    ts = agent.make_state({'forward': dict(pre_fb['forward'], adapter_W=W), 'backward': B1}, dict(pre_actor, adapter_W=W), ts.random_key)

    sigma_inv = sigma_inv_of(B1)
    lab_obs, lab_r, m2 = labeled_set(seed_offset=TASK_IDX)
    z_run = jnp.mean(lab_r[:, None] * backward_apply(B1, lab_obs), axis=0)
    sd = StageData(old_params=None, sigma_old_inv=sigma_inv, lab_obs=lab_obs, lab_r=lab_r, w_fit=jnp.zeros(Z_DIM),
                   z_task=math.sqrt(Z_DIM) * normalize(z_run))
    print(f'stage 2: task latent of {TASK}, multi_task_frac={method.multi_task_frac}')
    if EVAL_BASELINE:
        run_eval(ts, 0, 'baseline')
    ts = train(ts, sd, lambda t, step: run_eval(t, step, 'mid'))
    save_agent(ts, f"{MODEL_DIR}/fb_multi.pickle")
    run_eval(ts, STEPS, 'end')


if __name__ == '__main__':
    main()
