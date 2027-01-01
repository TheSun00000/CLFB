"""
fb_onetask.py ported to the FB of ../LLM-FB/fb_tdj.py (TD-JEPA's DMC config; 2026-12-16, the user: "pretraining should use the same
config and script as we use in LLMFB"). The method is unchanged (see fb_onetask.py); only the networks, their conventions and the
fixed hyper-parameters are those of fb_tdj.py, so that the pretrained checkpoints of LLM-FB (fbtdj_final.pickle) are the starting point.

  stage=0  eval only: zero-shot returns and reward reconstruction (eps, corr) of every task of the env under checkpoint=, plus the
           correlation matrix of the task rewards on dataset states (task_corr.csv). Used to choose the new tasks.
  stage=1  B stage, B ONLY: ortho_coef * orth(B) + lam * L_rec + mu_b * R^B. L, F and the actor are not trained (stage 2 restarts from the
           pretrained ones; 2026-12-16, user decision: the Q loss used a stop-gradient B, so it never moved B, and mu_q / R^Q is removed).
           No rollouts (eval_rollouts=0): the policy is not trained here. Writes <model_dir>/fb_stage_1_<task>.pickle.
  stage=2  F + actor stage: B frozen (= B of b_checkpoint, else the pretrained B), L, F and the actor are the pretrained nets seen through
           the adapter W = E[B0 B1^T] Sigma_1^-1: pi'(s,z) = pi(L(s), sphere(W z)), F'(s,a,z) = W^T F(L(s), a, sphere(W z)).
           z = the task latent with probability multi_task_frac, else uniform on the sphere. Writes <model_dir>/fb_multi.pickle.
           s2_loss=q (default): F trained by the scalar TD loss on F'^T z with the implicit reward B^T Sigma_1^-1 z.
           s2_loss=fb (2026-12-18, user): F trained by fb_tdj.py's FB measure loss on M = F'(s,a,z)^T B(s') (B frozen, no orth term,
           no Q loss; q_loss is still logged as a diagnostic). s2_train_w=1: the adapter W is a parameter of the F group (initialised at
           the least-squares W, target network by EMA like F), so F' and the actor can use the directions W shrinks; the actor's loss does
           not move W. B is never updated in stage 2.
           s2_goal_frac=p (2026-12-29, user; default 0): of the z that are not the task latent, a fraction p is B(next_obs) of a shuffled
           batch state (B = the frozen new B), the rest uniform. 0.5 = the z distribution of the pretraining (fb_tdj.py train_goal_ratio).
           Sequence of tasks (2026-12-29): stage 1 of task k: checkpoint= the stage-1 pickle of task k-1 (only its B is used). Stage 2 of task k:
           s2_prev=<fb_multi.pickle of task k-1>: L, F, actor (and adapter W_prev, B_prev) are those of that model instead of checkpoint=;
           the adapter becomes W = W_prev E[B_prev B^T] Sigma^-1. No information on the earlier tasks is used in training.
           s2_keep=beta (default 0): on the z that are not the task latent, F and the actor stay close to the model at the start of the stage
           (frozen copy through the initial adapter): F: beta * 0.5 E (F^T B(s') - F_start^T B(s'))^2 (same units as fb_offdiag);
           actor: beta * mean|Q| * E ||pi(s,z) - pi_start(s,z)||^2 (mean over the action dims). s2_keep_pi=: another beta for the actor.
           s2_task_noise=sigma (default 0): task z = sphere(z_task + sigma * unit-variance noise) instead of exactly z_task.
           s2_region=1 (default 0; 2026-12-30): the s2_goal_frac part of the z is not B(s0) of one state but the latent of the smooth reward 'be in the
           neighbourhood of s0': sphere(sum_j softmax_j(t cos(B(s0), B(s_j))) B(s_j)) over the batch, log t uniform in [log 5, log 40] per sample.
           No task information; much closer to the z of real rewards than B(s0) or uniform z (tools/z_overlap.py).
           s2_pess=p (default 0 = mean of the two F members, as the pretraining): the target F and the actor's F are F_mean - p sign(Q1 - Q2) (F1 - F2),
           i.e. Q = Q_mean - p |Q1 - Q2| (p = 0.5: the member with the lower Q). Against the value over-estimation seen on kick_l.
           s2_freeze_f=1 (default 0; 2027-01-01, user): ONLY the actor is trained, L, F (and W) stay those of the checkpoint; the FB / Q losses are
           only logged. Motivation of the paper: fine-tuning the policy alone.
           s2_sv_floor=c (default 0): singular values of the initial adapter are raised to at least c (it shrinks the new direction of B).

Differences with fb_onetask.py (all from fb_tdj.py, i.e. the pretraining run):
  networks      left encoder L: Linear 256 -> sqrt(d) normalize. F: 2 parallel members, embeddings (L(s),a) and (L(s),z), 1 x 1024 -> 50;
                Q = MEAN over the members (fb_onetask: min of 2 heads). B: Linear 256 -> LN -> tanh -> Linear 256 -> ReLU -> 50 -> normalize.
                Actor on L(s) (no gradient into L), 1 x 1024. Parameter groups: F optimizer = {left, f}, B optimizer = {b}.
  fixed         discount 0.98, tau 0.001, batch 1024, z: sphere or (prob. 0.5) B(next_obs) of a shuffled batch, noise 0.2 / clip 0.3,
                first n_episodes=5000 episodes of the RND dataset.
  ortho         fb_tdj's form 0.5 * mean offdiag(BB^T)^2 - mean diag(BB^T) (= half of fb_onetask's), on B(next_obs); default
                ortho_coef=1 (the pretraining value; fb_onetask's default was 100 with its own pretraining).
  eval_diag=1   (diagnostic) prints, per task, the true return and the return under B's reconstruction of the reward along the evaluation
                trajectories (r_hat = B(s)^T Sigma^-1 E[r B]), and the reconstruction error there.
                Also QCAL, for the stage's task: along the evaluation trajectories, Q = F^T z (mean over the members) at (s_t, pi(s_t)) vs the
                discounted return of r_hat = B^T Sigma^-1 z, and of the true reward in the same units (Q >> r_hat return = F over-values its policy).
  s2_bc / s2_tau / s2_bs   (2026-12-30, off by default) actor pulled to the dataset actions / target rate (0.001) / batch size (1024) of stage 2.
  joint_tasks=a,b  (2026-12-30) stage 1: B learns tasks= and these tasks AT THE SAME TIME (L_rec summed over the tasks, lam for each; R^B from the
                checkpoint, unchanged). Reference for the one-after-the-other B, not the method: it needs all the rewards at once.
  s2_scratch=1  (2026-12-30, user) L, F and the actor start from fb_tdj.py's random init instead of the pretrained ones, W = I. With s2_loss=fb
                multi_task_frac=0 s2_goal_frac=0.5 steps_per_stage=2000000 this is LLM-FB's training (fb_tdj.py with a frozen B), with our B.
                No task gets extra attention; tasks= only names the run and the QCAL task.
                s2_whiten=1 (default 0; 2026-12-30): the frozen B is sphere(Sigma^-1/2 B(s)), Sigma = E[B B^T] on 200k states: LLM-FB also whitens
                its features (there after removing the mean). Against an almost dead direction of B (cheetah crawl: smallest eigenvalue 0.0008).
                s2_width= / s2_depth= (default 1024 / 1): size of F and of the actor. L and B keep their size.
  eval          z = sqrt(d) normalize(mean r B(s)) from fresh labels (as fb_onetask), return = sum of the reward of the state AFTER each of
                the 1000 steps (as fb_tdj.py, so the numbers compare to LLM-FB's).
Tasks: CLFB's (fb_onetask.BENCHMARKS) and LLM-FB's extra tasks (_utils/llmfb_tasks.py). aux[i] describes obs[i] (fb_onetask.load_dataset).

Flags: stage env_name(walker|cheetah|quadruped) checkpoint tasks (stage 1, 2) joint_tasks (stage 1) b_checkpoint (stage 2) seed model_dir steps_per_stage n_labeled
lam mu_b ortho_coef multi_task_frac lr lr_coef b_cosine num_evals eval_each_steps eval_dense_until eval_late_every eval_baseline
eval_rollouts bench(all|study) n_episodes s2_ridge s2_loss(q|fb) s2_train_w(0|1) s2_goal_frac s2_prev s2_keep s2_keep_pi s2_task_noise
s2_sv_floor s2_pess s2_region s2_bc s2_tau s2_bs s2_scratch s2_whiten s2_width s2_depth s2_freeze_f eval_diag.
Logs: ./logs/<time>_TDJonetask-<env>-<task|eval>-s<stage>/ {eval_log.csv, training_log.csv, info.txt, task_corr.csv (stage 0)}.
"""
import os
LOCAL = 'nazim' in os.getcwd()
if not LOCAL:
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

import dataclasses
import math
import pickle
import shutil
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np
from tqdm import tqdm

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import serialization

from _utils.logs import parse_kwargs, resolve_seed, run_info
from _utils.llmfb_tasks import QUADRUPED_NEW, quadruped_llmfb_reward, WALKER_NEW, WALKER_NEW2, CHEETAH_NEW, walker_llmfb_reward, cheetah_llmfb_reward
import fb_onetask as ot
from fb_onetask import (CSVLogger, parse_task_list, normalize, old_family_matrices, retention_basis_loss, load_dataset,
                        OfflineReplayBuffer)

# ── Fixed (fb_tdj.py DMC config) ──────────────────────────────────────────────────────────────────────────────────────────────────────
Z_DIM, L_DIM, B_HIDDEN, F_HIDDEN, ACTOR_HIDDEN, NUM_PARALLEL = 50, 256, 256, 1024, 1024, 2
DISCOUNT, TAU, BATCH_SIZE, GOAL_RATIO, STDDEV, STDDEV_CLIP = 0.98, 0.001, 1024, 0.5, 0.2, 0.3
N_EST, N_BIG, REC_BS, EVAL_N, SCAN_LENGTH, RIDGE = 4096, 50_000, 4096, 10_000, 1000, 0.0

TRAIN_METRICS = ['q_loss', 'orth_loss', 'orth_loss_diag', 'orth_loss_offdiag', 'orth_l2', 'F1', 'B_norm', 'z_norm', 'next_Q', 'q_reward',
                 'b_cov_eig_min', 'b_cov_eig_max', 'actor_loss', 'q', 'total_loss', 'new_reward_unexplained_fraction_training',
                 'old_rewards_lost_fraction', 'old_rewards_value_change', 'fb_loss', 'fb_diag', 'fb_offdiag', 'W_rel_change',
                 'keep_f', 'keep_pi', 'q_task', 'q_gap', 'q_gap_task', 'bc']

BENCHMARKS = {
    'walker': ot.BENCHMARKS['walker'] + [(walker_llmfb_reward, n, n) for n in WALKER_NEW + WALKER_NEW2],
    'cheetah': ot.BENCHMARKS['cheetah'] + [(cheetah_llmfb_reward, n, n) for n in CHEETAH_NEW],
    'quadruped': ot.BENCHMARKS['quadruped'] + [(quadruped_llmfb_reward, n, n) for n in QUADRUPED_NEW],
}
# New tasks (user, 2026-12-16): each one is fine-tuned on in turn; every other task of the env is measured for forgetting. run (cheetah: vel10)
# is a task the pretrained model already does: the question there is whether it improves (user: "not only learn new tasks, but also see
# if we can improve current tasks"). The others were picked from the stage-0 evaluation (docs/journal.md 2026-12-16).
# 2026-12-30 (user): new sets, docs/decisions.md; quadruped provisional. NEW_TASKS_V1 = the sets of all the runs before that date.
NEW_TASKS_V1 = {'walker': ['run', 'one_leg_balance', 'crawl', 'kick_l'], 'cheetah': ['vel10', 'kick_b', 'jump', 'crawl'],
             'quadruped': ['high', 'up_vel', 'walk', 'side_l']}   # quadruped: the 4 worst-encoded tasks of the stage-0 eval (eps .24-.58)
NEW_TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump', 'lie_down'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
             'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
# The tasks evaluated in stages 1 and 2 (bench=study): the 5 standard tasks, the earlier study tasks and every candidate new task.
STUDY_LISTS = {
    'walker': ['stand', 'walk', 'vel8', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r'] + WALKER_NEW + WALKER_NEW2,
    'cheetah': ['vel10Back', 'vel2Back', 'vel2', 'vel10', 'flip', 'jump', 'kick_b', 'spread'] + CHEETAH_NEW,
    'quadruped': ['stand', 'walk', 'run', 'jump', 'walk_back', 'side_l', 'on_side', 'high', 'up_vel'] + QUADRUPED_NEW,
}


def sphere(x):
    return math.sqrt(x.shape[-1]) * x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def truncated_normal(mu, key):
    x = mu + jnp.clip(jax.random.normal(key, mu.shape) * STDDEV, -STDDEV_CLIP, STDDEV_CLIP)
    return x + jax.lax.stop_gradient(jnp.clip(x, -1 + 1e-6, 1 - 1e-6) - x)


# ── Networks: verbatim fb_tdj.py (parameter names must match its checkpoints) ─────────────────────────────────────────────────────────
def dense(features, gain=1.0):
    return nn.Dense(features, kernel_init=nn.initializers.orthogonal(gain), bias_init=nn.initializers.zeros)


class BackwardMLP(nn.Module):
    out_dim: int
    hidden_dim: int
    layers: int

    @nn.compact
    def __call__(self, x):
        if self.layers == 0:
            return sphere(dense(self.out_dim)(x))
        x = jnp.tanh(nn.LayerNorm(epsilon=1e-5)(dense(self.hidden_dim)(x)))
        for _ in range(self.layers - 1):
            x = nn.relu(dense(self.hidden_dim)(x))
        return sphere(dense(self.out_dim)(x))


def embedding(x, hidden_dim, gain):
    x = jnp.tanh(nn.LayerNorm(epsilon=1e-5)(dense(hidden_dim, gain)(x)))
    return nn.relu(dense(hidden_dim // 2, gain)(x))


class ForwardMember(nn.Module):
    z_dim: int
    hidden_dim: int
    hidden_layers: int

    @nn.compact
    def __call__(self, h, z, a):
        g = math.sqrt(2.0)
        x = jnp.concatenate([embedding(jnp.concatenate([h, a], -1), self.hidden_dim, g),
                             embedding(jnp.concatenate([h, z], -1), self.hidden_dim, g)], -1)
        for _ in range(self.hidden_layers):
            x = nn.relu(dense(self.hidden_dim, g)(x))
        return dense(self.z_dim, g)(x)


ForwardEnsemble = nn.vmap(ForwardMember, variable_axes={'params': 0}, split_rngs={'params': True},
                          in_axes=None, out_axes=0, axis_size=NUM_PARALLEL)


class SimpleActor(nn.Module):
    action_dim: int
    hidden_dim: int
    hidden_layers: int

    @nn.compact
    def __call__(self, x, z):
        h = jnp.concatenate([embedding(x, self.hidden_dim, 1.0), embedding(jnp.concatenate([x, z], -1), self.hidden_dim, 1.0)], -1)
        for _ in range(self.hidden_layers):
            h = nn.relu(dense(self.hidden_dim)(h))
        return jnp.tanh(dense(self.action_dim)(h))


left_net = BackwardMLP(L_DIM, 256, 0)
b_net = BackwardMLP(Z_DIM, B_HIDDEN, 2)
f_net = ForwardEnsemble(Z_DIM, F_HIDDEN, 1)


def L(p, s):
    return left_net.apply({'params': p}, s)


def B(p, s):
    b = b_net.apply({'params': {k: v for k, v in p.items() if k != 'whiten'}}, s)
    if 'whiten' in p:   # s2_whiten=1: Sigma^-1/2, then back on the sphere of radius sqrt(d) (as LLM-FB's frozen B)
        b = sphere(b @ p['whiten'])
    return b


def Fs(p, h, z, a):
    return f_net.apply({'params': p}, h, z, a)       # (NUM_PARALLEL, batch, Z_DIM)


def Fs_ad(p, h, z, a, W):
    """F'(s,a,z) = W^T F(L(s), a, sphere(W z)), so that F'^T z = F^T (W z). W = I: plain F (z on the sphere)."""
    return Fs(p, h, sphere(z @ W.T), a) @ W


class TrainState(flax.struct.PyTreeNode):
    params: Any        # {'left', 'f', 'b', 'actor'}
    target: Any        # {'left', 'f', 'b'}
    opt_state: Any     # {'f', 'b', 'actor'}
    key: jnp.ndarray
    steps: jnp.ndarray


class StageData(flax.struct.PyTreeNode):
    old: Any                    # stage 1: the pretrained {'left', 'f', 'b'}; stage 2 with s2_keep: {'left', 'f', 'actor'} at the start (frozen)
    sigma_inv: jnp.ndarray      # stage 2: Sigma_1^-1 of the frozen B
    lab_obs: jnp.ndarray
    lab_r: jnp.ndarray
    w_fit: jnp.ndarray
    z_task: jnp.ndarray
    W: jnp.ndarray              # stage 2 adapter (identity otherwise)


@dataclasses.dataclass(frozen=True)
class Method:
    stage: int
    lam: float = 100.0
    mu_b: float = 300.0
    ortho_coef: float = float('nan')   # stage 1: REQUIRED flag (1 = pretraining value; 200 = fb_onetask's balance vs lam / mu_b)
    multi_task_frac: float = 0.5
    lr: float = 1e-4
    lr_coef: float = 1.0
    b_decay_steps: int = 0
    rec_readout: str = 'fixed'   # stage 1 L_rec: 'fixed' = (r - B^T w_fit)^2, w_fit = Sigma_old^-1 z_new fixed (default, the method);
                                 # 'free' = least-squares readout on the batch: 1 - c^T Sigma_b^-1 c / E[r^2], c = E[r B] (VARIANT, 2026-12-17)
    rb_z: str = 'energy'         # stage 1 R^B: 'energy' = z = Sigma_old w, w ~ N(0, I): old rewards r = B_old^T w weighted by their energy
                                 # (THE METHOD since 2026-12-17, user decision); 'sphere' = z uniform on the sphere (before 2026-12-17)


def main():
    kwargs = parse_kwargs(sys.argv[1:])
    print(kwargs)
    print(jax.devices())
    for k in ('stage', 'env_name', 'checkpoint'):
        assert k in kwargs, f'{k}= is required'
    STAGE = int(kwargs['stage'])
    assert STAGE in (0, 1, 2)
    ENV_NAME = str(kwargs['env_name'])
    assert ENV_NAME in BENCHMARKS, f'env_name= {list(BENCHMARKS)}'
    CHECKPOINT = str(kwargs['checkpoint'])
    TASK = None
    if STAGE > 0:
        tasks = parse_task_list(kwargs['tasks'])
        assert len(tasks) == 1, 'tasks= exactly one task'
        TASK = tasks[0]
    JOINT = parse_task_list(kwargs['joint_tasks']) if 'joint_tasks' in kwargs else []   # stage 1: other new tasks learned at the same time as tasks=
    assert not JOINT or (STAGE == 1 and TASK not in JOINT), 'joint_tasks= is a stage-1 flag and must not repeat tasks='
    B_CHECKPOINT = str(kwargs['b_checkpoint']) if 'b_checkpoint' in kwargs else None
    assert STAGE == 2 or B_CHECKPOINT is None
    SEED = resolve_seed(kwargs)
    STEPS = int(kwargs.get('steps_per_stage', 30_000 if STAGE == 1 else 200_000))
    assert STEPS % SCAN_LENGTH == 0
    CHUNKS = STEPS // SCAN_LENGTH
    N_LABELED = int(kwargs.get('n_labeled', 100_000))
    NUM_EVALS = int(kwargs.get('num_evals', 5))
    EVAL_EACH = int(kwargs.get('eval_each_steps', 0 if STAGE == 1 else 5))
    EVAL_DENSE_UNTIL = int(kwargs.get('eval_dense_until', 0 if STAGE == 1 else 50))
    EVAL_LATE_EVERY = int(kwargs.get('eval_late_every', 20))
    EVAL_DIAG = bool(int(kwargs.get('eval_diag', 0)))
    EVAL_BASELINE = bool(int(kwargs.get('eval_baseline', 1)))
    EVAL_ROLLOUTS = bool(int(kwargs.get('eval_rollouts', 0 if STAGE == 1 else 1)))
    assert not (STAGE == 1 and EVAL_ROLLOUTS), 'stage 1 trains B only: rollouts would mix the new B with the pretrained F / actor'
    assert 'mu_q' not in kwargs, 'mu_q removed (stage 1 is B-only, 2026-12-16)'
    BENCH = str(kwargs.get('bench', 'all' if STAGE == 0 else 'study'))
    assert BENCH in ('all', 'study')
    N_EPISODES = int(kwargs.get('n_episodes', 5000))
    # stage 2: ridge rho on Sigma_1 in the adapter W = E[B0 B1^T] (Sigma_1 + rho I)^-1 and in the implicit reward B1^T (Sigma_1 + rho I)^-1 z.
    # 'none' (default) = no ridge; 'auto' = rho = smallest eigenvalue of the pretrained Sigma_0 (the new B is never inverted more sharply than
    # the pretrained one; 2026-12-17: a B stage that leaves a zero-variance direction gave W a singular value of 131 and a collapsed policy);
    # a number = that rho.
    S2_RIDGE = str(kwargs.get('s2_ridge', 'none'))
    S2_LOSS = str(kwargs.get('s2_loss', 'q'))           # stage 2: 'q' (scalar TD on F'^T z) | 'fb' (FB measure loss, B frozen)
    S2_TRAIN_W = bool(int(kwargs.get('s2_train_w', 0)))  # stage 2: the adapter W is trained with F (1) or fixed (0)
    S2_GOAL_FRAC = float(kwargs.get('s2_goal_frac', 0))  # stage 2: fraction of B(next_obs) z among the non-task z (0.5 = pretraining)
    S2_PREV = str(kwargs['s2_prev']) if 's2_prev' in kwargs else None   # stage 2: continue from the stage-2 model of the previous task
    S2_KEEP = float(kwargs.get('s2_keep', 0))                 # stage 2: weight of 'stay close to the start of the stage' on non-task z (F)
    S2_KEEP_PI = float(kwargs.get('s2_keep_pi', S2_KEEP))     # same for the actor
    S2_TASK_NOISE = float(kwargs.get('s2_task_noise', 0))
    S2_SV_FLOOR = float(kwargs.get('s2_sv_floor', 0))
    S2_REGION = bool(int(kwargs.get('s2_region', 0)))
    S2_PESS = float(kwargs.get('s2_pess', 0))
    S2_BC = float(kwargs.get('s2_bc', 0))        # stage 2 actor: + s2_bc * |Q|.mean() * E||mu(s, z) - a_data||^2, all z (as TD3+BC)
    S2_TAU = float(kwargs.get('s2_tau', TAU))    # stage 2: rate of the target networks
    S2_BS = int(kwargs.get('s2_bs', BATCH_SIZE)) # stage 2: batch size
    S2_SCRATCH = bool(int(kwargs.get('s2_scratch', 0)))   # stage 2: L, F and the actor from a random init, no adapter (W = I)
    S2_FREEZE_F = bool(int(kwargs.get('s2_freeze_f', 0)))   # stage 2: only the actor is trained
    assert not (S2_FREEZE_F and (S2_TRAIN_W or S2_SCRATCH)), 's2_freeze_f: L, F and W are not trained'
    KEEP = S2_KEEP > 0 or S2_KEEP_PI > 0
    S2_WHITEN = bool(int(kwargs.get('s2_whiten', 0)))   # stage 2: the frozen B is whitened first, sphere(Sigma^-1/2 B(s))
    S2_WIDTH = int(kwargs.get('s2_width', F_HIDDEN))   # s2_scratch only: hidden width of F and of the actor (1024)
    S2_DEPTH = int(kwargs.get('s2_depth', 1))          # s2_scratch only: hidden layers after the embeddings (1)
    assert S2_SCRATCH or not S2_WHITEN, 's2_whiten needs s2_scratch=1 (the pretrained F goes with the B that is not whitened)'
    assert S2_SCRATCH or (S2_WIDTH == F_HIDDEN and S2_DEPTH == 1), 's2_width / s2_depth need s2_scratch=1 (the pretrained nets have a fixed size)'
    if S2_SCRATCH:
        assert not (KEEP or S2_TRAIN_W or S2_SV_FLOOR or S2_PREV), 's2_scratch: no pretrained F to keep, adapt or continue from'
    assert S2_LOSS in ('q', 'fb') and 0 <= S2_GOAL_FRAC <= 1
    assert STAGE == 2 or not {'s2_prev', 's2_keep', 's2_keep_pi', 's2_task_noise', 's2_sv_floor', 's2_pess', 's2_region', 's2_bc', 's2_tau', 's2_bs', 's2_scratch', 's2_width', 's2_depth', 's2_whiten', 's2_freeze_f'} & set(kwargs), 's2_* are stage-2 flags'
    assert S2_KEEP == 0 or S2_LOSS == 'fb', 's2_keep is written for the FB loss'
    assert STAGE == 2 or not {'s2_loss', 's2_train_w', 's2_goal_frac'} & set(kwargs), 's2_loss / s2_train_w / s2_goal_frac are stage-2 flags'

    method = Method(stage=STAGE)
    for key, typ in (('lam', float), ('mu_b', float), ('ortho_coef', float), ('multi_task_frac', float),
                     ('lr', float), ('lr_coef', float)):
        if key in kwargs:
            method = dataclasses.replace(method, **{key: typ(kwargs[key])})
    assert STAGE != 1 or 'ortho_coef' in kwargs, 'stage 1: give ortho_coef= explicitly (1 = pretraining, 200 = fb_onetask balance)'
    for key in ('rec_readout', 'rb_z'):
        if key in kwargs:
            method = dataclasses.replace(method, **{key: str(kwargs[key])})
    assert not JOINT or method.rec_readout == 'fixed', 'joint_tasks: written for rec_readout=fixed'
    assert method.rec_readout in ('fixed', 'free') and method.rb_z in ('sphere', 'energy')
    if STAGE == 1 and bool(int(kwargs.get('b_cosine', 1))):
        method = dataclasses.replace(method, b_decay_steps=STEPS)

    # ── Logging ───────────────────────────────────────────────────────────────
    base = datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + f'_TDJonetask-{ENV_NAME}-{TASK or "eval"}-s{STAGE}'
    suffix = 0
    while True:
        name = base if suffix == 0 else f'{base}_{suffix}'
        LOGS_FOLDER = f'./logs/{name}'
        try:
            os.makedirs(LOGS_FOLDER)
            break
        except FileExistsError:
            suffix += 1
    MODEL_DIR = str(kwargs.get('model_dir', f'./models/{name}'))
    os.makedirs(MODEL_DIR, exist_ok=True)
    print('LOGS_FOLDER      :', LOGS_FOLDER)
    print('MODEL_SAVE_FOLDER:', MODEL_DIR)
    for f in (os.path.abspath(__file__), os.path.abspath(ot.__file__)):
        shutil.copy(f, os.path.join(LOGS_FOLDER, os.path.basename(f)))
    with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
        file.write(str(kwargs) + '\n' + run_info() + str(method) + '\n')

    # ── Data and tasks ────────────────────────────────────────────────────────
    from dm_control import suite
    obs_np, act_np, aux_np, traj_len, STATE_DIM, ACTION_DIM = load_dataset(ENV_NAME)
    n_keep = N_EPISODES * traj_len
    replay_buffer = OfflineReplayBuffer.init(obs_np[:n_keep], act_np[:n_keep], traj_len, aux_np[:n_keep])
    print(f'first {N_EPISODES} episodes: {replay_buffer.size} transitions')
    del obs_np, act_np, aux_np

    benchmarks = BENCHMARKS[ENV_NAME]
    if BENCH == 'study':
        benchmarks = [b for lab in STUDY_LISTS[ENV_NAME] for b in benchmarks if b[1] == lab]
    LABELS = [lab for _, lab, _ in benchmarks]
    assert len(set(LABELS)) == len(LABELS), LABELS
    if TASK is not None:
        assert TASK in LABELS, f'unknown task {TASK}; available {LABELS}'
    TASK_IDX = LABELS.index(TASK) if TASK else None
    N_BENCH = len(benchmarks)
    print('task:', TASK, '| evaluated:', LABELS)

    EVAL_FIELDS = (['stage', 'step', 'tag', 'mean_all']
                   + [f'{lab}_{s}' for lab in LABELS for s in ('mean', 'std', 'rew_corr', 'eps', 'm2')]
                   + ([f'{TASK}_fit_{s}' for s in ('rew_corr', 'eps')] if TASK else []) + ['time'])
    eval_logger = CSVLogger(f'{LOGS_FOLDER}/eval_log.csv', EVAL_FIELDS)
    train_logger = CSVLogger(f'{LOGS_FOLDER}/training_log.csv', ['stage', 'step'] + TRAIN_METRICS + ['time'])

    actor_net = SimpleActor(ACTION_DIM, ACTOR_HIDDEN, 1)
    eval_key = {'key': jax.random.PRNGKey(SEED + 10_000)}
    stage_key = {'key': jax.random.PRNGKey(SEED + 20_000)}

    def next_key(state):
        state['key'], sub = jax.random.split(state['key'])
        return sub

    def actor_apply(p, h, z):
        return actor_net.apply({'params': p}, h, z)

    def init_params(key):
        kl, kf, kb, ka = jax.random.split(key, 4)
        s, a, z = jnp.zeros((1, STATE_DIM)), jnp.zeros((1, ACTION_DIM)), jnp.zeros((1, Z_DIM))
        return {'left': left_net.init(kl, s)['params'], 'f': f_net.init(kf, jnp.zeros((1, L_DIM)), z, a)['params'],
                'b': b_net.init(kb, s)['params'], 'actor': actor_net.init(ka, jnp.zeros((1, L_DIM)), z)['params']}

    TEMPLATE = init_params(jax.random.PRNGKey(0))

    def load_ckpt(path):
        """(params {'left','f','b','actor'}, target {'left','f','b'}) of a fbtdj_*.pickle or a stage-1 pickle of this script."""
        with open(path, 'rb') as f:
            ck = pickle.load(f)

        def restore(k, state):
            r = jax.tree_util.tree_map(jnp.asarray, serialization.from_state_dict(TEMPLATE[k], state))
            same = jax.tree_util.tree_map(lambda a, b: a.shape == b.shape, TEMPLATE[k], r)
            assert all(jax.tree_util.tree_leaves(same)), f'checkpoint mismatch in {k}'
            assert (jax.tree_util.tree_structure(TEMPLATE[k]) == jax.tree_util.tree_structure(r)), f'checkpoint structure in {k}'
            return r
        assert 'W' not in ck, f'{path} is a stage-2 checkpoint (adapter W): not loadable as a plain FB'
        params = {k: restore(k, ck['params'][k]) for k in ('left', 'f', 'b', 'actor')}
        target = {k: restore(k, ck['target'][k]) for k in ('left', 'f', 'b')}
        return params, target

    @jax.jit
    def b_apply(bp, obs):
        return B(bp, obs)

    def big_b(bp, obs, chunk=25_000):
        return jnp.concatenate([b_apply(bp, obs[i:i + chunk]) for i in range(0, obs.shape[0], chunk)])

    def sigma_inv_of(bp):
        Bs = big_b(bp, replay_buffer.obs[replay_buffer.sample_indices(next_key(stage_key), N_BIG)])
        return jnp.linalg.inv(Bs.T @ Bs / Bs.shape[0] + RIDGE * jnp.eye(Z_DIM))

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_envs, EVAL_STEPS = [], 1000

    def make_eval_env():
        return suite.load(domain_name=ENV_NAME, task_name='run', environment_kwargs=dict(flat_observation=True))

    def ts_obs(timestep):
        return np.concatenate([np.asarray(v).reshape(-1) for v in timestep.observation.values()])

    def env_aux(e, state):
        ph = e.physics
        if ENV_NAME == 'walker':
            return np.concatenate([[ph.horizontal_velocity(), ph.torso_upright(), ph.torso_height(),
                                    ph.named.data.subtree_angmom['torso'][1]], np.asarray(state, dtype=np.float64)])
        if ENV_NAME == 'quadruped':   # = fb_onetask.py (aux_quadruped layout: torso_velocity(3), torso_upright, com height)
            return np.concatenate([ph.torso_velocity(), [ph.torso_upright(), ph.named.data.sensordata['center_of_mass'][2]],
                                   np.asarray(state, dtype=np.float64)])
        return np.concatenate([[ph.speed(), ph.named.data.subtree_angmom['torso'][1]], np.asarray(state, dtype=np.float64)])

    @jax.jit
    def act(params, obs, z, W):
        return actor_apply(params['actor'], L(params['left'], obs), sphere(z @ W.T))

    def rollout_batch(params, zs, W):
        """len(zs) envs in lock-step; returns the aux of the state AFTER each step (fb_tdj.py's scoring), shape (n, T, aux_dim)."""
        n = zs.shape[0]
        while len(eval_envs) < n:
            eval_envs.append(make_eval_env())
        envs = eval_envs[:n]
        states = [ts_obs(e.reset()) for e in envs]
        aux_l = []
        for _ in tqdm(range(EVAL_STEPS), leave=False):
            actions = np.asarray(act(params, jnp.asarray(np.stack(states).astype(np.float32)), zs, W))
            states = [ts_obs(e.step(a)) for e, a in zip(envs, actions)]
            aux_l.append(np.stack([env_aux(e, s) for e, s in zip(envs, states)]))
        return np.stack(aux_l).transpose(1, 0, 2)

    @jax.jit
    def encode_reward(bp, obs, r):
        Bm = b_apply(bp, obs)
        m2 = jnp.mean(r ** 2)
        return jnp.mean((r / jnp.sqrt(m2 + 1e-12))[:, None] * Bm, axis=0), m2

    @jax.jit
    def recon_stats(bp, exp_obs, hold_obs, r_scaled, z, w=None):
        if w is None:
            Be = b_apply(bp, exp_obs)
            w = jnp.linalg.solve(Be.T @ Be / Be.shape[0] + RIDGE * jnp.eye(Z_DIM), z)
        rec = b_apply(bp, hold_obs) @ w
        eps = jnp.mean((r_scaled - rec) ** 2) / (jnp.mean(r_scaled ** 2) + 1e-12)
        rc, rr = rec - rec.mean(), r_scaled - r_scaled.mean()
        return eps, (rc * rr).sum() / (jnp.sqrt((rc ** 2).sum() * (rr ** 2).sum()) + 1e-12)

    def run_eval(params, W, step, tag, w_fit=None, m2=None):
        start = time.time()
        bp = params['b']
        zs_all, stats = [], {}
        for b, (reward_fn, label, param) in enumerate(benchmarks):
            zs = []
            for _ in range(NUM_EVALS):
                fit_obs, _, _, fit_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
                z_raw, m2_fit = encode_reward(bp, fit_obs, reward_fn(fit_aux, param))
                zs.append(math.sqrt(Z_DIM) * normalize(z_raw))
            hold_obs, _, _, hold_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
            exp_obs = replay_buffer.sample(next_key(eval_key), EVAL_N)[0]
            eps, corr = recon_stats(bp, exp_obs, hold_obs, reward_fn(hold_aux, param) / jnp.sqrt(m2_fit + 1e-12), z_raw)
            stats[b] = (float(eps), float(corr), float(m2_fit))
            zs_all.append(jnp.stack(zs))
        returns = {b: (float('nan'), float('nan')) for b in range(N_BENCH)}
        if EVAL_ROLLOUTS:
            aux_traj = rollout_batch(params, jnp.concatenate(zs_all, axis=0), W)
            for b, (reward_fn, label, param) in enumerate(benchmarks):
                rets = np.asarray(reward_fn(jnp.asarray(aux_traj[b * NUM_EVALS:(b + 1) * NUM_EVALS], dtype=jnp.float32), param)).sum(-1)
                returns[b] = (float(rets.mean()), float(rets.std(ddof=1)) if NUM_EVALS > 1 else 0.0)
            if EVAL_DIAG:
                fo, _, _, fa = replay_buffer.sample(next_key(eval_key), N_BIG)
                Bf = big_b(bp, fo)
                S_inv = jnp.linalg.inv(Bf.T @ Bf / N_BIG)
                off = aux_traj.shape[-1] - STATE_DIM      # the observation is the end of aux
                for b, (reward_fn, label, param) in enumerate(benchmarks):
                    ax = jnp.asarray(aux_traj[b * NUM_EVALS:(b + 1) * NUM_EVALS], dtype=jnp.float32)
                    tr, rf = reward_fn(ax, param), reward_fn(fa, param)
                    rh = (big_b(bp, ax[..., off:].reshape(-1, STATE_DIM)) @ (S_inv @ (Bf.T @ rf / N_BIG))).reshape(tr.shape)
                    print(f'DIAG {tag} {label:16s} true {float(tr.sum(-1).mean()):7.1f} r_hat {float(rh.sum(-1).mean()):7.1f} '
                          f'rmse on traj {float(jnp.sqrt(((tr - rh) ** 2).mean())):.3f} | dataset mean r {float(rf.mean()):.3f} '
                          f'rmse {float(jnp.sqrt(((rf - Bf @ (S_inv @ (Bf.T @ rf / N_BIG))) ** 2).mean())):.3f} | '
                          f'last obs {np.round(np.asarray(ax[0, -1, off:]), 2).tolist() if label == TASK else ""}')
                if TASK is not None:
                    b = TASK_IDX
                    ax = jnp.asarray(aux_traj[b * NUM_EVALS:(b + 1) * NUM_EVALS], dtype=jnp.float32)          # state after each step
                    ob, zt = ax[..., off:], jnp.stack(zs_all[b])                                             # (n, T, obs), (n, d)
                    n_, T_ = ob.shape[:2]
                    zz = jnp.repeat(zt, T_, axis=0)
                    hh = L(params['left'], ob.reshape(-1, STATE_DIM))
                    aa = actor_apply(params['actor'], hh, sphere(zz @ W.T))
                    Qp = np.asarray((Fs_ad(params['f'], hh, zz, aa, W).mean(0) * zz).sum(-1)).reshape(n_, T_)
                    rh = np.asarray(((big_b(bp, ob.reshape(-1, STATE_DIM)) @ S_inv) * zz).sum(-1)).reshape(n_, T_)
                    rf = benchmarks[b][0](fa, benchmarks[b][2])
                    sc = math.sqrt(Z_DIM) / float(jnp.linalg.norm(Bf.T @ rf / N_BIG))                            # z = sc * E[r B]
                    rt = sc * np.asarray(benchmarks[b][0](ax, benchmarks[b][2]))
                    G = np.zeros((2, n_, T_))                                                                # G[t] = sum_k gamma^k r(s_{t+1+k})
                    for t_ in range(T_ - 2, -1, -1):
                        G[0, :, t_] = rh[:, t_ + 1] + DISCOUNT * G[0, :, t_ + 1]
                        G[1, :, t_] = rt[:, t_ + 1] + DISCOUNT * G[1, :, t_ + 1]
                    k_ = T_ - 250                                                                            # 0.98^250 < 1%
                    print(f'QCAL {tag} {step} {TASK} Q {Qp[:, :k_].mean():.1f} r_hat_return {G[0, :, :k_].mean():.1f} true_return {G[1, :, :k_].mean():.1f}')
        row = {'stage': STAGE, 'step': step, 'tag': tag}
        if w_fit is not None:
            hold_obs, _, _, hold_aux = replay_buffer.sample(next_key(eval_key), EVAL_N)
            r_hold = benchmarks[TASK_IDX][0](hold_aux, benchmarks[TASK_IDX][2]) / math.sqrt(m2 + 1e-12)
            fe, fc = recon_stats(bp, hold_obs, hold_obs, r_hold, None, w_fit)
            row.update({f'{TASK}_fit_eps': float(fe), f'{TASK}_fit_rew_corr': float(fc)})
        for b, label in enumerate(LABELS):
            row.update({f'{label}_mean': returns[b][0], f'{label}_std': returns[b][1], f'{label}_eps': stats[b][0],
                        f'{label}_rew_corr': stats[b][1], f'{label}_m2': stats[b][2]})
            print(f'{label:16s} return {returns[b][0]:7.1f}  eps {stats[b][0]:.3f}  corr {stats[b][1]:.3f}')
        row['mean_all'] = float(np.mean([returns[b][0] for b in range(N_BENCH)]))
        row['time'] = time.time() - start
        eval_logger.log(row)
        print(f'[{tag}] step {step}: mean {row["mean_all"]:.1f} ({row["time"]:.0f}s)')

    def save(ts, path, latents=None, m2s=None, W=None):
        state = serialization.to_state_dict(jax.device_get({'params': ts.params, 'target': ts.target}))
        if W is not None:   # stage 2: L, F and the actor live in adapter coordinates; pi'(s,z) = pi(L(s), sphere(W z))
            state.update(W=np.asarray(W), checkpoint=CHECKPOINT, b_checkpoint=B_CHECKPOINT)
        if latents is not None:
            state.update(latents=np.asarray(jnp.stack(latents)), m2s=np.asarray(m2s, dtype=np.float64), tasks=[TASK])
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def labeled_set(seed_offset, task_idx=None):   # the states depend on the seed only: the same for every task
        reward_fn, label, param = benchmarks[TASK_IDX if task_idx is None else task_idx]
        sel = np.random.default_rng(SEED * 1000 + seed_offset).choice(replay_buffer.size, size=N_LABELED, replace=False)
        idx = replay_buffer.valid_idx[jnp.asarray(sel)]
        r = reward_fn(replay_buffer.aux[idx], param)
        m2 = float(jnp.mean(r ** 2))
        assert m2 > 0, f'task {label}: reward identically zero on the labeled states'
        print(f'task {label}: m2={m2:.4g}, fraction of non-zero rewards={float((r != 0).mean()):.4f}')
        return replay_buffer.obs[idx], r / math.sqrt(m2), m2

    pre_params, pre_target = load_ckpt(CHECKPOINT)
    print('loaded', CHECKPOINT)
    I_D = jnp.eye(Z_DIM)

    # ══ Stage 0: evaluation of the checkpoint, task correlations ═════════════
    if STAGE == 0:
        idx = replay_buffer.sample_indices(jax.random.PRNGKey(SEED), 100_000)
        aux = replay_buffer.aux[idx]
        R = np.stack([np.asarray(fn(aux, p), dtype=np.float64) for fn, _, p in benchmarks])
        C = np.corrcoef(R)
        with open(f'{LOGS_FOLDER}/task_corr.csv', 'w') as f:
            f.write('task,mean_reward,frac_gt_0.5,' + ','.join(LABELS) + '\n')
            for i, lab in enumerate(LABELS):
                f.write(f'{lab},{R[i].mean():.5f},{(R[i] > 0.5).mean():.5f},' + ','.join(f'{c:.4f}' for c in C[i]) + '\n')
        run_eval(pre_params, I_D, 0, 'ckpt')
        return

    # ══ Optimizers and updates ════════════════════════════════════════════════
    b_lr = method.lr * method.lr_coef
    if method.b_decay_steps > 0:
        b_lr = optax.cosine_decay_schedule(b_lr, method.b_decay_steps)
    opt = {'f': optax.adam(method.lr), 'b': optax.adam(b_lr), 'actor': optax.adam(method.lr)}
    BS = S2_BS if STAGE == 2 else BATCH_SIZE
    OFF_DIAG = 1.0 - jnp.eye(BS)
    N_OFF = OFF_DIAG.sum()

    F_KEYS = ('left', 'f', 'W') if S2_TRAIN_W else ('left', 'f')   # F optimizer group; 'W' only in stage 2 with s2_train_w=1
    T_KEYS = ('left', 'f', 'b', 'W') if S2_TRAIN_W else ('left', 'f', 'b')

    def W_of(params, sd_W):
        return params['W'] if S2_TRAIN_W else sd_W

    def make_state(params, target, key):
        fp = {k: params[k] for k in F_KEYS}
        return TrainState(params=params, target=target, key=key, steps=jnp.zeros((), jnp.int32),
                          opt_state={'f': opt['f'].init(fp), 'b': opt['b'].init(params['b']), 'actor': opt['actor'].init(params['actor'])})

    def sample_batch(rb, key):
        i = rb.sample_indices(key, BS)
        return rb.obs[i], rb.actions[i], rb.obs[i + 1]

    def reduce_F(Fp, z):
        """(2, BS, d) -> (BS, d): mean of the members, lowered by s2_pess times their disagreement on Q = F^T z; and |Q1 - Q2|."""
        dF = Fp[0] - Fp[1]
        dq = (dF * z).sum(-1)
        return Fp.mean(0) - S2_PESS * jax.lax.stop_gradient(jnp.sign(dq))[:, None] * dF, jnp.abs(dq)

    def actor_step(ts, fparams, obs, action, z, W, key, sd, is_task):
        h = jax.lax.stop_gradient(L(fparams['left'], obs))
        if KEEP:
            a_old = jax.lax.stop_gradient(actor_apply(sd.old['actor'], L(sd.old['left'], obs), sphere(z @ sd.W.T)))

        def loss_fn(ap):
            mu = actor_apply(ap, h, sphere(z @ W.T))
            a = truncated_normal(mu, key)
            Fr, gap = reduce_F(Fs_ad(fparams['f'], h, z, a, W), z)
            Q = (Fr * z).sum(-1)
            on_task = lambda x: (x * is_task).sum() / jnp.maximum(is_task.sum(), 1)
            aux = {'q': Q.mean(), 'q_task': on_task(Q), 'q_gap': gap.mean(), 'q_gap_task': on_task(gap)}
            loss = -Q.mean()
            if S2_BC > 0:
                aux['bc'] = ((mu - action) ** 2).mean()
                loss = loss + S2_BC * jax.lax.stop_gradient(jnp.abs(Q).mean()) * aux['bc']
            if KEEP:
                aux['keep_pi'] = (((mu - a_old) ** 2).mean(-1) * (1 - is_task)).mean()
                loss = loss + S2_KEEP_PI * jax.lax.stop_gradient(jnp.abs(Q).mean()) * aux['keep_pi']
            return loss, aux
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params['actor'])
        up, os_a = opt['actor'].update(g, ts.opt_state['actor'], ts.params['actor'])
        return optax.apply_updates(ts.params['actor'], up), os_a, {'actor_loss': loss, **aux}

    def finish(ts, params, os_f, os_b, os_a, key):
        target = {k: jax.tree_util.tree_map(lambda x, y: S2_TAU * x + (1 - S2_TAU) * y, params[k], ts.target[k]) for k in T_KEYS}
        return ts.replace(params=params, target=target, opt_state={'f': os_f, 'b': os_b, 'actor': os_a}, key=key, steps=ts.steps + 1)

    def update_stage1(ts, rb, sd):
        """B only: ortho_coef * orth(B(next_obs)) + lam * L_rec + mu_b * R^B. L, F, the actor and their targets are left unchanged."""
        m, d = method, Z_DIM
        key, kb, kest, kret, krec = jax.random.split(ts.key, 5)
        _, _, next_obs = sample_batch(rb, kb)
        p = ts.params
        metrics = {k: jnp.full((), jnp.nan, jnp.float32) for k in TRAIN_METRICS}
        obs_est = rb.obs[rb.sample_indices(kest, N_EST)]
        z_ret = sphere(jax.random.normal(kret, (BS, d)))   # rb_z='energy': replaced below by Sigma_old w (the ratio in R^B is scale-free)

        def loss_fn(bp):
            Bn = B(bp, next_obs)
            total = jnp.zeros(())
            mt = {}
            if m.ortho_coef > 0:   # fb_tdj.py's orthonormality loss on B(next_obs)
                Cov = Bn @ Bn.T
                o_off = 0.5 * ((Cov * OFF_DIAG) ** 2).sum() / N_OFF
                o_diag = -jnp.diag(Cov).mean()
                total = total + m.ortho_coef * (o_off + o_diag)
                mt.update({'orth_loss': o_off + o_diag, 'orth_loss_diag': o_diag, 'orth_loss_offdiag': o_off})
            if m.lam > 0:
                i = jax.random.randint(krec, (REC_BS,), 0, sd.lab_obs.shape[0])
                if m.rec_readout == 'fixed':
                    err2 = (sd.lab_r[i] - B(bp, sd.lab_obs[i]) @ sd.w_fit) ** 2
                    l_rec = jnp.mean(err2) if not JOINT else jnp.mean(err2, axis=0).sum()   # joint: sum over the tasks, lam for each
                else:   # r_new in span(B_new): unexplained fraction of the least-squares fit on this batch
                    Bl, rl = B(bp, sd.lab_obs[i]), sd.lab_r[i]
                    c = Bl.T @ rl / REC_BS
                    l_rec = 1.0 - c @ jnp.linalg.solve(Bl.T @ Bl / REC_BS + 1e-6 * jnp.eye(d), c) / jnp.mean(rl ** 2)
                total = total + m.lam * l_rec
                mt['new_reward_unexplained_fraction_training'] = l_rec
            if m.mu_b > 0:
                B_new = B(bp, obs_est)
                B_old = jax.lax.stop_gradient(B(sd.old['b'], obs_est))
                sig_old = B_old.T @ B_old / N_EST
                sig_inv = jnp.linalg.inv(sig_old + RIDGE * jnp.eye(d))
                _, _, M = old_family_matrices(B_new, B_old, sig_inv, RIDGE)
                zr = z_ret if m.rb_z == 'sphere' else jax.random.normal(kret, (BS, d)) @ sig_old
                r_b = retention_basis_loss(zr, M, sig_inv)
                total = total + m.mu_b * r_b
                mt['old_rewards_lost_fraction'] = r_b
            B_sg = jax.lax.stop_gradient(Bn)
            eye_diff = B_sg.T @ B_sg / BS - jnp.eye(d)
            eigs = jnp.linalg.eigvalsh(B_sg.T @ B_sg / BS)
            mt.update({'B_norm': jnp.linalg.norm(B_sg, axis=-1).mean(), 'orth_l2': jnp.linalg.norm(eye_diff) / math.sqrt(d),
                       'b_cov_eig_min': eigs[0], 'b_cov_eig_max': eigs[-1], 'total_loss': total})
            return total, mt

        (_, mt), g_b = jax.value_and_grad(loss_fn, has_aux=True)(p['b'])
        up_b, os_b = opt['b'].update(g_b, ts.opt_state['b'], p['b'])
        bparams = optax.apply_updates(p['b'], up_b)
        metrics.update(mt)
        target = {**ts.target, 'b': jax.tree_util.tree_map(lambda x, y: TAU * x + (1 - TAU) * y, bparams, ts.target['b'])}
        return ts.replace(params={**p, 'b': bparams}, target=target, opt_state={**ts.opt_state, 'b': os_b}, key=key,
                          steps=ts.steps + 1), metrics

    def update_stage2(ts, rb, sd):
        """B frozen. F (with L, and W if s2_train_w) by the scalar Q loss (s2_loss=q) or the FB measure loss (s2_loss=fb), then the actor."""
        m, d = method, Z_DIM
        key, kb, kn, ka, kr, ku = jax.random.split(ts.key, 6)
        obs, action, next_obs = sample_batch(rb, kb)
        p = ts.params
        metrics = {k: jnp.full((), jnp.nan, jnp.float32) for k in TRAIN_METRICS}
        B_next = jax.lax.stop_gradient(B(p['b'], next_obs))          # frozen B (target b = b in stage 2)
        z = sphere(jax.random.normal(kr, (BS, d)))
        if S2_GOAL_FRAC > 0:   # as fb_tdj.py; keys folded from kr, so the draws of a run with s2_goal_frac=0 do not change
            perm = jax.random.permutation(jax.random.fold_in(kr, 1), BS)
            goals_z = sphere(B_next[perm])
            if S2_REGION:
                t = jnp.exp(jax.random.uniform(jax.random.fold_in(kr, 4), (BS, 1), minval=math.log(5.0), maxval=math.log(40.0)))
                goals_z = sphere(jax.nn.softmax(t * (goals_z @ sphere(B_next).T) / d, axis=-1) @ B_next)
            z = jnp.where(jax.random.uniform(jax.random.fold_in(kr, 2), (BS, 1)) < S2_GOAL_FRAC, goals_z, z)
        z_t = sd.z_task[None, :]
        if S2_TASK_NOISE > 0:
            z_t = sphere(z_t + S2_TASK_NOISE * jax.random.normal(jax.random.fold_in(kr, 3), (BS, d)))
        is_task = jax.random.uniform(ku, (BS, 1)) < m.multi_task_frac
        z = jax.lax.stop_gradient(jnp.where(is_task, z_t, z))
        is_task = is_task[:, 0].astype(jnp.float32)
        reward = jax.lax.stop_gradient(((B_next @ sd.sigma_inv) * z).sum(-1))
        W_on, W_tg = W_of(p, sd.W), W_of(ts.target, sd.W)
        next_h = L(ts.target['left'], next_obs)
        next_a = jax.lax.stop_gradient(truncated_normal(actor_apply(p['actor'], next_h, sphere(z @ W_on.T)), kn))
        target_F = jax.lax.stop_gradient(Fs_ad(ts.target['f'], next_h, z, next_a, W_tg))     # (P, BS, d)
        target_Fr = reduce_F(target_F, z)[0]                                     # s2_pess=0: mean over the members (fb_tdj.py)
        next_Q = (target_Fr * z).sum(-1)
        target_Q = jax.lax.stop_gradient(reward + DISCOUNT * next_Q)
        target_M = jax.lax.stop_gradient(target_Fr @ B_next.T)
        if KEEP:
            F_old = jax.lax.stop_gradient(Fs_ad(sd.old['f'], L(sd.old['left'], obs), z, action, sd.W))

        def loss_fn(fp):
            Fm = Fs_ad(fp['f'], L(fp['left'], obs), z, action, W_of(fp, sd.W))
            q_loss = (((Fm * z).sum(-1) - target_Q) ** 2).mean(-1).sum(0)
            if S2_LOSS == 'q':
                return q_loss, {'q_loss': q_loss}
            diff = jnp.einsum('pbd,cd->pbc', Fm, B_next) - DISCOUNT * target_M                     # = fb_tdj.py's fb_loss_fn, no orth
            fb_offdiag = 0.5 * ((diff * OFF_DIAG) ** 2).sum() / N_OFF
            fb_diag = -jnp.diagonal(diff, axis1=1, axis2=2).mean() * diff.shape[0]
            fb = fb_offdiag + fb_diag
            out = {'q_loss': jax.lax.stop_gradient(q_loss), 'fb_loss': fb, 'fb_diag': fb_diag, 'fb_offdiag': fb_offdiag}
            if KEEP:   # summed over the members and averaged over the pairs, as fb_offdiag
                dM2 = (jnp.einsum('pbd,cd->pbc', Fm - F_old, B_next) ** 2).mean(-1).sum(0)
                out['keep_f'] = 0.5 * (dM2 * (1 - is_task)).mean()
                return fb + S2_KEEP * out['keep_f'], out
            return fb, out
        fparams = {k: p[k] for k in F_KEYS}
        if S2_FREEZE_F:
            (loss, lm), os_f = loss_fn(fparams), ts.opt_state['f']
        else:
            (loss, lm), g_f = jax.value_and_grad(loss_fn, has_aux=True)(fparams)
            up_f, os_f = opt['f'].update(g_f, ts.opt_state['f'], fparams)
            fparams = optax.apply_updates(fparams, up_f)
        W_new = jax.lax.stop_gradient(W_of(fparams, sd.W))
        actor_p, os_a, am = actor_step(ts, fparams, obs, action, z, W_new, ka, sd, is_task)
        metrics.update(lm)
        metrics.update({'next_Q': next_Q.mean(), 'q_reward': reward.mean(), 'total_loss': loss,
                        'W_rel_change': jnp.linalg.norm(W_new - sd.W) / jnp.linalg.norm(sd.W)})
        metrics.update(am)
        return finish(ts, {**fparams, 'b': p['b'], 'actor': actor_p}, os_f, ts.opt_state['b'], os_a, key), metrics

    update = update_stage1 if STAGE == 1 else update_stage2

    @jax.jit
    def train_chunk(ts, rb, sd):   # the replay buffer is an argument, not a closure constant (5M states)
        return jax.lax.scan(lambda c, _: update(c, rb, sd), ts, None, length=SCAN_LENGTH)

    def train(ts, sd, mid_eval):
        for chunk in tqdm(range(CHUNKS), desc=f'stage {STAGE}'):
            t0 = time.time()
            ts, mt = train_chunk(ts, replay_buffer, sd)
            mt = jax.device_get(mt)
            step = (chunk + 1) * SCAN_LENGTH
            train_logger.log({'stage': STAGE, 'step': step, 'time': float(time.time() - t0), **{k: float(np.mean(mt[k])) for k in TRAIN_METRICS}})
            if EVAL_DENSE_UNTIL > 0 and chunk + 1 > EVAL_DENSE_UNTIL:
                do_eval = (chunk + 1) % EVAL_LATE_EVERY == 0
            else:
                do_eval = EVAL_EACH > 0 and (chunk + 1) % EVAL_EACH == 0
            if do_eval and chunk + 1 < CHUNKS:
                mid_eval(ts, step)
        return ts

    # ══ Stage 1: B ═══════════════════════════════════════════════════════════
    if STAGE == 1:
        ts = make_state(pre_params, pre_target, jax.random.PRNGKey(SEED))
        old = {k: jax.tree_util.tree_map(jnp.copy, pre_params[k]) for k in ('left', 'f', 'b')}
        sig_old_inv = sigma_inv_of(old['b'])
        lab_obs, lab_r, m2 = labeled_set(seed_offset=1)
        z_run = jnp.mean(lab_r[:, None] * b_apply(old['b'], lab_obs), axis=0)
        sd = StageData(old=old, sigma_inv=sig_old_inv, lab_obs=lab_obs, lab_r=lab_r, w_fit=sig_old_inv @ z_run, z_task=sphere(z_run), W=I_D)
        w_task = sd.w_fit
        if JOINT:   # lab_r (N, K), w_fit (d, K): column 0 = tasks=, then joint_tasks=
            more = [labeled_set(1, LABELS.index(t))[1] for t in JOINT]
            B_lab = b_apply(old['b'], lab_obs)
            sd = sd.replace(lab_r=jnp.stack([lab_r] + more, axis=1),
                            w_fit=jnp.stack([w_task] + [sig_old_inv @ jnp.mean(x[:, None] * B_lab, axis=0) for x in more], axis=1))
            print(f'joint stage 1: {[TASK] + JOINT}, lab_r {sd.lab_r.shape}, w_fit {sd.w_fit.shape}')
        if EVAL_BASELINE:
            run_eval(ts.params, I_D, 0, 'baseline', w_task, m2)
        ts = train(ts, sd, lambda t, step: run_eval(t.params, I_D, step, 'mid', w_task, m2))
        z_k = jnp.mean(lab_r[:, None] * b_apply(ts.params['b'], sd.lab_obs), axis=0)
        save(ts, f'{MODEL_DIR}/fb_stage_1_{TASK}.pickle', [z_k], [m2])
        run_eval(ts.params, I_D, STEPS, 'end', w_task, m2)
        return

    # ══ Stage 2: L, F, actor through the adapter, B frozen ═══════════════════
    W_prev = np.eye(Z_DIM)
    if S2_PREV:   # L, F, actor, B and adapter of the previous task's stage-2 model
        with open(S2_PREV, 'rb') as f:
            ck = pickle.load(f)
        W_prev = np.asarray(ck['W'], dtype=np.float64)
        pre_params = {k: jax.tree_util.tree_map(jnp.asarray, serialization.from_state_dict(TEMPLATE[k], ck['params'][k])) for k in ('left', 'f', 'b', 'actor')}
        pre_target = {k: jax.tree_util.tree_map(jnp.asarray, serialization.from_state_dict(TEMPLATE[k], ck['target'][k])) for k in ('left', 'f', 'b')}
        assert B_CHECKPOINT, 's2_prev needs b_checkpoint= (the B of the new task)'
        print('previous stage-2 model:', S2_PREV)
    B0 = pre_params['b']
    B1 = load_ckpt(B_CHECKPOINT)[0]['b'] if B_CHECKPOINT else B0
    obs_ad = replay_buffer.obs[replay_buffer.sample_indices(next_key(stage_key), 200_000)]
    B0a = np.asarray(big_b(B0, obs_ad), dtype=np.float64)
    B1a = np.asarray(big_b(B1, obs_ad), dtype=np.float64)
    if S2_WHITEN:
        ev_, V_ = np.linalg.eigh(B1a.T @ B1a / B1a.shape[0])
        B1 = {**B1, 'whiten': jnp.asarray((V_ / np.sqrt(ev_)) @ V_.T, dtype=jnp.float32)}   # saved with the parameters of b
        msgw = f's2_whiten: Sigma of B before: eig {ev_[0]:.5f}..{ev_[-1]:.3f} (Sigma_1 below: after)'
        print(msgw)
        with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
            file.write(msgw + '\n')
        B1a = np.asarray(big_b(B1, obs_ad), dtype=np.float64)
    n_ad = B0a.shape[0]
    S1_np = B1a.T @ B1a / n_ad
    ev0, ev1 = np.linalg.eigvalsh(B0a.T @ B0a / n_ad), np.linalg.eigvalsh(S1_np)
    rho = 0.0 if S2_RIDGE == 'none' else float(ev0[0]) if S2_RIDGE == 'auto' else float(S2_RIDGE)
    W_np = (B0a.T @ B1a / n_ad) @ np.linalg.inv(S1_np + rho * np.eye(Z_DIM))
    sv = np.linalg.svd(W_np, compute_uv=False)
    resid = np.linalg.norm(B0a - B1a @ W_np.T) / np.linalg.norm(B0a)
    if S2_SV_FLOOR > 0:
        U_, s_, Vt_ = np.linalg.svd(W_np)
        W_np = (U_ * np.maximum(s_, S2_SV_FLOOR)) @ Vt_
    W_np = W_prev @ W_np
    msg0 = (f'Sigma_0 eig {ev0[0]:.4f}..{ev0[-1]:.3f}; Sigma_1 eig {ev1[0]:.4f}..{ev1[-1]:.3f}; s2_ridge={S2_RIDGE} -> rho {rho:.4f}')
    print(msg0)
    with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
        file.write(msg0 + '\n')
    msg = (f'adapter: W = E[B0 B1^T] Sigma1^-1 on {n_ad} states; singular values min {sv.min():.4f} median {np.median(sv):.4f} '
           f'max {sv.max():.4f}; relative residual {resid:.4f}; '
           f'L, F, actor <- {S2_PREV or CHECKPOINT}, B <- {B_CHECKPOINT or CHECKPOINT}')
    print(msg)
    with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
        file.write(msg + '\n')
    W = jnp.asarray(W_np, dtype=jnp.float32)
    if S2_SCRATCH:
        W = I_D
        if (S2_WIDTH, S2_DEPTH) != (F_HIDDEN, 1):   # the checkpoints are loaded: from here on Fs() and actor_apply() use the new sizes
            globals()['f_net'] = ForwardEnsemble(Z_DIM, S2_WIDTH, S2_DEPTH)
            actor_net = SimpleActor(ACTION_DIM, S2_WIDTH, S2_DEPTH)
        fresh = init_params(jax.random.PRNGKey(SEED))
        n_par = {k: sum(x.size for x in jax.tree_util.tree_leaves(fresh[k])) for k in ('left', 'f', 'actor')}
        print(f's2_width={S2_WIDTH}, s2_depth={S2_DEPTH}, parameters: {n_par}')
        pre_params = {k: fresh[k] for k in ('left', 'f', 'actor')}
        pre_target = {k: jax.tree_util.tree_map(jnp.copy, fresh[k]) for k in ('left', 'f')}
        print('s2_scratch: L, F and the actor from a random init, W = I (the adapter line above is not used)')
    params = {**pre_params, 'b': B1}
    target = {'left': pre_target['left'], 'f': pre_target['f'], 'b': B1}
    if S2_TRAIN_W:
        params['W'], target['W'] = W, W
    ts = make_state(params, target, jax.random.PRNGKey(SEED))
    sigma_inv = sigma_inv_of(B1) if S2_RIDGE == 'none' else jnp.asarray(np.linalg.inv(S1_np + rho * np.eye(Z_DIM)), dtype=jnp.float32)
    lab_obs, lab_r, m2 = labeled_set(seed_offset=2)
    z_run = jnp.mean(lab_r[:, None] * b_apply(B1, lab_obs), axis=0)
    start = {k: jax.tree_util.tree_map(jnp.copy, pre_params[k]) for k in ('left', 'f', 'actor')} if KEEP else None
    sd = StageData(old=start, sigma_inv=sigma_inv, lab_obs=lab_obs, lab_r=lab_r, w_fit=jnp.zeros(Z_DIM), z_task=sphere(z_run), W=W)
    print(f'stage 2: s2_scratch={int(S2_SCRATCH)}, s2_bc={S2_BC}, s2_tau={S2_TAU}, s2_bs={S2_BS}, s2_loss={S2_LOSS}, s2_train_w={int(S2_TRAIN_W)}, multi_task_frac={method.multi_task_frac}, s2_goal_frac={S2_GOAL_FRAC}, '
          f's2_keep={S2_KEEP}, s2_keep_pi={S2_KEEP_PI}, s2_task_noise={S2_TASK_NOISE}, s2_sv_floor={S2_SV_FLOOR}, s2_pess={S2_PESS}, s2_region={int(S2_REGION)}, s2_prev={S2_PREV}, s2_freeze_f={int(S2_FREEZE_F)}')
    if EVAL_BASELINE:
        run_eval(ts.params, W, 0, 'baseline')
    ts = train(ts, sd, lambda t, step: run_eval(t.params, W_of(t.params, W), step, 'mid'))
    W_end = W_of(ts.params, W)
    if S2_TRAIN_W:
        sv_end = np.linalg.svd(np.asarray(W_end, dtype=np.float64), compute_uv=False)
        msg = (f'trained adapter at the end: singular values min {sv_end.min():.4f} median {np.median(sv_end):.4f} max {sv_end.max():.4f}; '
               f'|W - W_init| / |W_init| = {float(jnp.linalg.norm(W_end - W) / jnp.linalg.norm(W)):.4f}')
        print(msg)
        with open(f'{LOGS_FOLDER}/info.txt', 'a') as file:
            file.write(msg + '\n')
    save(ts, f'{MODEL_DIR}/fb_multi.pickle', W=W_end)
    run_eval(ts.params, W_end, STEPS, 'end')


if __name__ == '__main__':
    main()
