#!/usr/bin/env python3
"""Experiment 1 (2026-12-16): does adding ONE new task to a pretrained FB model make the other tasks drop? Plan: docs/onetask_plan.md.

Every task of the study list is in turn the new task; the other tasks of the list are the old tasks (evaluated, never trained on).
Four arms, each adds one part of the method (fb_onetask.py, defaults otherwise: lam 100, ortho 100, 30k B updates, 200k F + actor updates):
  naive   F + actor fine-tuned on the task latent only (multi_task_frac 1), pretrained B           -> plain fine-tuning
  frand   F + actor, task latent with prob 0.5, random latents otherwise, pretrained B          -> + random latents
  bnoret  B stage without retention (mu_b 0, mu_q 0, lam 100), then F + actor p 0.5              -> + B re-fit
  ours    B stage with retention (mu_b 300, mu_q 0), then F + actor p 0.5                        -> + retention of B
3 seeds (random, in info.txt), 10 episodes per task and evaluation. Step 0 of naive / frand is the pretrained model.
Controls (V100, eval only, 20 episodes): the pretrained model with the inferred task latent and with random latents (eval_z=random).

Usage: python tools/queue_onetask.py walker|cheetah|quadruped|controls [--only TASK,...] [--seeds 1,2,3]
Runs in models/ot/<env>/<arm>_<task>_s<k>[_ft].
"""
import argparse, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
PRE = {'walker': 'models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle',
       'cheetah': 'saved_models/fb_agent_cheetah_pre2.pickle',
       'quadruped': 'models/2026-12-16_02-49-43_FBpretrain-quadruped/fb_agent_latest.pickle'}     # job 1993644
TASKS = {'walker': ['stand', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r'],
         'cheetah': ['vel10Back', 'vel10', 'flip', 'jump', 'kick_b', 'spread'],
         'quadruped': ['stand', 'walk', 'side_l', 'on_side', 'high', 'up_vel']}
ARMS = ['naive', 'frand', 'bnoret', 'ours']
COMMON = 'num_evals=10'


def cmds(env, arm, task, k):
    d = f'models/ot/{env}/{arm}_{task}_s{k}'
    pre = PRE[env]
    s2 = f'python fb_onetask.py stage=2 env_name={env} checkpoint={pre} tasks={task} {COMMON} '
    if arm == 'naive':
        return [s2 + f'multi_task_frac=1 model_dir={d}_ft']
    if arm == 'frand':
        return [s2 + f'multi_task_frac=0.5 model_dir={d}_ft']
    mu_b = 0 if arm == 'bnoret' else 300
    s1 = f'python fb_onetask.py stage=1 env_name={env} checkpoint={pre} tasks={task} mu_b={mu_b} mu_q=0 lr_coef=3 eval_rollouts=0 model_dir={d}'
    return [s1, s2 + f'b_checkpoint={d}/fb_stage_1_{task}.pickle multi_task_frac=0.5 model_dir={d}_ft']


def add(name, title, cs, time='1:55:00', gpu=None):
    import json
    qf = os.path.join(os.path.dirname(Q), '..', 'queue', 'experiments.json')
    if os.path.exists(qf) and any(e['name'] == name for e in json.load(open(qf))['entries']):
        return                                  # already queued (or run): skip
    a = [sys.executable, Q, 'add', name, '--time', time, '--title', title] + sum([['--cmd', c] for c in cs], [])
    if gpu:
        a += ['--gpu', gpu]
    subprocess.run(a, check=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['walker', 'cheetah', 'quadruped', 'controls'])
    ap.add_argument('--only', default='')
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('--arms', default=','.join(ARMS))
    a = ap.parse_args()
    if a.what == 'controls':
        for env in ('walker', 'cheetah'):
            T = ','.join(TASKS[env])
            for z in ('fresh', 'random'):
                add(f'ot_ctrl_{env}_{z}', f'Control: pretrained {env} model, latent {z}, 20 episodes on the study list',
                    [f'python fb_continual_temp.py env_name={env} checkpoint={PRE[env]} tasks={T} bench=final num_evals=20 ridge=0 '
                     f'eval_ckpt={PRE[env]} eval_z={z} model_dir=models/ot/{env}/ctrl_{z}'], time='1:00:00', gpu='v100')
        sys.exit()
    env = a.what
    tasks = a.only.split(',') if a.only else TASKS[env]
    for k in [int(s) for s in a.seeds.split(',')]:          # seed outer, so that the first results cover every task and arm
        for task in tasks:
            for arm in a.arms.split(','):
                add(f'ot_{env[0]}_{arm}_{task}_s{k}', f'One-task matrix, {env}, new task {task}, arm {arm}, seed {k}', cmds(env, arm, task, k))
