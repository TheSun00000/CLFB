#!/usr/bin/env python3
"""Retention over a chain of 4 new tasks, B only (stage 1, no episodes). One job per env, arm and seed runs stages 2-4 of the chain in a row; stage 1 of the chain is
the existing one-task B (models/rt/<env>_o1/<arm>_<first>_s<k>). Order = NEW_TASKS (or --order reverse). Each stage starts from, and retains, the B of the previous stage only.
Arms: ours1ken (mu_b 1000, rb_z=energy) and noret (mu_b 0). Run name ch_<env>_<arm>_<fwd|rev>_s<k>, models models/ch/<env>/<arm>_<fwd|rev>_s<k>/stage<i>_<task>.
Since 2026-12-30 the default is the new task sets, run names ch2_..., models models/ch2/..., and stage 1 (from the pretrained model) is run in the same job.
Usage: python tools/queue_chain_tdj.py ENV[,ENV] [--seeds 1,2,3] [--arms noret,ours1ken] [--order fwd]"""
import argparse, os, subprocess, sys
from queue_recon_tdj import NEW_TASKS
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
FLAGS = {'noret': 'lam=100 mu_b=0 rb_z=sphere', 'ours1ken': 'lam=100 mu_b=1000 rb_z=energy'}
ap = argparse.ArgumentParser(); ap.add_argument('envs'); ap.add_argument('--seeds', default='1,2,3'); ap.add_argument('--arms', default='noret,ours1ken'); ap.add_argument('--order', default='fwd', choices=['fwd', 'rev'])
a = ap.parse_args()
for env in a.envs.split(','):
    T = NEW_TASKS[env] if a.order == 'fwd' else NEW_TASKS[env][::-1]
    for k in a.seeds.split(','):
        for arm in a.arms.split(','):
            prev, cmds = f'saved_models/tdj/{env}_s{k}.pickle', []
            for i, t in enumerate(T, 1):
                d = f'models/ch2/{env}/{arm}_{a.order}_s{k}/stage{i}_{t}'
                cmds += ['--cmd', f'python fb_onetask_tdj.py stage=1 env_name={env} checkpoint={prev} tasks={t} {FLAGS[arm]} ortho_coef=1 lr_coef=3 eval_rollouts=0 seed={k} model_dir={d}']
                prev = f'{d}/fb_stage_1_{t}.pickle'
            subprocess.run([sys.executable, Q, 'add', f'ch2_{env}_{arm}_{a.order}_s{k}', '--time', '0:45:00', '--title', f'Chain of {len(T)} new tasks (sets of 2026-12-30), B only, {env}, {arm}, {a.order}, seed {k}'] + cmds, check=True)
