#!/usr/bin/env python3
"""Stage 2 (f25wfr) along the chain of 4 new tasks, ours1ken vs noret (B of tools/queue_chain_tdj.py). One job per env, arm and seed: the stage-2 runs in a row, each continuing
from the previous one (s2_prev), 25% of z on the current task, nothing for the earlier ones. ours1ken reuses the existing one-task model (models/nt/<env>/f25wfr_<first>_s<k>).
Run name cs_<env>_<arm>_fwd_s<k>, models models/cs/<env>/<arm>_fwd_s<k>/stage<i>_<task>. Usage: python tools/queue_chain_s2_tdj.py ENV[,ENV] [--seeds 1,2,3] [--arms noret,ours1ken]"""
import argparse, os, subprocess, sys
from queue_recon_tdj import NEW_TASKS
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
ap = argparse.ArgumentParser(); ap.add_argument('envs'); ap.add_argument('--seeds', default='1,2,3'); ap.add_argument('--arms', default='noret,ours1ken'); a = ap.parse_args()
for env in a.envs.split(','):
    T = NEW_TASKS[env]
    for k in a.seeds.split(','):
        for arm in a.arms.split(','):
            prev, cmds = '', []
            for i, t in enumerate(T, 1):
                if i == 1 and arm == 'ours1ken':
                    prev = f'models/nt/{env}/f25wfr_{t}_s{k}/fb_multi.pickle'; continue
                b = f'models/rt/{env}_o1/{arm}_{t}_s{k}/fb_stage_1_{t}.pickle' if i == 1 else f'models/ch/{env}/{arm}_fwd_s{k}/stage{i}_{t}/fb_stage_1_{t}.pickle'
                d = f'models/cs/{env}/{arm}_fwd_s{k}/stage{i}_{t}'
                cmds += ['--cmd', f'python fb_onetask_tdj.py stage=2 env_name={env} checkpoint=saved_models/tdj/{env}_s{k}.pickle b_checkpoint={b}' + (f' s2_prev={prev}' if prev else '') +
                         f' tasks={t} steps_per_stage=600000 num_evals=5 seed={k} s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps=50 eval_dense_until=0 model_dir={d}'
                         ' multi_task_frac=0.25 s2_train_w=1 s2_sv_floor=0.5 s2_region=1']
                prev = f'{d}/fb_multi.pickle'
            subprocess.run([sys.executable, Q, 'add', f'cs_{env}_{arm}_fwd_s{k}', '--time', '2:00:00', '--title', f'Chain of 4 new tasks, stage 2 (f25wfr), {env}, B {arm}, seed {k}'] + cmds, check=True)
