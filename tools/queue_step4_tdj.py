#!/usr/bin/env python3
"""Motivation of the paper, step 4 (user, 2027-01-01): B updated on ONE new task without retention, then F and the actor fine-tuned on ALL z (multi_task_frac=0), 500k updates.
Three of the four tasks per env are the first stage of the sequences sq_<env>_noret_o{1,2,3}_s<k> (tools/queue_sequence_tdj.py); this queues the fourth one, with the same flags.
One job per env, its seeds in a row (about 25 min each on H100). Usage: python tools/queue_step4_tdj.py --seeds 1,2,3"""
import argparse, subprocess, sys
from queue_recon_tdj import NEW_TASKS
from queue_sequence_tdj import ORDERS, Q, one_task_b
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', default='1,2,3'); a = ap.parse_args()
for env in ('walker', 'cheetah', 'quadruped'):
    i, = set(range(4)) - {o[0] for o in ORDERS.values()}
    t, cmds = NEW_TASKS[env][i], []
    for k in a.seeds.split(','):
        cmds.append(f'python fb_onetask_tdj.py stage=2 env_name={env} checkpoint=saved_models/tdj/{env}_s{k}.pickle b_checkpoint={one_task_b(env, "noret", t, k)} tasks={t} steps_per_stage=500000'
                    f' num_evals=5 seed={k} s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1'
                    f' model_dir=models/ft5/{env}/one_{t}_noret_s{k}')
    subprocess.run([sys.executable, Q, 'add', f'ft5_{env}_noret_{t}', '--gpu', 'h100', '--time', '2:00:00', '--title', f'Motivation, step 4: B without retention, then F and policy on all z, {env} {t}, seeds {a.seeds}, 500k']
                   + [x for c in cmds for x in ('--cmd', c)], check=True)
