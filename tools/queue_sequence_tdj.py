#!/usr/bin/env python3
"""Result 3 (user, 2026-12-31): a sequence of 4 new tasks. For each task: B learns it (stage 1, 30k updates), then L, F, the actor and the adapter are fine-tuned on the
frozen new B (stage 2, 500k updates, FB loss, z = 0.5 uniform + 0.5 B(s'), no extra attention to any task), each stage continuing from the previous one (s2_prev).
Orders of the sets A B C D (NEW_TASKS, walker without lie_down): o1 = A B C D, o2 = D C B A, o3 = C A D B (a task is never twice at the same position).
Arms: ours1ken (B with retention), noret (B without; the baseline, seed 1 only). One job per env, arm, order and seed.
Reused: the B of o1 (models/ch2/<env>/<arm>_fwd_s<k>), the B of every first task (one-task Bs), and, for ours1ken, the policy of the first stage (models/ft5/<env>/one_<task>_ours1ken_s<k>).
Run name sq_<env>_<arm>_<order>_s<k>; models models/sq/<env>/<arm>_<order>_s<k>/{b,pi}<i>_<task>.
Usage: python tools/queue_sequence_tdj.py ENV[,ENV] --seeds 1 [--arms noret,ours1ken] [--orders o1,o2,o3]"""
import argparse, os, subprocess, sys
from queue_recon_tdj import NEW_TASKS
FLAGS = {'noret': 'lam=100 mu_b=0 rb_z=sphere', 'ours1ken': 'lam=100 mu_b=1000 rb_z=energy'}   # as tools/queue_chain_tdj.py
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
ORDERS = {'o1': (0, 1, 2, 3), 'o2': (3, 2, 1, 0), 'o3': (2, 0, 3, 1)}


def one_task_b(env, arm, t, k):
    if t == NEW_TASKS[env][0]:
        return f'models/ch2/{env}/{arm}_fwd_s{k}/stage1_{t}/fb_stage_1_{t}.pickle'
    if (env, t) == ('quadruped', 'high'):
        return f'models/rt/quadruped_o1/{arm}_high_s{k}/fb_stage_1_high.pickle'
    return f'models/ch2/{env}/one_{arm}_s{k}/{t}/fb_stage_1_{t}.pickle'


def commands(env, arm, order, k):
    T = [NEW_TASKS[env][i] for i in ORDERS[order]]
    pre, root = f'saved_models/tdj/{env}_s{k}.pickle', f'models/sq/{env}/{arm}_{order}_s{k}'
    cmds, b, prev = [], '', ''
    for i, t in enumerate(T, 1):
        if i == 1:
            b = one_task_b(env, arm, t, k)
        elif order == 'o1':
            b = f'models/ch2/{env}/{arm}_fwd_s{k}/stage{i}_{t}/fb_stage_1_{t}.pickle'
        else:
            d = f'{root}/b{i}_{t}'
            cmds.append(f'python fb_onetask_tdj.py stage=1 env_name={env} checkpoint={b} tasks={t} {FLAGS[arm]} ortho_coef=1 lr_coef=3 eval_rollouts=0 seed={k} model_dir={d}')
            b = f'{d}/fb_stage_1_{t}.pickle'
        if i == 1 and arm == 'ours1ken':
            prev = f'models/ft5/{env}/one_{t}_ours1ken_s{k}/fb_multi.pickle'
            continue
        d = f'{root}/pi{i}_{t}'
        cmds.append(f'python fb_onetask_tdj.py stage=2 env_name={env} checkpoint={pre} b_checkpoint={b}' + (f' s2_prev={prev}' if prev else '') +
                    f' tasks={t} steps_per_stage=500000 num_evals=5 seed={k} s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=0 s2_goal_frac=0.5'
                    f' eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir={d}')
        prev = f'{d}/fb_multi.pickle'
    return T, cmds


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('envs'); ap.add_argument('--seeds', default='1'); ap.add_argument('--arms', default='noret,ours1ken'); ap.add_argument('--orders', default='o1,o2,o3')
    a = ap.parse_args()
    for k in a.seeds.split(','):
        for order in a.orders.split(','):
            for env in a.envs.split(','):
                for arm in a.arms.split(','):
                    T, cmds = commands(env, arm, order, k)
                    subprocess.run([sys.executable, Q, 'add', f'sq_{env}_{arm}_{order}_s{k}', '--time', '2:00:00', '--title', f'Sequence {" > ".join(T)}, {env}, {arm}, {order}, seed {k}: B then policy fine-tuned 500k per task']
                                   + [x for c in cmds for x in ('--cmd', c)], check=True)
