#!/usr/bin/env python3
"""Overnight search on stage 2 (2026-12-29, scope in docs/decisions.md): sequences of new tasks, F trained with the FB loss, B frozen, no attention
to the earlier added tasks. Run name nt_<env>_<variant>_<seq>_s<k>, seq = 'crawl' or 'crawl-kick_l' (stage 2 of the LAST task of the sequence,
continuing from the stage-2 model of the same variant for the earlier part). Models: models/nt/<env>/<variant>_<seq>_s<k>/fb_multi.pickle.
Usage: python tools/queue_seq_tdj.py ENV VARIANT SEQ[,SEQ] [--seeds 1] [--steps 600000] [--flags "multi_task_frac=0.25 s2_keep=1"] [--b ours|pre]
The B of a sequence: models/rt/<env>_o1/ours1ken_<a>_s<k> (one task), models/nt/<env>/B_<a>-<b>_s<k> (two); stage 1 must be done.
--b pre: the pretrained B is kept (control without stage 1).
"""
import argparse, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
ap = argparse.ArgumentParser()
ap.add_argument('env'); ap.add_argument('variant'); ap.add_argument('seqs')
ap.add_argument('--seeds', default='1'); ap.add_argument('--steps', type=int, default=600_000); ap.add_argument('--every', type=int, default=50)
ap.add_argument('--flags', default=''); ap.add_argument('--b', default='ours', choices=['ours', 'pre']); ap.add_argument('--time', default='1:00:00')
a = ap.parse_args()
for k in a.seeds.split(','):
    for seq in a.seqs.split(','):
        parts = seq.split('-'); last = parts[-1]
        pre = f'saved_models/tdj/{a.env}_s{k}.pickle'
        b = (pre if a.b == 'pre' else f'models/rt/{a.env}_o1/ours1ken_{last}_s{k}/fb_stage_1_{last}.pickle' if len(parts) == 1
             else f'models/nt/{a.env}/B_{seq}_s{k}/fb_stage_1_{last}.pickle')
        prev = '' if len(parts) == 1 else f" s2_prev=models/nt/{a.env}/{a.variant}_{'-'.join(parts[:-1])}_s{k}/fb_multi.pickle"
        cmd = (f'python fb_onetask_tdj.py stage=2 env_name={a.env} checkpoint={pre} b_checkpoint={b}{prev} tasks={last} steps_per_stage={a.steps} '
               f'num_evals=5 seed={k} s2_ridge=auto s2_loss=fb s2_goal_frac=0.5 eval_each_steps={a.every} eval_dense_until=0 '
               f'model_dir=models/nt/{a.env}/{a.variant}_{seq}_s{k} {a.flags}').strip()
        subprocess.run([sys.executable, Q, 'add', f'nt_{a.env}_{a.variant}_{seq}_s{k}', '--time', a.time, '--title',
                        f'Sequence, stage 2 (FB loss), {a.env}, {a.variant}, {seq}, seed {k}', '--cmd', cmd], check=True)
