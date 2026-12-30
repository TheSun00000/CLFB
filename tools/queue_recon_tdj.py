#!/usr/bin/env python3
"""Reward reconstruction only, on the LLM-FB fb_tdj checkpoints (fb_onetask_tdj.py stage=1, 2026-12-16). Same design as
tools/queue_recon.py (rp_), prefix rt_:
One job = the B stage (30k updates, eval_rollouts=0: no episodes, only <label>_eps / _rew_corr of every study task at step 0 and at the end).
New tasks = fb_onetask_tdj.NEW_TASKS (walker run, one_leg_balance, crawl, kick_l; cheetah vel10, kick_b, jump, crawl).
Seed k uses the pretrained checkpoint of seed k (saved_models/tdj/<env>_s<k>.pickle), and the same seed for the labelled set and
evaluation draws: within (seed, ortho) every arm starts from the same model and is paired.
Arms (lr_coef 3; stage 1 is B-only):
  noret   lam 100, mu_b 0          ours    lam 100, mu_b 300
  drift   lam 0,   mu_b 0  (control, once per seed: the stage without new task and without retention)
  retain  lam 0,   mu_b 300 (control, once per seed)
  ours1k / ours3k / ours10k   lam 100, mu_b 1000 / 3000 / 10000 (2026-12-16 night: R^B ends ~0.015 while the protected tasks lose
          20-45% of their explained energy, tools/rb_diag.py; does a stronger retention weight close it?)
ortho_coef 0 is allowed (user, 2026-12-16 night: "try with orth_coef = 0").
ortho_coef in {1, 200} (user, 2026-12-16): 1 = pretraining value; 200 = fb_onetask's balance against lam / mu_b (fb_tdj's ortho loss is half
of fb_onetask's). Run name rt_<env>_o<ortho>_<arm>_<task>_s<k>.
Usage: python tools/queue_recon_tdj.py ENV [--seeds 1] [--orthos 1,200] [--arms noret,ours,drift,retain] [--only TASK,...]
"""
import argparse, json, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
QF = os.path.join(os.path.dirname(Q), '..', 'queue', 'experiments.json')
NEW_TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump', 'lie_down'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
             'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}   # = fb_onetask_tdj.NEW_TASKS (quadruped: the 4 worst-encoded tasks at stage 0)
LAM = {'noret': 100, 'ours': 100, 'ours1k': 100, 'ours3k': 100, 'ours10k': 100, 'drift': 0, 'retain': 0}
MU_B = {'noret': 0, 'ours': 300, 'ours1k': 1000, 'ours3k': 3000, 'ours10k': 10000, 'drift': 0, 'retain': 300}
# VARIANTS (2026-12-17, not the method until the user approves): fr = free readout in L_rec, en = energy-weighted z in R^B.
# Arm name = <base><suffix>, e.g. ours1kfr, ours3kfren, noretfr. Diagnosis that motivates them: tools/rb_diag.py (docs/journal.md 2026-12-17).
VARIANTS = {'': ' rb_z=sphere', 'fr': ' rec_readout=free rb_z=sphere', 'en': ' rb_z=energy', 'fren': ' rec_readout=free rb_z=energy'}   # explicit: rb_z default is energy since 2026-12-17


def split_arm(arm):
    for suf in ('fren', 'fr', 'en'):
        if arm.endswith(suf) and arm[:-len(suf)] in LAM:
            return arm[:-len(suf)], suf
    return arm, ''
CONTROLS = ('drift', 'retain')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=list(NEW_TASKS))
    ap.add_argument('--only', default='')
    ap.add_argument('--seeds', default='1')
    ap.add_argument('--orthos', default='1,200')
    ap.add_argument('--arms', default='noret,ours,drift,retain')
    a = ap.parse_args()
    names = {e['name'] for e in json.load(open(QF))['entries']} if os.path.exists(QF) else set()
    for k in [int(s) for s in a.seeds.split(',')]:
        pre = f'saved_models/tdj/{a.env}_s{k}.pickle'
        for o in a.orthos.split(','):
            for task in (a.only.split(',') if a.only else NEW_TASKS[a.env]):
                for arm in a.arms.split(','):
                    if split_arm(arm)[0] in CONTROLS and task != (a.only.split(',') if a.only else NEW_TASKS[a.env])[0]:
                        continue    # lam 0: the task does not matter (the labelled set is unused), one run per (seed, ortho)
                    name = f'rt_{a.env}_o{o}_{arm}_{task}_s{k}'
                    if name in names:
                        continue
                    base, suf = split_arm(arm)
                    cmd = (f'python fb_onetask_tdj.py stage=1 env_name={a.env} checkpoint={pre} tasks={task} lam={LAM[base]} mu_b={MU_B[base]} '
                           f'ortho_coef={o} lr_coef=3 eval_rollouts=0 seed={k} model_dir=models/rt/{a.env}_o{o}/{arm}_{task}_s{k}' + VARIANTS[suf])
                    subprocess.run([sys.executable, Q, 'add', name, '--time', '0:10:00', '--title',
                                    f'Reconstruction (tdj), {a.env}, ortho {o}, new task {task}, {arm} (lam {LAM[base]}, mu_b {MU_B[base]}{VARIANTS[suf]}), seed {k}',
                                    '--cmd', cmd], check=True)
