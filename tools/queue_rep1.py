#!/usr/bin/env python3
"""Reproduction round 1 of the clean script fb_onetask.py (2026-11-13). 3 seeds (random) per arm, one job = stage 1 then stage 2 (A100 dev).
  A  run, stage 1 mu_q 0, stage 2 p 0.25, 300k          (old: r2_row4 + adapter, run 426 +- 6, others +39)
  B  jump_any, stage 1 mu_q 0, stage 2 p 0.5, 200k       (old: fa2v B + adapter, jump_any ~365, others -27..-68)
  C  run, stage 1 mu_q 0.5 (as r2_row4), stage 2 as A    (separates the code from the mu_q setting)
  D  run, stage 2 only, pretrained B (no b_checkpoint)    (what stage 1 adds)
Common: ortho_coef 100, lam 100, mu_b 300, lr_coef 3, n_labeled 100000, num_evals 5 (defaults of fb_onetask.py, lr_coef passed explicitly).
Runs in models/rep1/<arm>_s<k>[_ft]. Usage: python tools/queue_rep1.py
"""
import subprocess, sys, os
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
PRE = 'models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle'


def s1(task, name, mu_q):
    return (f'python fb_onetask.py stage=1 env_name=walker checkpoint={PRE} tasks={task} mu_q={mu_q} lr_coef=3 eval_rollouts=0 model_dir=models/rep1/{name}')


def s2(task, name, p, steps, b=True, sched=''):
    bc = f'b_checkpoint=models/rep1/{name}/fb_stage_1_{task}.pickle ' if b else ''
    return (f'python fb_onetask.py stage=2 env_name=walker checkpoint={PRE} {bc}tasks={task} multi_task_frac={p} steps_per_stage={steps} {sched}model_dir=models/rep1/{name}_ft')


def add(job, title, cmds):
    subprocess.run([sys.executable, Q, 'add', job, '--time', '1:55:00', '--title', title] + sum([['--cmd', c] for c in cmds], []), check=True)


if __name__ == '__main__':
    RUN_SCHED = 'eval_each_steps=30 eval_dense_until=0 '       # evaluation every 30k updates, as the old run jobs
    for k in (1, 2, 3):
        add(f'rep1_A_s{k}', f'Reproduction A (seed {k}): fb_onetask.py, run, B stage mu_b 300 mu_q 0, then F + actor p 0.25 (300k)',
            [s1('run', f'A_s{k}', 0), s2('run', f'A_s{k}', 0.25, 300000, sched=RUN_SCHED)])
        add(f'rep1_B_s{k}', f'Reproduction B (seed {k}): fb_onetask.py, jump_any, B stage mu_b 300 mu_q 0, then F + actor p 0.5 (200k)',
            [s1('jump_any', f'B_s{k}', 0), s2('jump_any', f'B_s{k}', 0.5, 200000)])
    for k in (1, 2, 3):
        add(f'rep1_C_s{k}', f'Reproduction C (seed {k}): as A with mu_q 0.5 in the B stage (as r2_row4)',
            [s1('run', f'C_s{k}', 0.5), s2('run', f'C_s{k}', 0.25, 300000, sched=RUN_SCHED)])
    for k in (1, 2, 3):
        add(f'rep1_D_s{k}', f'Reproduction D (seed {k}): run, F + actor p 0.25 (300k) from the pretrained B, no B stage',
            [s2('run', f'D_s{k}', 0.25, 300000, b=False, sched=RUN_SCHED)])
