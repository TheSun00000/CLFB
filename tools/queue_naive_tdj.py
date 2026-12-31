#!/usr/bin/env python3
"""Baseline of the paper: fine-tune L, F and the actor on the NEW TASK ONLY (user, 2026-12-31), pretrained B, A100 dev.
Same command as the 'old B' arm of result 2 (ft5_*_pre) except multi_task_frac=1: every z of the training is the latent of the new task.
Two runs per job. Usage: tools/queue_naive_tdj.py SEED [SEED ...]"""
import subprocess, sys
TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
         'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
for seed in map(int, sys.argv[1:]):
    for env, tasks in TASKS.items():
        for half, pair in (('a', tasks[:2]), ('b', tasks[2:])):
            ck = f'saved_models/tdj/{env}_s{seed}.pickle'
            cmds = [f'python fb_onetask_tdj.py stage=2 env_name={env} checkpoint={ck} b_checkpoint={ck} tasks={t} steps_per_stage=500000 num_evals=5 '
                    f'seed={seed} s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1 s2_loss=fb multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 '
                    f'eval_dense_until=0 eval_diag=1 model_dir=models/ft5/{env}/one_{t}_naive_s{seed}' for t in pair]
            subprocess.run([sys.executable, 'tools/queue.py', 'add', f'ft5_{env}_naive{half}_s{seed}', '--gpu', 'a100', '--time', '2:00:00', '--title',
                            f'Fine-tuning on the new task only, pretrained B, {env} {"+".join(pair)}, seed {seed}, 500k']
                           + [x for c in cmds for x in ('--cmd', c)], check=True)
