#!/usr/bin/env python3
"""Motivation of the paper (user, 2027-01-01), everything trained on the NEW TASK ONLY (every z = its latent), 500k updates, A100 dev, two runs per job:
  pionly       only the actor is trained; F and B = the pretrained ones (s2_freeze_f=1, no adapter: W = I)
  (naive       F and the actor, pretrained B: tools/queue_naive_tdj.py, done, 3 seeds)
  noretnaive   B updated on the new task without retention, then F and the actor (same flags as naive, b_checkpoint = the no-retention B)
Usage: tools/queue_motivation_tdj.py ARM SEED [SEED ...]"""
import subprocess, sys
TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
         'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
def noret_b(env, t, s):
    if (env, t) == ('quadruped', 'high'):
        line = next(l for l in open('scripts/queue/sq_quadruped_noret_o2_s1.sh') if l.startswith('python'))
        b = next(x for x in line.split() if x.startswith('b_checkpoint='))[13:]
        assert '_s1/' in b or '_s1' in b; return b.replace('_s1', f'_s{s}')
    first = {'walker': 'crawl', 'cheetah': 'crawl', 'quadruped': 'spin'}[env]
    return f'models/ch2/{env}/noret_fwd_s{s}/stage1_{t}/fb_stage_1_{t}.pickle' if t == first else f'models/ch2/{env}/one_noret_s{s}/{t}/fb_stage_1_{t}.pickle'
arm = sys.argv[1]
for seed in map(int, sys.argv[2:]):
    for env, tasks in TASKS.items():
        for half, pair in (('a', tasks[:2]), ('b', tasks[2:])):
            cmds = []
            for t in pair:
                ck = f'saved_models/tdj/{env}_s{seed}.pickle'
                x = {'pionly': f'b_checkpoint={ck} s2_freeze_f=1 s2_ridge=none s2_train_w=0', 'noretnaive': f'b_checkpoint={noret_b(env, t, seed)} s2_ridge=auto s2_sv_floor=0.5 s2_train_w=1'}[arm]
                cmds.append(f'python fb_onetask_tdj.py stage=2 env_name={env} checkpoint={ck} {x} tasks={t} steps_per_stage=500000 num_evals=5 seed={seed} s2_loss=fb '
                            f'multi_task_frac=1 s2_goal_frac=0.5 eval_each_steps=20 eval_dense_until=0 eval_diag=1 model_dir=models/ft5/{env}/one_{t}_{arm}_s{seed}')
            subprocess.run([sys.executable, 'tools/queue.py', 'add', f'ft5_{env}_{arm}{half}_s{seed}', '--gpu', 'a100', '--time', '2:00:00', '--title',
                            f'Motivation, {arm}, new task only, {env} {"+".join(pair)}, seed {seed}, 500k'] + [y for c in cmds for y in ('--cmd', c)], check=True)
