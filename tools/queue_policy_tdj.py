#!/usr/bin/env python3
"""Policy training (fb_onetask_tdj.py stage=2) on top of the rt_ B stages (tools/queue_recon_tdj.py), prefix pt_ (2026-12-17; user: "once the
reconstruction is good, run the policy training (stage 2)").
One job = stage 2 for one new task: B frozen, L / F / actor = the pretrained nets seen through the adapter W, z = the task latent with
probability multi_task_frac (0.25, decisions.md 2026-11-13), else uniform; 200k updates; returns of every study task (5 episodes) during
training. Rows (B used by stage 2):
  pre      the pretrained B (no B stage; W = I): F + actor only
  <arm>    the B of rt_<env>_o<o>_<arm>_<task>_s<k> (e.g. noret, ours1k, ours1ken, ours1kfren)
Seed k = pretrained checkpoint of seed k, as the B stage. Run name pt_<env>_<row>_<task>_s<k> (B stage at ortho 1 unless --ortho).
Usage: python tools/queue_policy_tdj.py ENV --rows pre,noret,ours1k,ours1kfren [--seeds 1] [--only TASK,...] [--ortho 1] [--ridge auto] [--mtf 0]
--mtf 0 (2026-12-17, user): train on uniform z only, never the task latent; suffix 'u' after the ridge suffix.
--s2loss fb (2026-12-18, user): F trained by the FB measure loss (B frozen, no Q loss), suffix 'fb'; --trainw: the adapter W is trained with F,
suffix 'w'; --goal 0.5 (2026-12-29, user): s2_goal_frac, suffix 'g' (0.5) or 'g<frac>'; --steps N: N updates instead of 200000, suffix 'x<N/200000>'.
--extra "k=v k=v": flags appended to the command, not in the run name (e.g. eval_each_steps, for long runs).
"""
import argparse, json, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
QF = os.path.join(os.path.dirname(Q), '..', 'queue', 'experiments.json')
NEW_TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump', 'lie_down'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
             'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}   # = fb_onetask_tdj.NEW_TASKS

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=list(NEW_TASKS))
    ap.add_argument('--rows', required=True)
    ap.add_argument('--seeds', default='1')
    ap.add_argument('--only', default='')
    ap.add_argument('--ortho', default='1')
    ap.add_argument('--time', default='0:45:00')
    ap.add_argument('--mtf', default='0.25', help="multi_task_frac; 0 = uniform z only (run name gets the suffix 'u')")
    ap.add_argument('--ridge', default='', help="s2_ridge value (auto | number); run name gets the suffix 'r'")
    ap.add_argument('--s2loss', default='q', choices=['q', 'fb'], help="stage-2 loss of F; fb: suffix 'fb'")
    ap.add_argument('--trainw', action='store_true', help="train the adapter W with F; suffix 'w'")
    ap.add_argument('--goal', default='0', help="s2_goal_frac; 0.5 (pretraining mix): suffix 'g'")
    ap.add_argument('--steps', type=int, default=200_000, help="updates; other than 200000: suffix 'x<steps/200000>'")
    ap.add_argument('--extra', default='', help='flags appended to the command (evaluation schedule only: they are not in the run name)')
    a = ap.parse_args()
    names = {e['name'] for e in json.load(open(QF))['entries']} if os.path.exists(QF) else set()
    for k in [int(s) for s in a.seeds.split(',')]:
        pre = f'saved_models/tdj/{a.env}_s{k}.pickle'
        for task in (a.only.split(',') if a.only else NEW_TASKS[a.env]):
            for row in a.rows.split(','):
                suf = '' if not a.ridge else 'r' if a.ridge == 'auto' else 'r' + a.ridge.replace('.', 'p')
                suf += '' if float(a.mtf) == 0.25 else 'u' if float(a.mtf) == 0 else 'm' + a.mtf.replace('.', 'p')
                suf += ('fb' if a.s2loss == 'fb' else '') + ('w' if a.trainw else '')
                suf += '' if float(a.goal) == 0 else 'g' if float(a.goal) == 0.5 else 'g' + a.goal.replace('.', 'p')
                suf += '' if a.steps == 200_000 else 'x' + f'{a.steps / 200_000:g}'.replace('.', 'p')
                name = f'pt_{a.env}_{row}{suf}_{task}_s{k}'
                if name in names:
                    continue
                bck = '' if row == 'pre' else f' b_checkpoint=models/rt/{a.env}_o{a.ortho}/{row}_{task}_s{k}/fb_stage_1_{task}.pickle'
                cmd = (f'python fb_onetask_tdj.py stage=2 env_name={a.env} checkpoint={pre}{bck} tasks={task} multi_task_frac={a.mtf} '
                       f'steps_per_stage={a.steps} num_evals=5 seed={k} model_dir=models/pt/{a.env}/{row}{suf}_{task}_s{k}'
                       + (f' s2_ridge={a.ridge}' if a.ridge else '') + (f' s2_loss={a.s2loss}' if a.s2loss != 'q' else '')
                       + (' s2_train_w=1' if a.trainw else '') + (f' s2_goal_frac={a.goal}' if float(a.goal) else '') + (f' {a.extra}' if a.extra else ''))
                subprocess.run([sys.executable, Q, 'add', name, '--time', a.time, '--title',
                                f'Policy (stage 2, tdj), {a.env}, new task {task}, B = {row}, seed {k}', '--cmd', cmd], check=True)
