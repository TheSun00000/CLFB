# One-task plan: results for the paper (started 2026-12-16)

## Status (2026-12-16, evening): reconstruction only
User: no policy training for now, check the reconstruction of the reward functions first (too many runs before finding a mistake is
the risk). The policy matrix below (Experiment 1) was cancelled on the cluster (32 jobs) and dropped from the queue; it stays as the plan
for later. Current experiment: `tools/queue_recon.py` / `tools/recon_report.py` (hpc/recon/report.md): the B stage alone (30k updates,
no rollouts) on each study task, arms noret (mu_b 0), ours (mu_b 300), drift (lam 0, mu_b 0: what the stage does to B by itself);
eps / reward correlation of every study task before (pretrained B) and after. Seed 1 first, seeds 2-3 once checked.

Data fixes made first (2026-12-16, verified on the cluster with tools/check_alignment.py, tools/check_replay.py, tools/check_loader.py):
- walker / cheetah: the physics aux files describe obs[i+1]; fb_onetask.py now shifts them so that aux[i] describes obs[i]
  (the built-in rewards stand / run / flip / vel were labelled one step late; the new tasks, computed from obs, were right).
- quadruped (ExORL layout): actions[:, 0] = 0 and actions[i] led to obs[i]; fb_onetask.py and fb_pretrain.py now use actions[i+1]
  for obs[i] -> obs[i+1]. The first quadruped pretraining (job 1993644) had the misaligned actions: cancelled, redone (job 1996541).
- walker / cheetah actions are right as they were (cheetah physics replay: action[t] reproduces obs[t+1]).

Question: a pretrained FB model receives ONE new task. Do the other tasks drop, and does the method prevent it? Goal: tables and figures
ready to start writing, on several environments.

## Where we start
- Walker only so far. Reproduction round 1 of `fb_onetask.py` (2026-11-13, jobs 144917-146889, `tools/queue_rep1.py`) matches the old code:
  run 429 +- 6 (old 426), jump_any 375 +- 3 (old ~365). mu_q 0.5 = mu_q 0. Without the B stage run ends at 323 (< pretrained 345).
- The average over the other tasks hides two opposite effects: transfer (stand +228, flip +313 after run, because the run behaviour also scores
  there, see the TD3 cross matrix) and forgetting (split 947 -> ~680 in every run arm, including ours). Report per task, not only the average.

## Experiment 1: the new-task x old-task matrix (`tools/queue_onetask.py`)
Every task of the study list is the new task in turn; the others are only evaluated. Four arms, each adds one part of the method:

| arm | B | F + actor latents | what it isolates |
|---|---|---|---|
| naive | pretrained | task latent only (p = 1) | plain fine-tuning: the forgetting to fix |
| frand | pretrained | task latent p = 0.5, random otherwise | random latents in the F / actor stage |
| bnoret | B stage, mu_b = 0 | p = 0.5 | re-fitting B to the task without retention |
| ours | B stage, mu_b = 300 | p = 0.5 | the full method |

Defaults of `fb_onetask.py` otherwise (lam 100, ortho 100, mu_q 0, lr_coef 3, 30k B updates, 200k F + actor updates), 3 seeds, 10 episodes per
evaluation. Reported number: mean of the last 3 evaluations, mean +- std over seeds. Step 0 of naive / frand is the pretrained model.
Note: the stage-2 setting (p 0.5, 200k) is the script default, the same for every task; rep1 arm A used p 0.25 and 300k for run.

- walker: 8 tasks x 4 arms x 3 seeds = 96 jobs (`ot_w_*`).
- cheetah: 6 tasks x 4 arms x 3 seeds = 72 jobs (`ot_c_*`); first a smoke test (vel10, naive and ours, seed 1), then the rest.
- Controls (`ot_ctrl_*`, V100): the pretrained model with the inferred latent and with random latents, 20 episodes. A task whose return does not
  depend on the latent cannot show forgetting of the latent; flag those tasks in the table.

Readouts: (1) per old task, change from the pretrained model (forgetting = drop on latent-driven tasks); (2) gain on the new task;
(3) matrix figure new task x old task for naive and ours; (4) summary: mean drop over latent-driven old tasks, per arm.

## Experiment 2: third environment, quadruped
- FB pretraining (`ot_pre_quadruped`, 1M updates, `fb_pretrain.py env_name=quadruped`).
- Then: port quadruped to `fb_onetask.py` (dataset loader, rewards, study list). Built-in rewards (stand, walk, run, jump) are strongly
  correlated (all are upright x something); a study list needs a few more, chosen like walker's (low correlation, B-encodable, learnable).
  This is benchmark design, not a change of the method; to be agreed with the user.

## Later / candidates (not queued)
- Antmaze / pointmaze (goal rewards): a different kind of task; only if time allows.
- Upper bounds: TD3 on each new task (walker done, 2026-11-01; cheetah partly).
- Sensitivity of ours to mu_b (100 / 300 / 1000) and p (0.25 / 0.5 / 0.75) on 2 tasks per env: hyper-parameters of the agreed method.
- Not without the user's yes: any change of the method (losses, latent distributions, anchors).

## Compute
A100 dev (10 jobs, 2 h) first; overflow to qos_gpu_a100-t3 (at most 30 at once, `tools/queue.py`). Eval-only jobs on V100. Since 2026-12-29: training on H100 dev first (docs/decisions.md).
A one-task job takes about 20-30 min.
