# Numbers for the paper: where they are, and the settings behind them (2026-12-31)

Every number below comes from a file here that lists its run folders. The raw evaluation logs are on the cluster (`logs/<folder>/eval_log.csv`) and, for the policies, copied to `hpc/nt/` (local, git-ignored).

| Paper item | File | Seeds | Script |
|---|---|---|---|
| Result 1: reward reconstruction, one task (table A) and sequence (table B) | `reconstruction_new_sets.md` | 3, all arms | `tools/new_sets_report.py` |
| Motivation: fine-tuning on the new task only, pretrained B | `policy_new_task_only.md` | 3 | `tools/new_task_only_report.py` |
| Result 2: policy after one new task | `policy_one_task.md` | 3 (old B, ours); **no "no retention" arm** | `tools/one_task_policy_report.py` |
| Result 3: policy after a sequence of 4 tasks, 3 orders | `policy_sequence.md` | 3 for ours, **1 for no retention** | `tools/sequence_report.py 123` |
| Ablation: adapter W fixed / trained, floor | `adapter_ablation.md` | 3 | `tools/paper_extra_tables.py` |
| Return against fine-tuning steps | `finetuning_curve.md` | 3 | `tools/paper_extra_tables.py` |

## Settings
- Models: `fb_onetask_tdj.py`, pretrained FB `saved_models/tdj/<env>_s<seed>.pickle` (2M updates), RND dataset, first 5000 episodes. z dim 50. L: Linear 256. F: 2 parallel members (mean), hidden 1024. B: 256, 256. Actor: 1024.
  Discount .98, target rate .001, batch 1024, Adam 1e-4.
- Stage 1 (B only): 30k updates per task, `lam=100 mu_b=1000 rb_z=energy ortho_coef=1 lr_coef=3` (B learning rate 3e-4, cosine decay), 100k labelled states. No retention: `mu_b=0 rb_z=sphere`.
- Stage 2 (B frozen): L, F, actor and adapter fine-tuned for 500k updates per task from the pretrained model (sequence: from the previous stage), FB loss, no Q loss.
  z = 50% B(s'), 50% uniform; 0% on the new task (`multi_task_frac=0 s2_goal_frac=0.5`): no reward or latent of the task is used in this stage.
- Adapter: F'(s,a,z) = W^T F(s, a, sphere(W z)), pi'(s,z) = pi(s, sphere(W z)). Start: W = E[B_old B_new^T] (Sigma_new + rho I)^-1 on 200k states, rho = smallest eigenvalue of Sigma_old, singular values raised to at least 0.5
  (sequence: multiplied by the W of the previous stage). Trained with F, not by the actor loss.
- Returns: sum of rewards over 1000 steps, mean of the last 5 evaluations (every 20k updates). Error of B: share of the reward energy not explained, held-out states.

## To state in the paper
- New tasks chosen by: TD3 on the true reward at least 150 above the pretrained zero-shot return, error of the pretrained B at least .3, a posture or gait that can be held. The cutoffs were set after seeing the table, with some results of the
  method already known (`docs/decisions.md`, 2026-12-30). quadruped high has no TD3 reference. one_leg_balance was dropped after seeing results, although it passes the criteria.
- walker lie_down is in the reconstruction tables (B hardly learns it) but not in the policy tables: the walker means are over 5 tasks there and 4 here.
- Pretrained returns are one evaluation of 5 episodes per seed; the other columns average 5 evaluations.
- Sequence: ours gets 4 x 500k updates, the old B 500k in all. Compare no retention with ours on seed 1 only.
- "Better on all added tasks" holds for the means, not for each task: no gain on cheetah crawl and quadruped high (one task), walker lf_jump is level with the pretrained model.
- Seeds 2-3 of the adapter ablation were launched after seeing part of seed 1.

## Out of date
`docs/method.md` and `docs/math.md` describe an earlier version (B and F trained together, R^Q, no adapter, no separate stage 2). Do not copy the method from them without checking against `fb_onetask_tdj.py`.
