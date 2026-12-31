# Decisions

Newest first. One entry per decision: what, why, what else was considered.

## 2026-11-01: retention setting for the continual runs (eps study)
- Decision (recommended, not a default in the script): alpha 0.99, mu_b 300, mu_q 0.5, with ridge=0 and est_same=1, 30k updates per stage. The script defaults are unchanged (alpha 0.5, mu_b 1, mu_q 0.01, ridge 1e-5, est_same 0).
- Why: single task (3 seeds): mu_q 0.5 stops the rise of the other tasks' eps; streams of 4 and 8 tasks: only alpha 0.99 keeps the earlier tasks (alpha 0.5 and 0.9 do not, ridge 1e-5 does not help), mu_b 300 keeps more than 100 over 8 stages, stored latents stay valid; without mu_b the learned tasks are lost, without mu_q the tasks not yet learned stop improving. Evidence: docs/eps_plan.md, runs models/eps/*, tracker family 'eps-study'.
- Limits: eps only (returns not checked), one dataset/environment (walker), 2 seeds per stream configuration, mu_b 1000 and longer streams untested; mu_b 300 + mu_q 0.5 failed the single-task criterion on stand in one of three seeds (+0.032).

## 2026-11-01: `est_same` flag (Sigma_old on the step's own n_est states), default off
- Decision: add `est_same` to `fb_continual_temp.py` (default 0, so earlier runs are unchanged). With 1, Sigma_old^-1 used in T, M and the R^B denominator is re-estimated at every step on the same n_est states as Sigma_theta and A, so that R^B = R^Q = 0 exactly at theta = theta_old.
- Why: with Sigma_old on n_big other states, R^B/R^Q have a noise floor (R^B ~0.07, R^Q ~2000 at n_est=4096) and mu_q alone pushes F off its pretrained values (sanity A2 vs A2f). Not made the default: the retention waves and docs/experiments.md were run without it; the stage-end T (n_big fresh states, Sigma_old on others) still has a ~3% mismatch.
- Evidence: waves s1/s2 in docs/sanity_plan.md. Also new flag `q_loss` (default 1) to allow runs where only mu_b R^B and mu_q R^Q train F and B.

## 2026-11-01: sanity runs with lam=0 before more retention sweeps
- Decision: 12 runs with lam=0, ridge=0, uniform latents (z_task_frac=actor_z_task_frac=0), to see what mu_b and mu_q do alone when theta_new = theta_old (no returns should drop). Also fb_objective=0, and a mode where mu_b R^B + mu_q R^Q is the only loss on F and B (new flag `q_loss=0`, default unchanged).
- Why: R^B / R^Q are not 0 at theta = theta_old with the current estimator (Sigma_old and A on different state batches: R^B -0.10, R^Q ~2400 at n_est=4096), so the earlier waves cannot separate real drift from noise. The ridge=0 decision below was used for wave 4 only, which the user cancelled; the sanity runs use ridge=0 too.
- Not done: fixing the estimator (same batch for Sigma_old and A, or larger n_est); asked to the user.

## 2026-11-01: ridge=0 for the retention runs
With B_new = B_old, R^B should be 0. It is only if the ridge is 0: `old_family_matrices` adds the ridge to Sigma_theta and Sigma_old but not to A, so T != I (R^B floor 0.007 at ridge 1e-5 on a random B). The user chose ridge=0. Applied by passing `ridge=0` explicitly in wave 4 (ret_r0_lam05, ret_r0_lam025, lam 0.5 / 0.25); the default in the script is NOT changed (it is recorded in info.txt and docs/experiments.md of earlier runs). Change the default only on request.

## 2026-10-31: new walker tasks defined on the observation, to test retention
- Decision: add six walker tasks to the benchmark list of `fb_continual_temp.py`: `spin_back`, `kick_r`, `lean_a`, `jump`, `knees_bent`, `split`. Their rewards are functions of the 24-d observation (angles of the 7 bodies, joint and torso velocities), carried in `aux[..., 4:28]` (dataset and rollouts). `tools/task_design.py` has the study and the definitions.
- Reason: the five built-in tasks are all functions of the same 4 physics quantities; B fine-tuned on run encodes all of them (eps 0.29-0.38 -> 0.04-0.14, latent cosine 0.91-1.0 with run), and fitting B on one after run costs run nothing (eps_run 0.037 -> 0.035-0.06). The new tasks have reward correlation ~0 with run and, fitted after run, raise eps_run to 0.11-0.26; fitted before run, their own eps rises from 0.01-0.06 to 0.08-0.18 once run is learned (stand, walk, flip: +0.004-0.025). So they can show what mu_b and mu_q protect.
- Alternatives considered: rewards on the same 4 quantities (backward, crouch, lying): still aligned in B space; `feet_up` (not learnable by B, eps 0.44 after the fit), `lean_b` (redundant with `lean_a`), the left-knee/right-knee variants (redundant with `knees_bent`).
- Evidence: B-only fits on 10k labels, 30k steps (`tools/task_design.py --start/--xfirst`), pretrained and round-4 checkpoints; not yet confirmed on zero-shot returns or on the full method (L_FB, ortho).
- Update 2 (random-latent control): of the six, only split is a genuine latent-driven zero-shot ability of the pretrained model (977 vs 386 with a random latent) that is lost after fine-tuning on run (594 vs 602). The others gain little from the latent. A broader set was designed afterwards (tools/reward_library.py, 54 rewards, matrix in the tracker).
- Update: the zero-shot returns of the round-4 checkpoints on these tasks (eval-only job 1793300) are dominated by the default posture of the policy (no run was trained on the tasks), so they neither confirm nor refute the choice. lean_a is not usable (return 29-978 at the same eps); a task needs to be learned first for its return to say anything.

## 2026-10-31: task list = stand, run, flip + supine, jump_any, kick_l, split, flamingo_r
- Decision: the study uses three built-in walker tasks (stand, run, flip) and five new tasks defined on the observation: supine (torso lying horizontal), jump_any (upward velocity >= 3), kick_l (left hip velocity >= 20 rad/s), split (thighs >= 60 deg apart), flamingo_r (right foot >= 0.35 above the ground, left foot on it). `bench=final` in `fb_continual_temp.py` selects exactly this list.
- Reason: priority on low correlation among the chosen tasks (tolerated 0.3), then distinct skills for the story. Largest |corr| among the new tasks 0.08, between a new task and stand, run or flip 0.19 (supine). Walk and vel8 dropped (0.92 and 1.0 with run).
- Alternatives considered: slide_fast (run's speed without the upright term, 0.25 with run), spin_back (flip reversed, 0.45 with kick_l), kicked_up (0.2 with all three kept tasks, 0.79 with knees_bent), the greedy set of the matrix (r_foot_ahead, toes_down, hips_antiphase, ...: gait-like), lean_a, hop_pose (0.73 with jump_any).
- Evidence: tools/reward_library.py and tools/reward_corr.py (|corr| on 100k dataset states, matrix on the tracker). The three kept tasks are correlated with each other (stand-run 0.88, run-flip 0.77, stand-flip 0.77). Not yet checked for supine, jump_any, kick_l, flamingo_r: B-encodability, reachability by a policy, the random-latent control; split is validated.

## Template
### YYYY-MM-DD: short title
- Decision:
- Reason:
- Alternatives considered:
- Evidence (run folder, notebook, discussion):

## Recorded from the code (date of the decision not known)
### Classical FB with a DDPG actor only
- Decision: the continual script always uses classical FB (actor in the bootstrap) with a DDPG actor, on the full dataset.
- Reason: to be filled from the discussions.

### Fixed rank, no growth of the model
- Decision: rank `d` stays fixed across stages; old latents are carried through `T` instead of storing old models.
- Reason: to be filled.

### Store only d numbers per task
- Decision: keep one latent `z_j` per task, updated by `T` at each stage end.
- Reason: to be filled.

## 2026-11-01 - Retention study (waves 1-3, 12 runs): stop, report
Decision: stop the mu_b / mu_q / actor-fraction sweep after 3 waves without meeting the 'others' target. Keep mu_q = 0.01 (larger values hurt flamingo_r), mu_b 300-1000 and actor_z_task_frac 0.25-0.5 as the best partial setting.
Why: B retention restores eps and the actor fix restores supine, but split stays at 59-70% of pretrained and flamingo_r at 61-85%; the loss is in F/actor for those latents. Details and numbers: docs/retention_plan.md (Log).

## 2026-11-02: retention test for F and the actor, and what may be used
- The retention test is: B fine-tuned on one task (with mu_b / mu_q), then F (Q loss only) and the actor (TD3) trained with the labels of THAT task only plus generic latents, then ALL tasks evaluated (they are test tasks: no labels, latents or rewards of them in training). Joint training on all 8 latents (docs/joint_plan.md part A) is an upper bound, not a retention test.
- Rejected: kd_actor / kd_q (an anchor of pi / Q to the starting model assumes that z keeps its meaning while B changes; kd_q duplicates mu_q). No new loss without a principled derivation.
- Result: training on the task latent alone erases the other tasks (supine 989 -> 24); mixing random latents into the training (p = 0.25-0.5 of the task latent) keeps them when starting from the 8-task stream model (run 286 -> 435, supine / split / flamingo_r / stand kept); from single-task B starts, the random latents must be whitened (Sigma of the single-task B is ill-conditioned) and split / flamingo_r are still partly lost. Recommended for now: stream model start, whitened random latents (`multi_white=1`), p = 0.25. Not a script default (flags). jump_any still drops. Evidence and numbers: docs/joint_plan.md.
- Rejected (2026-11-02, user): `multi_randtask` (random latents E[r B] of threshold rewards on one observation coordinate). It gave the best retention (run 433, jump_any 190 -> 232, kick_l 153 -> 287, nothing dropped) but it assumes the test rewards are thresholds of observation coordinates: a prior on the test functions, hard-coded, which would not exist for visual inputs. The flag stays in `fb_continual_temp.py` but must not be used in reported results. Results kept in docs/joint_plan.md (m20) for the record.

## 2026-11-02: Math tab in the tracker
- The tracker has a Math tab (`tracker/index.html`, section `math`) with the full derivation of the method in LaTeX: notation, reward encoding, FB losses, stage objective (L_rec, T, R^B, R^Q, nu), end of stage, metrics, analysis (suboptimality, ceiling, retention chain, capacity). Source of the analysis part: the LaTeX write-up the user pasted on 2026-11-02.
- Typesetting: MathJax 3.2.2 (SVG output) from cdnjs, because the page may load stylesheets only from Google Fonts (KaTeX needs a CSS file). The text is static HTML in the page, not in the artifact database, so changing it needs a republish.
- Not yet in the tab: the fine-tuning modes (`finetune=...`) and a derivation that R^Q is the exact condition for value preservation.

## 2026-11-02 (night 2): orthonormality of B in the stage, ortho_coef = 100
- Finding: with retention terms (mu_b 300, mu_q 0.5) and ortho_coef 1, Sigma = E[B B^T] collapses in a few directions after a single-task stage (smallest eigenvalue 1e-4 to 3e-3; trace Sigma^-1 600-10000 vs 81 for the pretrained B). Cause: mu_q through L_FB (mu_b alone and L_FB off keep Sigma healthy). Consequence: uniform random latents have a reward energy of 3000+ vs 21-27 for tasks.
- Decision (user): the pipeline is redone with ortho_coef = 100 (Sigma = identity, trace 50, from stage 2 on); the B stages and F + actor tests are in docs/joint_plan.md part D. Cost: slightly less retention of the sparse tasks in B (flamingo_r eps .23 vs .15). Not a script default (flag). The earlier checkpoints (ortho_coef 1) stay in models/eps/ for comparison.
- Random latents for the F + actor phase: whitened (multi_white=1) or uniform both keep the other tasks from the new stream model; use whitened when Sigma may be ill conditioned.

### 2026-11-02: main table, single-task fine-tuning on run (user)
- Decision: the main table compares four methods from the pretrained model on run only (no stream), p = 0.25 in the F / actor phase, ortho_coef 100 wherever B is trained, 3 seeds each: (1) actor only, (2) F + actor with B frozen, (3) B (L_rec) + F + actor without retention (mu_b = mu_q = 0), (4) ours (same with mu_b 300, mu_q 0.5). Stage 1 (B) for rows 3 and 4: L_FB off (fb_objective=0), z_task_frac = actor_z_task_frac = 0, 30k updates; stage 2: finetune=multi, multi_task_frac 0.25, 300k updates, 5 episodes. Whitened latents are dropped (the orthonormality fix made them unnecessary). The old E1 evaluation (finetune=actor, job 1870904) is not in the table. Flag `multi_freeze_f=1` added for row 1. Jobs: tools/queue_rows.py (r2_row1, r2_row2, r2_row3_s1-3, r2_row4_s2-3) and r1_nofb_uni (row 4 seed 1). Table in the Overview tab (database document maintable/single_task).
- H100 (non-dev, 1 h, one run per job): test job 1871918 (scripts/queue/h100_row2.sh, an extra seed of row 2, model r2_row2_h1).

### 2026-11-03: stream table and cheetah table (user)
- Stream table (walker): same four rows as the one-task table, 8 tasks in sequence (supine, kick_l, flamingo_r, split, jump_any, stand, run, flip). Rows 3 and 4: one stream run for B (30k updates per stage, L_FB off, uniform latents, ortho_coef 100, alpha 0.99, mu 0/0 or 300/0.5), then per stage F + actor (finetune=multi, p = 0.25, 200k updates, warm start from the previous stage, B of the stage merged in with tools/merge_ckpt.py); rows 1 and 2 keep the pretrained B. 3 seeds, 10 episodes, final stage. Jobs s2_row*_s1-3 (tools/queue_stream.py).
- Cheetah one-task table: fine-tune on vel10; test tasks vel10Back, vel10, jump, kick_b, spread (|corr| <= 0.05 except vel10/vel10Back -0.42). Only rows 3 and 4 run for now (compute); rows 1 and 2 later (tools/queue_rows_cheetah.py, remove the dropped jobs from the queue first). TD3 bounds c3_td3 (vel10Back rerun c3_td3_vel10Back).
- Eval-only jobs go to V100 dev (tools/queue.py --gpu v100, automatic with eval_ckpt=).

## 2026-11-03: new cheetah pretrained model
`fb_pretrain.py env_name=cheetah num_steps=1000000` (defaults, job 1888243, logs/2026-11-03_10-12-26_FBpretrain-cheetah) copied to `saved_models/fb_agent_cheetah_pre2.pickle` on the cluster. User: use this checkpoint for all cheetah experiments from now on. Zero-shot at 1M (5 evals, noisy): vel10 165, vel10Back 233, flip 402; the old checkpoint had vel10 330, vel10Back 400. All earlier cheetah results (tables, hp sweep) used the OLD checkpoint (`fb_agent_classical_cheetah.pickle`) and must be redone / labelled. Goal now: finetuning on vel10 closer to the optimum (round 1 `tools/queue_cheetah_ft.py r1`: p, lr, spread, bc_coef, F frozen or not; B frozen).

## 2026-11-03: alpha = 0 from now on (cheetah)
User: no `alpha` (atom weight in nu). New B-stage jobs of `tools/queue_cheetah_ft.py` pass `alpha=0` explicitly (nu = uniform sphere only). All cheetah finetune runs up to and including round 5 (ft1-ft5, c4/c5) ran with the script default alpha = 0.5 (not 0.99, which only the walker stream chains used). Nothing was cancelled; the user will say what to do when the running jobs finish.

## 2026-11-03: back to walker, cleaner experiments
- Decision (user): stop cheetah for now. Walker one-task first: stage 1 keeps lam and mu_b only (L_FB off, ortho_coef 100, rec_fixed_w 1, rec_bs 4096, alpha dropped = 0); stage 2 without atoms, mu_q kept but 0 (R^Q in stage 2 not implemented yet). Confirmed fixed flags: stage 1 fb_objective=0 ortho_coef=100 lam=100 rec_fixed_w=1 rec_bs=4096 lr_coef=3 b_cosine=1 steps_per_stage=30000 z_task_frac=0 actor_z_task_frac=0 est_same=1 ridge=0 n_labeled=100000 tasks=run; stage 2 finetune=multi steps_per_stage=300000 z_task_spread=0 multi_task_frac=0.25 lr_coef=1 bc_coef=0. Stream table differs by: 8 stages, alpha 0.99, stage 2 200k updates, num_evals 10 (alpha 0 untested there).
- Cheetah p sweep (see journal): best compromise p 0.5-0.75 with retention.

## 2026-11-03: scope = one-task setup only (user)
Focus only on the one-task setup: a pretrained FB model, one new reward arrives, the goal is to get better on that task without forgetting the old (test) tasks. No stream / multi-stage experiments for now (the walker stream table and the cheetah work stay as they are, not extended).

## 2026-11-03: cross-evaluation of the TD3 optimal policies
- Decision (user): measure how much the optimal policy of task i earns under the reward of task j (20 episodes per policy) before judging gains on other tasks; evals go to V100 dev. Done with `offline_rl_approx.py eval_ckpt=` (job 1908976). Rows are the 8 tasks with a 1M-update TD3 policy; columns also include walk and vel8.

## 2026-12-16: one-task matrix on several environments
- Decision (user): focus on the one-task question (pretrained FB + one new task: do the other tasks drop?), extend beyond walker, produce results to start writing the paper. Plan: docs/onetask_plan.md (4 arms naive / frand / bnoret / ours, every study task as the new task, walker and cheetah, quadruped pretraining).
- Compute (user): A100 dev for up to 10 jobs, beyond that the non-dev A100 QoS (qos_gpu_a100-t3); never H100. Job header now loads arch/a100 (was arch/h100; the jobs ran on the A100 partition gpu_p5 anyway).

## 2026-12-16 (night): pretraining from LLM-FB
- Decision (user): from now on, FB pretraining uses the same script and configuration as LLM-FB ("more stable"). The previous pretrained models
  (fb_pretrain.py: walker 2026-10-29, cheetah pre2, quadruped 2026-12-16_03-30-12 and the pre_o100_* runs) are no longer the base models.
- Which script is to be confirmed: LLM-FB's paper FB is fb_tdj.py (TD-JEPA's FB config: left encoder L, new F / B / actor networks, F mean
  of 2 members, no Q loss, discount 0.98, tau 0.001, 2M updates, first 5000 RND episodes; walker 654 +- 10, cheetah 533, quadruped 536,
  quadruped actions aligned); the older one is fb_jax.py big arch (walker 601 +- 41, same networks as CLFB, quadruped actions misaligned).
- Consequence: fb_onetask.py (B stage, adapter, R^B, L_rec, F + actor stage) is written for fb_pretrain.py's networks and loads its pickles;
  with fb_tdj.py it must be ported to the new networks (encoder L in front of F and the actor, B architecture, F members averaged) and to
  its conventions (reward on the next state at z inference, aux[i] describes obs[i+1]). Not started.

## 2026-12-16 (later): new tasks of the one-task study (fb_onetask_tdj.py)
- walker: run, one_leg_balance, crawl, kick_l; cheetah: vel10 (= run), kick_b, jump, crawl. Each is the new task of its own runs; all
  other evaluated tasks are the protected ones.
- run was added by the user: it is the most obvious task, and the study must show not only learning new tasks but also improving tasks
  the pretrained model already does (walker run 388, cheetah vel10 257 zero-shot, both well encoded by B: corr ~0.7).

## 2026-12-16: stage 1 is B-only (fb_onetask_tdj.py)
- Decision (user): stage 1 updates B only, with ortho_coef * orth(B) + lam * L_rec (new reward) + mu_b * R^B (retention). The Q loss, the F / L update, the actor step and mu_q (R^Q) are removed from stage 1.
- Why: the Q loss used a stop-gradient B (no gradient into B), mu_q was 0, and stage 2 restarts L, F and the actor from the pretrained checkpoint, so stage-1 F / actor training was discarded. It was inherited from fb_continual.py (one joint stage) and from the time mu_q = 0.5 trained F in stage 1. B's gradient is unchanged, so the rt_ seed-1 reconstruction results stay valid (only the random draws differ).
- Stage 1 no longer runs rollouts (eval_rollouts=0 enforced).

## 2026-12-17: energy-weighted R^B is the method
- Decision (user): R^B uses z = Sigma_old w, w ~ N(0, I) (old rewards r = B_old^T w weighted by their energy) instead of z uniform on the sphere. `rb_z` default is now `energy` in fb_onetask_tdj.py; `rb_z=sphere` reproduces the earlier runs (queue_recon_tdj.py passes rb_z explicitly). The free readout (`rec_readout=free`) is NOT adopted (default `fixed`).
- Why: with z on the sphere the cheapest direction to give up is a high-variance one, where the tasks live; the B stage lost exactly the direction the new task shares with the others (tools/rb_diag.py). Energy weighting: cheetah protected d eps ~0.00 (2 seeds) vs +0.12, walker +0.05 vs +0.13, quadruped +0.04..+0.08 vs +0.10..+0.15, new task learned as well (docs/journal.md 2026-12-17).
- Next (user): stage 2 with the ours1ken B (fixed readout + energy z).

## 2026-12-17: working rules on experiments (user)
- Experiments the user asks for are run as asked, without the subagent review. Only experiments Claude proposes itself go to the subagent reviewer.
- Size an experiment to the question: the smallest set of runs that answers it, larger waves only after a first answer (user, on the 80-job uniform-z wave: "why 80 jobs").

## 2026-12-17: stage 2 keeps multi_task_frac = 0.25 (uniform z rejected; decided by the subagent reviewer for the user)
- Uniform z (multi_task_frac 0) fails the rule fixed before the results: ours1kenr new task -117 (walker), -111 (quadruped), -74 (cheetah); with uniform z
  every walker row ends at 282-296 on the new task, i.e. updating B no longer helps. Others: same or slightly better (cheetah +55).
- Framing for the paper: the stage-2 z distribution = the pretraining prior (uniform sphere) mixed with the latents of the tasks given so far
  (z_k = normalized E[r_k B]), weight p = 0.25. Over a sequence of tasks: latent replay of {z_1..z_K}. Same idea as FB pretraining's mix of uniform and
  B-derived z.
- Sensitivity check queued: walker ours1kenr with p = 0.1 and 0.5 (2 seeds x 4 tasks).
- To review (user).

## 2026-12-18: the target is stage 2 on uniform z; p = 0.25 is not the method (user, overrides the 2026-12-17 reviewer decision)
- Setting (user): after deployment a pretrained FB sees one reward. The goal is not to fine-tune on it but to update the system so that the reward is truly
  represented (B spans it and F / actor give its policy) without losing the rewards the FB already represents. Spending 25% of the z on the new task is
  task fine-tuning, not representation.
- Stage 2 should train F and the actor on uniform z (the pretraining prior); the target is that this recovers the new task. The uniform-z gap
  (walker new task 282-296 in every row) is treated as a training issue of F / actor, to be fixed, not as a reason to keep p = 0.25.
- p = 0.25 runs stay in the record as a reference (task-specific fine-tuning), not as the method.

## 2026-12-29: test the full pretraining z mix in stage 2 (user OK)
- Decision: stage 2 may draw z as the pretraining does: half uniform on the sphere, half B(next_obs) with the new B (`s2_goal_frac=0.5`, default 0).
- Why: the 2026-12-18 target "uniform z (the pretraining prior)" left out the B(next_obs) half of that prior. It uses no latent of the new task.
- Status: hypothesis, 8 walker jobs (docs/journal.md 2026-12-29); not adopted as the method yet.

## 2026-12-29: H100 allowed, H100 dev first (user; replaces "never H100" of 2026-12-16)
- Training jobs go to H100 dev when possible, overflow to qos_gpu_h100-t3 (`tools/queue.py`, default `--gpu h100`); eval-only jobs stay on V100 dev.
- Allocation on 2026-12-29 (idracct, project total, until 2027-03-22): H100 3959 of 5000 h used, A100 638 of 2000 h.

## 2026-12-29: stage 2 trains F with the FB loss, B frozen (user)
- Decision: F in stage 2 is trained by the FB measure loss (`s2_loss=fb`), not by the scalar Q loss; B stays frozen; 2M updates (the pretraining length);
  z = 0.5 B(next_obs), 0.5 uniform (`s2_goal_frac=0.5`), i.e. the loss, z mix and length of the pretraining.
- Why (user, from experience): the Q loss alone cannot learn an accurate F. All stage-2 results before this date use the Q loss only.
- Status: script default still s2_loss=q, pass s2_loss=fb explicitly.

## 2026-12-29: scope of the overnight search on stage 2 (user)
- Goal: keep the average return of all tasks and improve the new one, over a sequence of tasks. The new task may get extra attention during its own stage
  (up to 50% of the z batch). Earlier added tasks get NO particular attention: no share of the batch, no stored latent in training; they count as any other task.
- Fixed: B frozen in stage 2; F trained with the FB loss, the Q loss is no longer used; same pretrained models and dataset; stage 1 unchanged.
- Allowed: anything else in stage 2 (z sampling for the new task, a loss keeping F / actor close to the previous model on random z, the adapter, the number of steps).
- Accepted drop: about 5% on the average of the other tasks (~30 points on walker); each earlier added task is reported separately.
- Compute: at most 40 H100 hours for the night.

## 2026-12-30: stage 2 from scratch on the 4-task B (user's experiment)
B with retention learns the 4 new tasks one after the other (stage 1, done), is frozen, then L, F and the actor are trained FROM SCRATCH exactly as LLM-FB trains them on its frozen B
(fb_tdj.py: FB loss, z = 0.5 B(s') + 0.5 uniform, no extra attention to any task, 2M updates). Why (user): this project is then the same setting as LLM-FB, where it works. This replaces the
fine-tuning of the pretrained F through an adapter if it works. The numbers are compared with our own pretrained FB (same data, networks and number of updates, its own B), not with LLM-FB's.

## 2026-12-30: walker without one_leg_balance; new task sets (proposal)
- User: one_leg_balance is removed from the walker set ("a problematic task"), and the tasks of LLM-FB should inspire the sets of every env. The 4-task Bs trained so far contain one_leg_balance:
  they have to be retrained with the new sets (minutes). To be said in the paper: it was dropped after seeing results; by the criteria below it would qualify (it is learnable: 761 with TD3).
- Criteria, none of which uses a result of our method: (1) room: TD3 on the true reward (LLM-FB/results/td3_oracle_2026-12-24.csv, no B involved, 1 seed) minus the zero-shot return of our pretrained FB
  (3 seeds) >= 150; (2) the pretrained B misses the reward (err >= .3); (3) a posture or a gait that can be held, not a momentary velocity peak (kick_l, kick_b, up_vel, jump of cheetah).
- PROPOSED, not decided: walker crawl, walk_backward, splits, lf_jump; cheetah crawl, lf_jump, stand_back, lie_on_back; quadruped spin, sidestep, walk_backward, high (no reference run for high; the three
  others are not in our evaluation yet and their err is not measured).
- Current tasks without room: walker run 396 vs 425. TD3 is a reference, not a strict ceiling (1 seed; quadruped walk 598, below our 675-809).
- DECIDED (user, 2026-12-30): walker crawl, walk_backward, splits, lf_jump, lie_down; cheetah crawl, lf_jump, stand_back, lie_on_back. lie_down passes the three criteria and had been left out of the proposal.
  Left out although they pass: one_leg_balance (user) and one_leg_stand (nearly the same task). Quadruped spin, sidestep, walk_backward, high is PROVISIONAL until the pretrained B's error on the first three is
  measured (compare_b_quad_new); high has no TD3 reference. The cutoffs (150, .3) were set after seeing the table, and results of our method on crawl, high and one_leg_balance were already known.
- Code: NEW_TASKS = the new sets, NEW_TASKS_V1 = the sets of every run before this date (used by the report tools of those runs); LLM-FB's quadruped walk_backward, sidestep, spin, lie_flat are now in
  _utils/llmfb_tasks.py and in the quadruped study list, so later quadruped runs have 4 more evaluated tasks and their mean_all is not comparable with earlier runs.
- Quadruped set confirmed: pretrained B's error is .736 on spin, .470 on walk_backward, .350 on sidestep (compare_b_quad_new, job 682615, seeds 1-3; lie_flat .905 has no room). high still has no TD3 reference.

## 2026-12-30: order of the results (user)
- (1) reward reconstruction, old B vs new B; (2) policies with ONE new task; (3) policies with the SEQUENCE of new tasks. Table of the runs so far in that order: tools/story_tables.py (old task sets) and
  tools/scratch_report_tdj.py. Open: (2) was run with fine-tuning from the pretrained F / actor and 25% of z on the new task (f25wfr, 600k steps), (3) from scratch without extra attention (sc_, 2M steps);
  (2) has no arm without retention.

### 2026-12-31: result 3, the sequence of tasks (user)
- User: a sequence of 4 tasks; for each task B is updated, then pi and F are fine-tuned, then the next task. 3 orders, 3 seeds; baseline = no retention, 1 seed.
- Done with: result 2's fine-tuning at each stage (500k updates, FB loss, no extra attention to any task), each stage continuing from the previous B, F, actor and adapter. Walker without lie_down (B hardly learns it).
- Orders, fixed before any result, with A B C D = the order of NEW_TASKS: o1 = A B C D, o2 = D C B A, o3 = C A D B (no task twice at the same position). The orders were not chosen from returns.
- Read at the end of the sequence (mean of the last 5 evals of the 4th stage), mean of the 3 orders, per env: the 4 new tasks, the 3 earlier ones alone, the never-added tasks; ours vs no retention vs the pretrained model
  (and the old B fine-tuned, ft5_*_pre). The claim 'remembering in B gives better policies on all the added tasks' is supported in an env if ours beats no retention on the 3 earlier tasks AND on the 4 new tasks.
  The baseline has one seed, so ours vs baseline is compared on seed 1 (3 orders), and the 3 seeds of ours give its spread.
