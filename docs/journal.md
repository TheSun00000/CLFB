# Journal

Newest first. One entry per work session: what was done, what was learned, what comes next.

## 2026-11-01 (evening, autonomous) - fast eps-only retention study
User asked for a much faster test: fine-tune on one task for 30k updates, no rollouts, and look at eps of the 8 tasks only (waves e1-e7, ~270 runs in long multi-command jobs, `tools/queue_eps.py`, report `tools/eps_report.py`, plan and log `docs/eps_plan.md`). Findings: (1) eps of the trained task is at its floor after 10k updates; without retention terms the eps of the other tasks rises (+0.08 to +0.16); (2) mu_q 0.5 (alone or with mu_b 100) removes it on all 8 tasks (3 seeds), for +0.01-0.02 of eps on the trained task; (3) in a stream the default alpha 0.5 does not keep earlier tasks (and the stored latents explode); alpha 0.99 does, and mu_b 300 keeps most of the gain over an 8-task stream, with valid stored latents; ablations: mu_b is what holds the learned tasks, mu_q the unlearned ones. Recommended: alpha 0.99, mu_b 300, mu_q 0.5 (ridge 0, est_same 1). Returns not checked. Tracker: new family 'eps-study' (3 charts per row, stream tables), page and jobs sharding changed (see CLAUDE.md).

## 2026-11-01 (day, autonomous) - sanity study of mu_b / mu_q, waves s1-s3
26 runs (jobs 1807646-55, 1807807-08, 1807955-62, 1808303-08; `tools/queue_sanity.py`, plan and results in `docs/sanity_plan.md`). Findings: (1) with lam=0 and theta=theta_old, R^B and R^Q alone keep B at the pretrained values (eps +-0.03); (2) the estimator had a noise floor (Sigma_old on other states): new flag `est_same=1` removes it (R^Q 2000 -> 160-1050) and the harm of mu_q alone; (3) returns are noisy (control and actor-only repeats differ by 50-200 per task) and B drifts with the pretraining loss alone (eps .3 -> .45 in 200k updates, grows with steps x lr), the actor drifts alone: the single-run retention waves cannot be read at the +-200 level. Tracker: not updated (sanity runs not added; family and describe_jobs branch to write).

## 2026-11-01 (afternoon) - sanity check of mu_b / mu_q
- Wave 4 (ridge=0, lam 0.5 / 0.25, jobs 1807366-67) was a mistake of the user's: cancelled, removed from the queue and from git.
- Check with the real pretrained walker FB nets on real states (float64, local GPU, user-authorized): with ridge=0 and theta_new=theta_old, R^B = 5e-16 and R^Q = 4e-26 if Sigma_old and A use the same states, but R^B = -0.10 and R^Q = 2446 with the training estimator (Sigma_old on n_big=50000 states, A on another n_est=4096 batch). The noise floor falls with n_est (R^Q: 7900 / 2100 / 1100 / 53 for 1k / 4k / 16k / 50k). The R_Q ~1100-1700 logged in the retention waves is of that size: probably mostly estimator noise. Estimator not changed yet.
- 12 sanity runs queued (`tools/queue_sanity.py`): lam=0, ridge=0, z_task_frac=0, actor_z_task_frac=0 (uniform z), 200k updates. A: pretraining loss on, mu_b/mu_q varied; B: fb_objective=0; C: fb_objective=0 q_loss=0 ortho_coef=0 (only mu_b R^B + mu_q R^Q). New flag `q_loss` (default 1) in fb_continual_temp.py. Jobs 1807646-55 submitted, san_C2/C3 queued.

## 2026-11-01 (day) - ridge and wave 4
Explained mu_b / mu_q (R^B on span of B, R^Q on values). Checked R^B(B_new=B_old) with the helpers on synthetic matrices: 0 only at ridge 0. Launched ret_r0_lam05 and ret_r0_lam025 (ridge=0, lam 0.5 / 0.25, af 0.5 mu_b 1000 mu_q 0.01), jobs 1807366-67. Tracker entries not added yet.

## 2026-10-31
- Set up key based `ssh jz`, the one-way sync into `hpc/` and `tools/hpc_status.py` (Slurm status of jobs launched from `scripts/`, timer installed by the user, tracker pushed on demand).
- The tracker now lists the 43 jobs submitted since 2026-10-30 (older jobs removed from the tracker only; nothing was touched on the cluster). Titles and descriptions were derived from the commands and the script docstrings, not from results.
- Oct 30 jobs, in order: frozen-B runs with the task latent (spread 0.2, then 0); critic-oracle upper bounds (first two launches failed on an empty `seed=$s`, relaunched as 1725616); single-reward TD3 with learned reward approximations (cancelled, then 15 minute time limit); fine-tuning comparison of FB (actor, critic, reward_critic) against TD3 references R1 and R2 on walker run with 100k and 10k labeled states (a first submission on task=walk was cancelled, relaunched as 1744592).
- No results have been read yet.
- Read the results of the 20 finished jobs (all single-task, walker run; no continual run yet). E3 (`finetune=reward_critic`, ~438 at 10k labels) is below R2 (TD3 from scratch on the same fine-tuned-B reward, ~485) although the reward fit is identical (held-out corr 0.996). Candidate causes: warm start of F/actor from the pretrained FB, lr 1e-4 vs 3e-4, tau 0.01 vs 0.005, reward scale. Added `reinit_critic=1` (F and actor re-initialised after the reward fit) and `scripts/a100_dev_finetune_ablation.sh` (6 runs: reinit, lr/tau as TD3, both). Submitted 2026-10-31 as job array 1780904 (6 tasks, pending on QOSGrpCpuLimit at submission). Results (walker run, 10k labels, final return, 2 runs each): reinit 446.6/454.1; lr 3e-4 + tau 0.005 438.1/406.7; both 442.7/468.1. Controls: E3 437.8 (1 run), R2 484.6. Only the combination moves toward R2, none reaches it; reward scale and the 50-d Q projection are untested.
- Goal: make L_rec regress B onto the reward as well as `fit_backward_to_reward` (E3 phase 1: held-out eps 0.32 -> 0.004). Differences: readout re-solved vs fixed (`Sigma_old^-1 z_run`), whole D_k vs minibatch 4096, B lr 1e-4 constant vs 3e-4 cosine, joint with L_FB/ortho vs B alone. `fb_continual_temp.py` (copy of fb_continual.py, all new flags off by default) adds `rec_fixed_w`, `rec_bs`, `lr_coef`, `b_cosine` and the eval columns `<task>_fit_{eps,rew_corr}`; `scripts/a100_dev_lrec_vs_fit.sh` has 10 variants (50 min each). Run as array 1782771 (7 min per task). Held-out eps (fresh / fixed readout): E3 phase 1 0.034/0.014; baseline L_rec 0.109/0.616; fixed readout 0.106/0.103; minibatch, lr+cosine: ~0.10; all optimisation choices with L_FB on 0.094/0.091; L_rec only (no L_FB/ortho) 0.03, matches the reference but B loses orthonormality (orth_l2 2-7) and the returns collapse (30-176); lam=100 gives 0.054 at a lower return. So the gap comes from the competing terms, not from the readout, batch or lr. 10k labels also overfit (train 1e-4 vs held-out 0.013+).
- Round 2 of the L_rec study (`scripts/a100_dev_lrec_free.sh`, array 1783403, finished, 13-20 min per job): B driven by L_rec alone (`fb_objective=0 ortho_coef=0`), 30k updates (= the 30k B-only steps of the reference), no rollouts, 10 jobs x 6 commands = 60 runs, 1 h per job. Axes (E3-like = fixed readout, batch 4096, B lr x3 cosine): noise and equivalence (3 E3-like vs 3 references), resolved vs fixed readout (+ cross-fit, n_est, ridge), batch size, lr (x1/x3/x10, cosine or constant), number of labels 1k..100k with references, tasks walk/stand/flip/vel8 with references, and the ortho term back on (0.01, 0.1, 1) as the bridge to L_FB. Criterion: held-out eps (`run_fresh_eps`) close to the reference. Tracker: a job that runs several commands is split into one entry per command (`<jobId>.<i>`), families can declare `plots` (return, eps on a log axis, orth), a `table`, per-panel series (`|`), and reference runs are dashed lines in the color of their partner line.
- Result of the free round (60 runs, run folders 2026-10-31_15-16-38 ... 15-39-44_FBcontinual-walker-run*): with B driven by L_rec alone, the E3-like L_rec (eps 0.030, 3 runs) is equivalent to fit_backward_to_reward (0.032, 3 runs), and so are the resolved readout (0.020), cross-fit, ridge, batch 1024, lr x1/x10 within noise; eps is ~0.05 after 6k updates and flat after 10k; it follows the label count (1k 0.074, 3k 0.041, 30k 0.027) and the task (stand 0.014 ... vel8 0.06). The ortho term at coefficient 1 doubles eps (0.062), L_FB doubles it again (round 1: 0.09-0.11). So L_rec itself is not what is wrong; the competition with ortho and L_FB is. Next: with L_FB on, lam sweep, ortho_coef, B-only prefit (the deleted round-2 script, commit 675925c, had them).
- Round 3 prepared (`scripts/a100_dev_lrec_fb.sh`, not submitted): L_FB and ortho ON, 500k updates, rollouts every 25k (F and actor on uniform z, `z_task_frac=0`), 10 jobs x 2 runs, `--time=2:00:00` (estimate 39-45 min per run from 3.9-4.5 ms/update measured in round 1 plus ~5 min of rollouts). 20 runs: lam sweep 10/30/100/300/1000 (+ the `lam=0` control), ortho_coef 0.1/0.01/0 at lam 100 and 0.1 at lam 10, B-only prefit at lam 10/100/1000, resolved readout, B lr x1 / x3 constant, 100k labels, task walk, lam 100 repeated. Success = eps near the reference (~0.03) with orth_l2 and fb_loss close to the lam=0 control; returns are plotted but are not the target. Tracker: plots eps, return, orth_l2, fb_loss per panel; E3 phase 1 runs appear as dashed eps lines in the new panels.
- Result of round 3 (array 1784926, 20 runs, L_FB and ortho on, 500k updates; folders 2026-10-31_16-50-35 ... 17-34-32_FBcontinual-walker-run*): with 10k labels, fixed-readout L_rec reaches eps 0.04-0.05 at 25k updates, then rises to 0.09-0.14 (train L_rec 0.004: overfitting of the labeled set); with 100k labels eps is 0.033 -> 0.026 at 500k, at the reference (0.032), with orth_l2 0.45 and FB loss -305 (control without L_rec: -312, orth 0.43); the resolved readout at lam 100 is flat at 0.06 but diverges at lam 1000; lower ortho_coef lowers eps and raises orth_l2; prefit gives no lasting gain. Tracker: curves are now sharded over snapshot/curves, curves_1, ... (a document is limited to 262144 bytes) and the snapshot no longer holds the parents of multi-command jobs.
- Results tab redesigned: each family has a question (`description`), a highlighted takeaway (`summary`) and a few curated figures (`figures`: metric, panel, title, one sentence on why it is worth a look), axis labels on every chart, and the table of every run folded at the bottom. Content lives in `EXTRA` in `tools/describe_jobs.py` (pushed to the `families` collection). Rendering was checked locally with headless Chrome on the real data (stub of `window.claude`, see the page test in the session).
- Round 4 prepared (`scripts/a100_dev_return.sh`, not submitted): the return. Best setting so far for eps with L_FB and ortho on: lam 100, 100k labels, fixed readout (eps 0.026; one run). The policy is now pointed at the task (`z_task_frac`, `actor_z_task_frac`, `z_task_spread`; new flag `ztask_bs=4096`: the task latent is re-encoded on a minibatch, the whole 100k set at every step would be far too slow), 500k updates, 20 episodes (`num_evals` default 20 in `fb_continual_temp.py`) every 10k updates, only on the stream task (`eval_stream_only=1`: 5x fewer environments), latent from fresh labels. 10 jobs x 2 runs = 20 runs, ~45 min each: focus 0.5/0.8/1.0, noise 0/0.2/0.5, who sees the task latent (F, actor, B(s) latents), controls without L_rec, lam 30/300, Q-loss weight 0.1/1, Q loss only, prefit + frozen B, 4 repeats of the base (focus 1.0, noise 0.2), the unfocused baseline with the same evaluation. After a prefit with `freeze_b=1` the stage latent is now re-encoded with the fitted B.
- Eval-only mode (`fb_continual_temp.py eval_ckpt=<pickle>`, untested): loads a final checkpoint (`models/<run>/fb_stage_<k>_<task>.pickle`), evaluates every benchmark task zero-shot (latent from fresh labels, 20 episodes) plus the stored latents, writes `logs/<time>_FBeval-*` and exits. Needed because round 4 runs with `eval_stream_only=1` and so has no curve on the other tasks (my choice, to keep an evaluation at 5 s instead of 28 s). `tools/make_eval_script.py <array id>...` writes the sbatch script (pretrained baseline + one command per finished run, 8 per job), `tools/eval_summary.py` turns the synced eval logs into `hpc/eval_all_tasks.csv` and a table by configuration.
- Result of round 4 (array 1788307, 20 runs; folders 2026-10-31_18-57-15 ... 19-37-33_FBcontinual-walker-run*) and of the eval-only job 1789964 (21 checkpoints incl. the pretrained one, all 5 tasks): with L_rec (lam 100), L_FB and ortho on, pointing the policy at the task (z_task_frac 0.5-1.0) lifts the zero-shot return on run from 340 to 431 +- 18 (4 base runs, last 50k updates; E3: 419-438 after 1M), eps 0.05, orth_l2 0.60 (0.43 pretrained). Without L_rec 252-303, lam 30 290, Q-loss weight 1.0 213; focus level / noise / who sees the latent: 395-434, within the noise. Other tasks improve (stand 689 -> 934, flip 513 -> 865, vel8 409 -> 506, walk 700 -> 841) but the unfocused lam-100 run improves stand and flip too, and a control (lam 0, focus 0, 500k) is missing. Tracker: new family 'return-focus' with an all-tasks table (snapshot/eval_all_tasks), 3 curve shards.
- New tasks (hypothesis: the built-in walker tasks share their features, so fine-tuning on run helps the others and retention has nothing to protect; confirmed: after run, eps of stand/walk/vel8/flip falls from 0.29-0.38 to 0.04-0.14). `tools/task_design.py` defines candidate rewards on the observation and measures overlap with run, eps under the pretrained B and under the run-fine-tuned B, and forgetting in both orders with B-only fits. Six tasks added to `fb_continual_temp.py` (`spin_back kick_r lean_a jump knees_bent split`, aux extended with the observation); rewards checked equal to the numpy definitions (max diff 1e-6), rollouts and the extended aux not yet run.
- Eval-only job 1793300 (21 checkpoints, the six new tasks via `eval_labels=`; no error on the new reward path): zero-shot returns pretrained -> 10 focused L_rec runs: split 977 -> 585 (lower in 10/10), knees_bent 460 -> 379 (8/10; base 287), spin_back 196 -> 227, kick_r 85 -> 162, jump 99 -> 115, lean_a 11 -> 358 (very variable). CORRECTION: these returns are not evidence of forgetting. No run was trained on these tasks (eps 0.4-0.8 at every checkpoint), so the returns mostly reflect the policy's default posture: lean_a goes from 29 to 978 between runs at the same eps (the 978 run has the worst eps and 20 identical episodes), split is already 977 +- 19 for the pretrained model with eps 0.47. To test retention, learn X first so that B encodes it, then run, with a random-latent control. The eval table of the tracker has 11 columns.
- Reward design (no training): `tools/reward_library.py` holds 48 new rewards on the observation (leg postures, foot geometry by forward kinematics, instantaneous motion, compounds), `tools/reward_corr.py` evaluates them with the 5 built-ins and the 6 first-study tasks on 100k states and writes the |corr| matrix (`hpc/status/task_corr.json`, tracker family 'Reward design'). 34 of 54 have |corr| <= 0.1 with the built-ins; the correlated ones are about being upright or high. A greedy set of 12 (one per cluster, max pairwise |corr| 0.14): r_foot_ahead, toes_down, squat_deep, hips_antiphase, kick_l, hop_pose, left_only, legs_straight, hips_extended, supine, calm, flamingo_r. The user selects the set.
- Random-latent control (eval-only `eval_z=random`, array 1797265, 21 checkpoints x 11 tasks): the built-in tasks keep a large latent gain (run 430 vs 161 with a random latent after fine-tuning). Of the six new tasks only split is latent-driven in the pretrained model (977 vs 386) and loses it after fine-tuning on run (594 vs 602), so it is the one valid retention task so far; knees_bent 460 vs 425 (default behaviour), spin_back, kick_r, jump, lean_a gain little. My earlier explanation that the 978 lean_a run ignores the latent was wrong (51 with a random latent).
- Task list chosen with the user (priority: low correlation among the chosen tasks, tolerated 0.3; then distinct skills): stand, run, flip + supine, jump_any, kick_l, split, flamingo_r. The four missing rewards were added to `fb_continual_temp.py` (kick_l, jump_any, supine, flamingo_r; `bench=final` selects the list), by reading the code only; the jnp rewards have not been compared numerically with the numpy library yet. The matrix on the tracker underlines the selected list. Constraint noted: nothing involving B(s) is run locally, B work goes to the cluster.
- Queue of experiments (`tools/queue.py`, `tools/queue_final.py`, local `queue/experiments.json`, scripts in `scripts/queue/`) for the final task list: B-only learnability (`tools/b_only_fit.py`, cluster only), TD3 on the true reward of each of the 8 tasks (1M updates, 1 run; the five new rewards were added to `offline_rl_approx.py`, `num_evals` is now a flag), the best setup (lam 100, focus 0.5, noise 0.2, actor focus 1.0) fine-tuned on each task alone (the return on that task during training, then a zero-shot evaluation on all 8 in the same job via `model_dir=` and `bench=final`), and an evaluation of the pretrained and run models. 17 jobs, limit 10 submitted at once, submitted in list order as slots free up.
- 2026-11-01: B-only learnability (job 1800793, logs/2026-11-01_00-01-28_Bonly-learnability): B alone can encode all 8 tasks of the list; with 10k labelled states eps after the fit is <= 0.038 except flamingo_r (0.109), with 100k <= 0.013. Pretrained B: 0.29-0.33 for the built-ins, 0.34 supine, 0.42 jump_any, 0.47 split, 0.67 kick_l, 0.78 flamingo_r. The queue (systemd timer `clfb-queue.timer`, every 3 min) is submitting the rest: TD3 upper bounds (8 runs) and fine-tuning on one task (supine and jump_any running) are in progress. Tracker: B-only table in the family 'Task list: learnability, upper bound, fine-tuning'.
- Added: random default seed and run metadata (job id, git commit, command) in `info.txt` for the four scripts run through Slurm (not yet tested on the cluster); desktop notifications from the status collector; a Results tab with learning curves (mean across runs, band when a configuration has several runs).

## 2026-10-30
- Looked through the repo. Method and flags are documented in the docstring of `fb_continual.py`.
- Created the tracker page, `CLAUDE.md` and this `docs/` skeleton.
- No experiment results recorded yet. Runs are on the HPC; log access to be set up.
- Next: move the key conclusions from the chat project into `docs/method.md` and `docs/decisions.md`.

## 2026-11-01 (night, autonomous) - retention
Fine-tuned FB_run loses supine (-962), flamingo_r (-418), split (-285). 12 runs in 3 waves (jobs 1802637-40, 1803564-67, 1804737-40). Findings: wave 1 mu_b/mu_q alone does nothing for the returns
(actor trained only on z_run); wave 2 actor_z_task_frac 0.5 restores supine, mu_b=1000 restores eps of all tasks, flamingo_r 694; wave 3 mu_q up to 0.1 does not help and hurts flamingo_r.
Open: split stays ~600 (vs 962). Ideas not tried: stored atoms of nu, replay of old latents in the actor loss. Tracker not updated by the script; see docs/retention_plan.md.
Morning 2026-11-01: user stopped all experiments (nothing was running; the autonomous wake-up cron was deleted) and wants to revise what mu_b and mu_q do before more runs.
Tracker: snapshot/jobs and curves pushed, 23 tracking docs + family 'retention' (summary, setup) written; the control ret_af05_nor (job 1803567.0, mu_b=mu_q=0) is not tracked (the retention classifier requires mu_b or mu_q > 0).

## 2026-11-02 (night): F and actor on a frozen B
- Added `finetune=multi` (fb_continual_temp.py): B frozen, F with the Q loss, actor with TD3, latents = tasks of tasks= (prob multi_task_frac) + random ones; flags multi_task_w, multi_bmix, multi_white, batch_size (kd_actor / kd_q exist but were rejected, see docs/joint_plan.md). Cheetah work (3 new tasks in the code) was stopped by the user; four cheetah TD3 jobs cancelled at the user's request.
- Joint training on the 8 latents works (close to the TD3 upper bounds), but it is not a retention test; the retention test (F and actor trained on one task, others only evaluated) shows that the other tasks are erased (supine 989->24). Waves m1-m13, details and numbers in docs/joint_plan.md. Tracker: Updates entry 2026-11-02-joint-fa.
- Later the same night: retention test with random latents (parts B and C of docs/joint_plan.md): whitened random latents (`multi_white=1`) fix the loss of supine for single-task B starts; from the 8-task stream model any random latents at p <= 0.5 keep supine / split / flamingo_r / stand while run goes 286 -> 435. Spectrum of Sigma measured (ill-conditioned only for the single-task B). Cheetah stopped by the user (cheetah code for 3 tasks left in the scripts, unused). m20/m21 were still running when the laptop was shut down.

## 2026-11-02 (day): Math tab
- Added the Math tab to the tracker (first version), checked against `fb_continual.py` (L_FB, orth, Q loss, actor, L_rec, old_family_matrices, retention_basis_loss, R^Q, begin_stage/end_stage) and the LaTeX write-up pasted by the user. Published to the existing tracker URL.
- docs/method.md still holds the short skeleton; the Math tab is now the detailed version. Not rendered/visually checked yet: the user should open the tab and report formulas that break.

## 2026-11-02 (night 2)
- Spectrum of Sigma along the stream and for the single-task checkpoints; orthonormality experiments o1-o3 (ortho_coef, lam, lr_coef, mu_b, mu_q, fb_objective); fix = ortho_coef >= 30, user chose 100. V100 dev tested (works, 2x slower), H100 tried and removed. Pipeline redone with ortho_coef 100 (q1, m23); results in docs/joint_plan.md part D and the tracker Updates entry 2026-11-02-ortho. Open: jump_any and kick_l still drop when other tasks are learned; m23_e / m23_f (single-task B) were running when the session was closed.

## 2026-11-02 (night 3): tracker refresh
- m23_e / m23_f finished (single-task B, ortho 100, with and without random latents). Results in docs/joint_plan.md part D and in the tracker Update 2026-11-02-ortho (section 6). snapshot/jobs (4 shards) and snapshot/curves (7 shards) pushed. The m-waves have no tracking docs (`tools/describe_jobs.py` has no branch for finetune=multi and stops with KeyError on those commands: no individual rows in Experiments / Results for them, only Updates).

## 2026-11-02 (night 4): main table
- Queued the main table (see decisions.md): 8 jobs on A100 dev plus the H100 test job 1871918; all pending at the time of writing (QOSGrpCpuLimit / Priority). Overview tab of the tracker has the table (empty cells until the runs finish; fill with ArtifactData update of maintable/single_task, cells[task] = "mean ± std").

## 2026-11-03: stream and cheetah tables
- Walker stream table done (12 jobs s2_row*): after 8 stages ours keeps supine 986, split 998, flamingo_r 975 and learns stand 936, flip 844, run 370; no retention: supine 666 +- 269, flamingo_r 660; F + actor with B frozen: split 654, flip 605; jump_any / kick_l low for all (57-213). Table in the Overview tab (maintable/stream).
- Cheetah one-task table (rows 3 and 4): ours above no retention on all test tasks (vel10Back 211 vs 98, spread 402 vs 315) but neither beats the pretrained model on vel10 (330; TD3 bound about 280; ends 180-211). Rows 1 and 2 and the vel10Back TD3 bound pending. Bug fixed on the way: cheetah stage-1 checkpoint is fb_stage_1_vel10.pickle (not _run).

## 2026-11-03 (day): cheetah row 4 hyper-parameters, V100 timing
- B-stage sweep (27 configs lam x mu_b x mu_q, eps only, tools/queue_cheetah_hp.py, tools/cheetah_hp_report.py): lam is the main lever for learning vel10 (eps after the stage 0.165 / 0.110 / 0.078 for lam 30 / 100 / 300), mu_b 1000 hurts the target, mu_q 0.1-2 is within noise; Sigma trace 50 everywhere. Retention mainly protects vel10Back (eps 0.39 -> ~0.50 against 0.68-0.82 without). Full pipeline queued for lam/mu_b/mu_q = 300/100/0.5, 300/100/2, 100/100/0.5 (jobs c5_*, 3 seeds).
- V100 vs A100 training time: same job (3 B-stage runs, lam 100, mu_b 300) took 24:38 on V100 (c4v_l100_b300) against 14:32 on A100 (c4_l100_b300): about 1.7x slower. User: keep at most one V100 training job at a time for now.

## 2026-11-03 (cheetah finetuning on vel10, new pretrained model)
- FB pretraining on cheetah (job 1888243, logs/2026-11-03_10-12-26_FBpretrain-cheetah, 1M updates) copied to saved_models/fb_agent_cheetah_pre2.pickle (cluster); vel10 zero-shot 172 +- 74 (20 episodes). User: use it for all cheetah experiments. Two jobs ran on node iam26 where JAX fell back to the CPU (GPU 0%): cancelled with the user's OK, requeued; queue.py header now has --exclude=jean-zay-iam26.
- Rounds (tools/queue_cheetah_ft.py r1..r5, runs models/cheetah_ft/): B frozen F+actor reaches vel10 ~310-340 (p 0.5-1; 20 ep: ft2_fa_p75 322 +- 18, ft1_fa_p100 316 +- 15); actor only worse; bc_coef not used (user). With the B stage (retention) vel10 is lower: 185-250 at p <= 0.75 (variants lr_coef, steps, lam, mu: no clear gain; lr_coef 0.1 single seed 310).
- Clean p sweep with retention (ft5, same B per seed, 3 seeds, last-3 mean): p 0.1 / 0.25 / 0.5 / 0.75 / 0.9 / 1 -> vel10 184 / 194 / 215 / 234 / 247 / 260; vel10Back 249 / 219 / 231 / 188 / 115 / 1; flip 129 / 145 / 307 / 348 / 421 / 383. Sweet spot p 0.5-0.75. All with alpha 0.5 (default); alpha=0 only for jobs launched after the user's request. Earlier p=1 single seed 297-325 was luck.
- Stage 1 raises the reward fit of vel10 (corr 0.63 -> 0.92, eps 0.67 -> 0.11) without hurting other tasks; mu_q only trains F in stage 1 (z' is stop-gradient). User question: is mu_q needed? no clean mu_b-fixed mu_q ablation in the current setup.
- User decision: stop cheetah, go back to cleaner walker experiments (one task first): stage 1 only lam and mu_b (L_FB off, ortho 100, rec_bs 4096, no alpha), stage 2 no atoms, mu_q kept but set to 0 (needs new code in stage 2, not written). Fixed/varying flags listed and confirmed by the user for the one-task table. Nothing queued.

## 2026-11-03 (scope)
- User: focus only on the one-task setup (pretrained FB, one new reward, improve on it without forgetting old tasks). Stream experiments paused. Recorded in docs/decisions.md. Nothing launched.

## 2026-11-03 (TD3 cross matrix, walker)
- User concern: after fine-tuning on run, other tasks also gain return, probably because the run behaviour already scores on them. Check: roll out the TD3 upper-bound policy of each task (8 policies of 2026-11-01, `models/2026-11-01_00-01-28_TD3-walker-<task>/td3_agent_latest.pickle`) for 20 episodes and score the same trajectories with the reward of every benchmark task. New mode `eval_ckpt=a,b,...` of `offline_rl_approx.py` (writes `cross_eval.csv`). Job 1908976 on V100 dev, run folder `logs/2026-11-03_16-30-46_TD3-walker`.
- Result: not diagonal for the built-ins (run policy: stand 913, walk 902, flip 855, split 729, vel8 548, own 469; flip policy: stand 932, walk 902). supine/kick_l/split/flamingo_r policies earn at most 262 on stand, walk, vel8, run, flip. Overlaps among new tasks: split is earned by flamingo_r (992), run (729), flip (674), supine (536). jump_any policy earns stand 761. Tracker: family 'td3-cross' (Results tab), doc snapshot/td3_cross, new figure type `crossheat`. No TD3 policy exists yet for walk, vel8 (columns only), nor for the other new tasks (spin_back, kick_r, lean_a, jump, knees_bent).

## 2026-12-03 (travel: Mac setup)
- User travels with the Mac. Everything tracked was already on GitHub (main and worktree-z-drift). Added `docs/mac_setup.md` (clone path must contain `nazim`, SSH copied by hand, data not in git, queue ownership, launchd), `tools/launchd/` (equivalents of the systemd timers), `travel/` (copy of `queue/experiments.json` and of Claude's auto-memory, 2026-12-03). `tools/sync_from_hpc.sh` falls back to `--stats` when rsync lacks `--info` (macOS). No cluster action.

## 2026-12-16 (Mac, remote): one-task matrix on walker and cheetah, quadruped
- Reproduction round 1 of fb_onetask.py (jobs 144917-146889) analysed: matches the old code (run 429 +- 6 vs 426; jump_any 375 +- 3 vs ~365); mu_q 0.5 = mu_q 0; without the B stage run ends at 323 (< pretrained 345). Split drops 947 -> ~680 in every run arm, ours included.
- Plan docs/onetask_plan.md: every study task as the new task, 4 arms (naive p=1 / frand p=0.5 / bnoret mu_b 0 / ours mu_b 300), 3 seeds, 10 episodes. tools/queue_onetask.py, tools/onetask_report.py (hpc/onetask/report.md).
- Queue: overflow to qos_gpu_a100-t3 beyond the 10 dev jobs (user), arch/a100 in the header. Mac drives the queue now; a submit loop runs in the Claude session.
- Controls (pretrained, inferred vs random latent, 20 ep): walker latent-driven = stand, run, flip, supine, split, flamingo_r (jump_any, kick_l are not); cheetah = vel10Back, vel10, flip (jump, kick_b, spread are not).
- Quadruped: FB pretraining (job 1993644, logs/2026-12-16_02-49-43_FBpretrain-quadruped); tools/quadruped_design.py (job 1993783): the built-ins are nearly the same signal (|corr| stand-jump 0.97, stand-run 0.86); provisional study list stand, walk, side_l, on_side, high, up_vel (|corr| <= 0.43), in fb_onetask.py. To confirm with the user.
- Incident: a push of fb_onetask.py with a NameError (quadruped list before its reward function) crashed 4 jobs that started python during those minutes (1993653, 1993657, 1993658, 1994090); fixed (329d6df), import tested on the cluster, the 4 entries requeued. Lesson: running jobs read the script when each python command starts, so test the import on the cluster before pushing a change to a script that queued jobs use.
- Later (user): no policy training for now, reconstruction of the rewards only. Cancelled the 32 ot_* jobs (with the user's OK) and dropped 132 queued entries. Compared CLFB fb_pretrain.py with LLM-FB fb_jax.py: same FB algorithm (identical update), fb_jax adds options (big arch 2048/1024/trunk, depth, more envs, eval options). Data fixes (see docs/onetask_plan.md, Status): walker/cheetah aux shifted to describe obs[i]; quadruped actions shifted (ExORL). Verified on the cluster (ck_align 1995537, ck_replay 1995694, ck_loader 1996341). Quadruped pretraining redone (1996541). Reconstruction runs rc_* (tools/queue_recon.py): first 6 (walker run/split, cheetah vel10) -> walker: ours keeps old tasks (supine eps +0.07 vs +0.51 without retention after run; +0.06..0.14 vs +0.23..0.32 after split) at nearly the same new-task eps; cheetah: every old task improves after the stage even without retention -> drift control added.
- queue.py: H100 jobs of sibling projects no longer counted against the A100 dev limit.
- Reconstruction round 1 (rc_*, 30 runs, seed 1, unpaired random seeds; hpc/recon/report_rc.md): walker: ours keeps old tasks (mean eps change +0.04 vs +0.20 without retention; worst +0.21 vs +0.50), new task eps 0.058 vs 0.045; drift control (lam 0, mu_b 0) degrades every task by +0.2..+0.6. Cheetah: pretrained B encodes the study tasks poorly (eps 0.66-0.93) and every old task improves after any stage -> not a forgetting test with fb_agent_cheetah_pre2.
- User: run seeds 2-3, retrain cheetah with LLM-FB's big arch, validate every experiment with a subagent first. Subagent review: seeds were random per run (arms unpaired) -> explicit seed=k (prefix rp_), add a retain control (lam 0, mu_b 300) and drift1 (drift at ortho 1); big arch: NO-GO (B's network does not change, no evidence it improves B; the problem is that the pretrained models were trained at ortho_coef 1 while the stage runs at 100, checked in the checkpoints' config) -> instead FB pretraining at ortho_coef 100 for walker, cheetah, quadruped (pre_o100_*), then reconstruction on them (tag o100). Big-arch cheetah not run: to discuss with the user.
- Submitted: walker rp_ (57 jobs, seeds 1-3), pre_o100_{walker,cheetah,quadruped}. Before the o100 reconstructions: compare the pretraining eval_log (rew_corr, eps) with the ortho-1 models (reviewer).

## 2026-12-16 (later): port to fb_tdj.py
- User: pretraining = LLM-FB's fb_tdj.py from now on; port fb_onetask, walker and cheetah first, reuse the LLM-FB checkpoints, pick 3 new test tasks per env from the earlier study tasks and LLM-FB's extra tasks.
- `fb_onetask_tdj.py` (new; fb_onetask.py unchanged): fb_tdj networks (L, B, 2-member F averaged, actor on L(s)) and fixed values (discount 0.98, tau 0.001, z mix with B(next_obs), first 5000 episodes); method terms unchanged. stage=0 = eval only (zero-shot return, eps / corr per task, task_corr.csv). LLM-FB extra tasks copied in `_utils/llmfb_tasks.py` (clashing names: lf_jump). Rollouts scored on the state after each step (as fb_tdj).
- Checkpoints copied to `saved_models/tdj/{walker,cheetah}_s{1,2,3}.pickle` on WORK (FBTDJ-*-tdj runs of 2026-12-11, 2M updates; walker 661/642/658, cheetah 507/509/584 at seeds 1/2/3). `tools/check_tdj_ckpt.py` on the login node: trees and shapes match exactly.
- Subagent review: stage 0 GO; fixed before stage 1/2: save W in fb_multi.pickle, ortho_coef must be given explicitly in stage 1 (see open question 8), fixed stage-2 labeled-set offset. Reviewer's point on selection: stage 1 only helps tasks the pretrained B encodes badly (low corr); a task that B encodes but the policy fails is an F/actor problem.
- Submitted stage-0 evals tdj_eval_{walker,cheetah}_s{1,2,3} (V100 dev, jobs 2004378-2004384).
- Stage-0 results (hpc/tdj/, 3 seeds = 3 checkpoints, 10 episodes): the port reproduces LLM-FB (walker 641 vs 654 there, cheetah 540 vs 533; extra tasks within noise, e.g. walker crawl 294 vs 303, cheetah stand_front 931 vs 931).
  Proposed new tasks (low return, low corr = badly encoded by the pretrained B, max |reward corr| with the 5 standard tasks small):
  walker one_leg_balance (291, corr 0.37, LLM-FB reaches 491), crawl (294, 0.41, LLM-FB 477), kick_l (134, 0.16; no reference for what is achievable);
  cheetah kick_b (186, 0.06), jump (203, 0.39), crawl (179, 0.30) (no reference for what is achievable on any of the three).
- Reconstruction on the tdj checkpoints (user: ortho 1 and 200, reconstruction before any stage 2): tools/queue_recon_tdj.py, prefix rt_, seed 1 first
  (40 jobs: 2 envs x 2 ortho x (4 new tasks x {noret, ours} + {drift, retain})). Subagent review: GO. Smoke test rt_smoke_walker (job 2006057,
  2k updates): 4.8 s / 1000 updates, step-0 eps = stage 0, B covariance eigenvalues 0.58-1.52, no NaN.
  Analysis fixed BEFORE the results (reviewer): protected tasks = tasks other than the new one with baseline eps < 0.7 (saturated ones
  like lie_down, squat, crawl cannot get worse); report per task the change of eps, (eps_end - eps_0) / (1 - eps_0), and rew_corr.
  Forgetting due to the new task = noret - drift; protection = ours - noret; retain - drift = effect of mu_b alone.
- rt_ seed 1 results (hpc/recon/report_rt.md, tools/recon_report_tdj.py; 40 runs, <= 6.5 min each). Mean eps change on protected tasks (baseline eps < 0.7):
  drift control (lam 0, mu_b 0) +0.47 walker / +0.32 cheetah at BOTH ortho 1 and 200 (B moves only under the ortho loss in stage 1; Adam ~ scale-free):
  the orthonormality loss without L_FB erases most of what B encodes. retain (lam 0, mu_b 300): +0.01 at ortho 1, +0.17 / +0.28 at ortho 200.
  ortho 1, ours vs noret: walker crawl +0.10 vs +0.16, kick_l +0.14 vs +0.22, one_leg_balance +0.14 vs +0.28; cheetah jump +0.13 vs +0.11,
  kick_b +0.14 vs +0.15, crawl +0.05 vs -0.02. New tasks are learned in every arm (eps 0.55-0.89 -> 0.01-0.30).
  ortho 200 is worse everywhere (ours +0.19..+0.28). run as new task IMPROVES the walker locomotion tasks (stand / walk / vel8 / flip eps -0.14..-0.24);
  cheetah vel10 at ortho 1: noret -0.09, ours +0.05.

## 2026-12-16 night / 12-17: fixing the reconstruction (user asleep: "fix the reconstruction stuff, once it's good run stage 2")
- Stage 1 is now B-only (decisions.md 2026-12-16). Check job rtchk (cheetah o1 ours vel10): vel10 eps 0.348 -> 0.083, identical to the old run; 1.5 min instead of 4.
- Quadruped: LLM-FB fb_tdj checkpoints (FBTDJ-quadruped-tdj, 2M updates, seeds 1-3) copied to saved_models/tdj/quadruped_s{1,2,3}.pickle, load exactly (tools/check_tdj_ckpt.py). Stage 0 eps (3 seeds): stand .05, run .06-.10, jump .06, on_side .22, side_l .24-.29, walk_back .23-.28, walk .27-.34, up_vel .44-.52, high .56-.58. New tasks = the 4 worst encoded: high, up_vel, walk, side_l. Quadruped rollouts are not ported (eval_rollouts=0 enforced).
- Cheetah sweep (seed 1): mu_b 1k/3k/10k at ortho 1, and noret/3k/10k at ortho 0. A stronger mu_b lowers forgetting only by blocking the new task (o1 ours10k: protected +.01/+.08/+.07/.00, new-task eps crawl .72, jump .12, kick_b .13, vel10 .22).
- ortho 0 without retention: low eps change on both envs (walker protected -.14..+.02, new tasks learned best) BUT B's covariance collapses (eig min 0.000, max 25-40): eps (least-squares readout) does not see it, stage 2 would (Sigma^-1 in the implicit reward). Not a valid fix. ortho 0 with retention keeps the conditioning (eig .04-.1 .. 2-10) but forgets more than at ortho 1 for jump.
- tools/rb_diag.py (per-task retention rho_k = z_k^T M z_k / z_k^T Sigma_old^-1 z_k and generalized eigenvectors of M): with retention, R^B is ~0.002-0.02 under every z weighting (sphere, energy, B(s)) while protected tasks lose 15-28% of their old-span energy for jump/kick_b. Exactly ONE old direction is lost (mu1 .4-.9, the rest ~0); it carries 50-80% of the new task's own z, and the per-task loss correlates +.7..+.87 with alignment to the new task. Cause: the FIXED readout w_fit of L_rec forces B to overwrite its feature along w_fit, destroying the old content of that direction; no mu_b can fix it.
- Variants implemented behind flags (defaults unchanged, NOT adopted; need the user's OK): rec_readout=free (L_rec = unexplained fraction of the least-squares fit of r_new on B_new, i.e. r_new in span(B_new), symmetric with R^B) and rb_z=energy (z = Sigma_old w, w ~ N(0, I), so the cheapest direction to give up is a low-variance one, not the high-variance ones the tasks use).
- Stage-2 smoke (walker, B of rt ours run, 10k updates): runs; adapter singular values .68-1.18.
- Variant wave vf (cheetah, seed 1, ortho 1): noretfr, ours1kfr, ours3kfr, ours1ken, ours3ken, ours1kfren, ours3kfren x 4 tasks + retainen. Subagent review: GO.
  Success rule (fixed BEFORE the results): per new task, new-task eps at the end <= noret's + 0.05 AND protected d eps <= half of ours1k's (fixed readout). One seed: a screen only.
- Variant wave vf result (cheetah s1, o1): rb_z=energy is the fix. ours1ken protected d eps +.001/-.004/-.002/-.035 (crawl/jump/kick_b/vel10; ours1k fixed: +.029/+.131/+.133/+.039), worst task <= +.02, new-task eps .215/.024/.023/.096. ours1kfren: protected -.003/-.004/-.002/-.037, new-task eps .091/.024/.022/.085 (passes the rule on 3/4; vel10 .085 vs noret+.05 = .079). Free readout alone (noretfr, ours1kfr, ours3kfr) = no change vs fixed: the readout hypothesis was wrong, the z weighting of R^B decides which direction is sacrificed. retainen control -.010.
- Next wave: walker s1 (ours1k, ours1ken, ours1kfren, retainen), cheetah s2 (noret, ours1k, ours1ken, ours1kfren, drift, retain, retainen), quadruped s1 (same 7 arms).
- Walker s1 with the energy z: ours1kfren protected +.051/+.057/+.052/-.059 (crawl/kick_l/olb/run; ours1k +.101/+.128/+.129/-.053), worst task +.08 (jump_any) vs +.22-.25; new-task eps .093/.034/.169/.029. Passes the rule (crawl at the limit). Cheetah s2 confirms s1 (ours1ken/fren protected -.005 +- .001 jump, .000 kick_b, -.03 vel10; ours1k +.12/+.13). Queued walker ours3ken/ours3kfren.
- Stage-2 (policy) wave pt_ (tools/queue_policy_tdj.py), subagent GO: walker + cheetah s1, cheetah s2; rows pre (pretrained B, W = I), noret, ours1k, ours1kfren; multi_task_frac .25, 200k updates, 5 episodes. Readout rules fixed before results: mean of the last 5 evals; retention judged on the mean return over the other tasks; per-task gaps < ~150 = noise; read the adapter line (singular values, residual) and the step-0 baseline first.
- mu_b 3k/10k with the energy z: walker 3k = 1k (protected +.05, a floor; 10k blocks crawl, eps .74); quadruped 3k halves the rest (high +.025, up_vel +.05) but slows the new task (high eps .45 vs .37, up_vel .08 vs .03). Quadruped 1k: ours1ken/fren +.04..+.08 vs ours1k +.10..+.15, noret +.13..+.32.
- Stage-2 (pt_) results, mean of the last 5 evals, "others" = mean return over the other study tasks, change vs the pretrained zero-shot (one seed unless n=2; gaps < ~50 on others / ~150 per task = noise):
  walker (n=1)  new task end (pre / noret / ours1k / ours1kfren); others change
    run    386 / 410 / 437 / 429;  -30 / -53 / -3 / -5
    olb    276 / 230 / 214 / 563;  -47 / -70 / -79 / -47
    crawl  435 / 770 / 718 / 738;  -49 / -127 / -96 / -67
    kick_l   9 / 364 /  27 / 196;  -63 / -11 / -40 / -41
  cheetah (n=2 except noret crawl, ours1k/fren jump: n=1)
    vel10  353 / 401 / 290 / 300;  -17 / +10 / +16 / +10
    kick_b 120 / 405 /  82 / 125;  -88 / -85 / -33 / -64
    jump   238 / 320 / 293 / 307;  -99 / -88 / -47 / +6
    crawl  222 / 709 / 208 / 496;  -13 / -11 / -64 / -374  (ours1kfren: q_loss diverges 2.1k -> 6.8k in BOTH seeds; no other run does)
  Reading: F + actor training alone ('pre') already costs 13-99 on the others. The better reconstruction of ours1kfren does not carry over cleanly to returns: walker it keeps the others best on run/olb/crawl and learns olb best, but noret learns kick_l / kick_b / crawl (cheetah) much better; cheetah crawl ours1kfren diverges in stage 2. Suspected cause: with the free readout B gains a genuinely new direction that the old B has no counterpart for, so the adapter W = E[B0 B1^T] Sigma1^-1 is near-singular (min sv .006-.05; .5-.76 for ours1k), the pretrained F (seen through W) cannot represent that part of the reward, and its TD error grows. Noret has an even worse W (median sv .2-.6, residual .75-.9) yet stage 2 is stable there: open.
- Stage 2 with the ours1ken B (walker s1, cheetah s1/s2): cheetah jump best of all rows (others -21, new 308); cheetah crawl s1 COLLAPSES (others 505 -> 18): its B1 has a zero-variance direction (cov eig min 0.0000), W max singular value 131, stage-2 q_loss 1.2M from the first log (others ~2-3k), mean implicit reward -7.9 (others ~0.7): Sigma1^-1 explodes the reward and W. Walker diagnostic: with the energy z the B stage drops the same old direction (mu ~ 1) whatever the new task (lf_jump .21, jump_any .12, flip .11 lose) = the walker +.05 floor (capacity: d = 50 is full).
- Proposal s2_ridge (flag, default none): invert Sigma1 + rho I in W and in the stage-2 reward, rho = lambda_min(Sigma0) ('auto'). Subagent: GO with fixes (control s2_ridge=0 = same Sigma1 in W and reward without ridge, since the default path uses two different Sigma1 estimates; drop fren s2; fren s1 kept as exploratory, EXPECT NO FIX: its divergence looks like bootstrap overestimation, next_Q 480 -> 1054 with flat reward). Refuted if ours1kenr crawl still collapses (others < ~150) with W max sv <= 2. Root cause is in the B stage (one direction zeroed); a variance floor there is the long-term fix (not run).
- Ridge wave result (s2_ridge=auto, rho = lambda_min(Sigma0)): cheetah crawl ours1kenr others -98, new 464 (2 seeds; without ridge -274 / 183, W max sv 38-131 -> 1.34); control ours1kenr0 (shared Sigma1, rho 0) collapses (-387): the ridge is the fix (hypothesis not refuted). ours1kfrenr crawl: others -49 but new 106: the fren crawl gain was an artefact of the unstable stage 2. jump ours1kenr -14 / 298 (= without). prer jump: others +4 (pre without ridge -99; n=1). Walker s1 ours1ken (no ridge): others +6/-21/-26/-80 (run/kick_l/olb/crawl), best or near-best of all rows; new 437/100/346/722.
- Clean-table wave (subagent GO with fixes): stage 2 with s2_ridge=auto for ALL rows (pre, noret, ours1k, ours1ken), walker s1-2, cheetah s1-2. Walker s2 B stages first (rt_ noret, ours1k rb_z=sphere, ours1ken) + plain pt_walker_pre_*_s2 for the zero-shot reference; walker s2 ridge stage 2 only after its B stages exist. Rule fixed before results: 8 paired runs per row (2 seeds x 4 tasks); row differences < ~50 on others or < ~100 on the new-task mean are inconclusive; report paired wins out of 8. Zero-shot = plain pre step 0. Do not requeue old rt_*_ours1k scripts (no rb_z: would now run energy).
- Quadruped rollouts ported (env_aux = fb_onetask.py). Stage-0 check of quadruped s1 (10 ep): stand 704, walk 560, run 347, jump 591 vs LLM-FB 673/560/343/587 (20 ep): port OK. Zero-shot of the new tasks: high 170, up_vel 120, walk 560, side_l 545.
- Quadruped stage-2 wave (subagent GO): seed 1, plain pre + ridge rows pre/noret/ours1k/ours1ken, 1 h limit. n=1 screen: no ranking claims from gaps < ~30-40; 'high' is a control (its eps stays .37 in every B arm, so it tests only stage 2); walk/side_l mostly test retention (little room to gain).
- Clean stage-2 table (s2_ridge=auto for every row; 8 paired runs per env = 2 seeds x 4 tasks; mean of the last 5 evals; others = change of the mean return over the other tasks vs the pretrained zero-shot). Rule: gaps < ~50 on others / < ~100 on the new task inconclusive.
    walker:   prer new 346 others +3 | noretr 450 / -48 | ours1kr (sphere z) 381 / -9 | ours1kenr (energy z) 407 / +9
    cheetah:  prer 259 / -34 | noretr 437 / -63 | ours1kr 263 / +1 | ours1kenr 312 / -45  (ours1kr beats ours1kenr on others in 8/8 pairs; ours1kenr loses on crawl -98, kick_b -86)
    quadruped (n=1, 3 of 4 tasks; side_l running): prer 286 / +26 | noretr 519 / +17 | ours1kr 475 / +59 | ours1kenr 478 / +46
  Reading: (1) retention B rows keep the others better than noret on walker (+9 vs -48, conclusive) and cheetah (+1 / -45 vs -63); noret learns the new task best (walker gap 43 inconclusive, cheetah 125 vs ours1kenr conclusive). (2) The energy z, better in reconstruction (eps), is NOT better in stage 2 on cheetah: the sphere-z B (ours1kr) keeps the others best there. The energy z drops one old direction completely (adapter min sv .005-.06 vs .43-.49 for ours1kr): cheap for rewards (eps) but the pretrained F / actor, which condition on the latent on the sphere, lose that direction. Hypothesis, not tested. (3) The ridge alone helps the pretrained-B row (walker prer +3 vs pre -30..-63 without ridge).

## 2026-12-17 (day)
- Quadruped side_l stage 2 done (n=1): new 563 zs -> prer 505 / noretr 770 / ours1kr 657 / ours1kenr 617; others 484 -> 552 / 558 / 554 / 527. Quadruped 4-task means: new 367 -> 341 / 582 / 521 / 513, others 505 -> 542 / 536 / 567 / 550.
- User: stage 2 on uniform z only (multi_task_frac=0), adopted as default if the numbers match the 25% runs. Wave pt_*ru_ (suffix u, tools/queue_policy_tdj.py --mtf 0): walker all 4 rows x 4 tasks x 2 seeds; cheetah s1 vel10 + kick_b all rows; the rest of cheetah and quadruped s1 ours1kenru only (user cut the wave to "ours with energy" after "why 80 jobs").
  Rule fixed BEFORE the results: uniform is the default if the paired difference (u - 25%) on ours1kenr is within the seed spread, about 50 on others and about 100 on the new task.
- Check of the "task selection by eps" idea on the existing 25% runs: eps0 of the pretrained B does NOT predict the stage-2 gain of ours over prer. walker olb eps0 .84 -> gain -21; cheetah kick_b .64 -> +2; quadruped up_vel .44 -> +390, side_l .28 -> +112. Stage 1 brings every new task to eps .01-.25 (all arms), yet on cheetah kick_b ours stays at prer (149 vs 147) while noretr gets 405 with the same eps. So where ours fails it is a stage-2 bottleneck, not B. Idea dropped until stage 2 is understood.
- Uniform-z wave result (pt_*ru_, paired with the 25% runs; new task / others change vs zero-shot):
    walker (8 pairs): prer 346->296 / +3->+13; noretr 450->292 / -48->-58; ours1kr 381->282 / -9->-13; ours1kenr 407->290 (-117, 3/8) / +9->+14
    cheetah ours1kenr (8 pairs): 312->238 (-74) / -45->+10 (+55, 7/8); quadruped ours1kenr (4 tasks, s1): 513->402 (-111, 0/4) / +45->+35
    Per task ours1kenr: walker crawl 724->314, cheetah crawl 464->268, quadruped up_vel 625->312 (the B-stage wins all vanish).
  Reading: with uniform z the new task is not learned beyond the pretrained-B row (walker: all four rows 282-296); the others are kept as well or slightly better.
  By the rule fixed before the results (new-task gap <= ~100), uniform is NOT "the same numbers" on walker and quadruped (borderline on cheetah).
- s2_diag (tools/s2_diag.py, reviewed; walker s1-2, cheetah s1-2, quadruped s1): the stage-2 input for the task latent, W z1, is the zero-shot latent
  for EVERY arm (cos 0.985-1.000): by construction r_old(W z) = projection of r_new(z) on span(B0), and r_new(z1) ~ r_k. So the networks always see
  the new task as its zero-shot version; the new task is learned only by retraining F / actor at that input (which the 25% task z does directly).
  Gain of W along the task's new direction (g_new / median sv): noret 0.8-2.5, ours1k (sphere) 0.5-1.0, ours1ken (energy) 0.04-0.11 on walker and
  cheetah (energy z gives up exactly the low-variance direction the new task then uses, and W nearly kills it), 0.7-0.85 on quadruped.
  g_new does not predict the gain alone: ours1ken walker crawl learns (724) with g_new 0.05, ours1k cheetah kick_b does not (123) with 0.67.
- Stage-2 default: subagent decision for the user = keep multi_task_frac 0.25 (docs/decisions.md). Sensitivity, walker ours1kenr, 8 pairs (4 tasks x 2 seeds),
  new task / others change vs zero-shot: p=0 290 / +14; p=0.1 330 / +8 (paired vs 0.25: -76, 0/8 wins); p=0.25 407 / +9; p=0.5 442 / -10.
  Per task p = 0.1 / 0.25 / 0.5: crawl 659 / 724 / 736, kick_l 40 / 159 / 242, olb 213 / 313 / 348, run 410 / 432 / 440.
  Reading: a smooth trade-off, the new task rises with p and the others fall slightly (within the ~50 noise up to 0.5). 0.25 is not a knife-edge.
- 3-seed table (reviewer GO: rows prer / noretr / ours1kenr, s2_ridge=auto, p=0.25, 5 episodes; walker + cheetah s1-3, quadruped s1-3; 12 paired
  (task, seed) per env; zero-shot reference = plain pre step 0, or the zs5 runs (pretrained, W=I, 5 episodes) for seeds without a pre run; the zs runs
  with 1 episode are a mistake (num_evals = episodes) and are ignored by the report).
    walker:    new zs 272 -> prer 369 / noretr 454 / ours 401;  others 584 -> 570 / 512 / 574
    cheetah:   new zs 195 -> prer 257 / noretr 440 / ours 312;  others 516 -> 481 / 469 / 483
    quadruped: new zs 339 -> prer 343 / noretr 562 / ours 539;  others 503 -> 555 / 526 / 556
  Paired ours - prer (mean ± SE, n=12): new +32±36 / +55±36 / +195±51 (12/12) ; others +4±7 / +2±17 / +2±7.
  Paired ours - noretr: new -53±33 / -128±45 / -24±23 ; others +62±13 / +14±11 / +30±11.
  Reading: ours keeps the others as well as not updating B (within ±17) and clearly better than noret on walker and quadruped (cheetah +14±11,
  weak); ours beats prer on the new task clearly only on quadruped, suggestively on cheetah (10/12), not on walker. noret learns the new task best,
  significantly on cheetah.

## 2026-12-18
- User: the goal is to truly represent the new reward (B and F / actor), not to fine-tune on it. Stage 2 must work on uniform z; p = 0.25 is a
  reference only (decisions.md 2026-12-18). The uniform-z gap is treated as a training issue of F / actor.
- fb_onetask_tdj.py stage 2: s2_loss=fb (fb_tdj.py's FB measure loss on F'(s,a,z)^T B(s'), B frozen, no orth, no Q loss; q_loss still logged)
  and s2_train_w=1 (adapter W trained in the F group, EMA target; the actor does not move W). Defaults unchanged (q, 0). New CSV columns
  fb_loss, fb_diag, fb_offdiag, W_rel_change. Not run yet: no local JAX, and the cluster is closed.
- Queued (user asked, no reviewer): walker s1, ours1ken B (pre for prerufb), s2_ridge=auto, multi_task_frac=0, 4 tasks each:
  prerufb, ours1kenrufb, ours1kenrufbw (trained W), ours1kenrufbx3 (600k updates). Baselines = existing preru / ours1kenru s1 (Q loss).
- Jean Zay and DALIA closed (security vulnerabilities, no reopening date; running jobs continue). Submit with `python tools/queue.py submit`
  once ssh works again; no launchd timer is installed on the Mac.

## 2026-12-29
- Jean Zay is open again. Submitted the stage-2 FB-loss wave queued on 2026-12-18 (16 jobs, 603189-603201, 603215, 603218, 603219; walker s1, uniform z:
  prerufb, ours1kenrufb, ours1kenrufbw, ours1kenrufbx3). First run of s2_loss=fb and s2_train_w.
  All 16 cancelled the same day at the user's request (at most 9 min of run time): no results. Nothing is running or queued.
- User: start writing a paper (ICML 2027). Official deadlines (icml.cc): abstract 2027-01-14, paper 2027-01-22, both AoE, no extensions.
- Found while reading fb_tdj.py: the pretraining z is NOT uniform only: with prob. 0.5 it is B(next_obs) of a shuffled batch state. The uniform-z
  stage 2 (suffix u) dropped that half, so F / actor never trained on the z of the new B. New stage-2 flag s2_goal_frac (default 0).
- Queued (user OK): walker s1, 4 new tasks, rows prerug and ours1kenrug (= preru / ours1kenru with s2_goal_frac=0.5, everything else identical, Q loss).
  Rule fixed BEFORE the results: go (extend to 3 envs, 3 seeds) if ours1kenrug beats prerug by about 100 or more on the new-task mean and its others
  change is not worse than prerug's by more than about 50; otherwise the returns claim is dropped. n = 4 pairs: a screen only.
- User: stage 2 for 2M updates (the pretraining length; default is 200k) on H100 dev, not on every task. Queued walker s1, crawl and kick_l, rows prerugx10
  and ours1kenrugx10 (s2_goal_frac=0.5, uniform z otherwise; evals every 100k updates only, so the report's last 5 evals cover 1.6M-2M). Question: is
  the uniform-z gap a matter of training length? Same rule as for the 200k runs (ours - pre >= ~100 on the new task, others not worse by > ~50); n = 2 pairs.
  Measured speed on A100: 2.8 s per 1000 updates + 23 s per evaluation.
- Result of the 8 runs with the pretraining z mix (pt_walker_{prerug,ours1kenrug}_*_s1, jobs 604078-604084, 604088; hpc/policy/report_pt.md; mean of the last 5 evals,
  4 tasks, seed 1). New task / others change vs zero-shot (zero-shot new 283): preru 304 / -9, ours1kenru 301 / -1, prerug 270 / -34, ours1kenrug 281 / -30.
  ours - pre with the mix: +11 on the new task (rule: >= ~100) -> NO-GO. The mix does not help: the others end lower than with uniform z in 8/8 pairs (-12 to -49).
  The hypothesis (missing B(next_obs) z) is not supported. The 2M runs (606431-606434) use the same mix and are still running.
- User: FB loss with B frozen, 2M updates, H100 dev. Queued walker s1, uniform z, crawl and kick_l: prerufbx10, ours1kenrufbx10, ours1kenrufbwx10 (adapter W trained).
  Evals every 100k updates. Rule as before: ours - pre >= ~100 on the new task, others not worse by > ~50; n = 2 pairs per comparison (screen).
  Speed on H100: 1.6 s per 1000 updates (Q loss) vs 2.8 on A100. To watch: in the cancelled 200k FB-loss runs (603190, 603193, 603197) fb_offdiag rose
  340 -> 425 and q_loss 760 -> 1030-1150 over the first 30k updates, in the frozen-B row as well.
- User: only the new z mix (0.5 B(s'), 0.5 uniform). The 6 uniform-z FB-loss jobs (607221, 607223-607227) were cancelled right after submission; replaced by
  ours1kenrufbgx10 (our B frozen, FB loss, mix, 2M updates), walker s1, crawl and kick_l. No pretrained-B row with these settings (not asked for).
- User: cancelled the four 2M Q-loss runs (606431-606434, prerugx10 / ours1kenrugx10) part way: no final result, partial eval logs only. Left on the cluster:
  607241, 607242 (ours1kenrufbgx10).
- Result of the two FB-loss 2M runs (jobs 607241, 607242; pt_walker_ours1kenrufbgx10_{crawl,kick_l}_s1; our B frozen, FB loss, z = 0.5 B(s') + 0.5 uniform, H100 dev,
  ~1h02 each, both completed; hpc/policy/report_pt.md; mean of the last 5 evals = 1.6M-2M). Zero-shot -> final: crawl 285 -> 311, kick_l 156 -> 172;
  others crawl 600 -> 547 (-53), kick_l 573 -> 568 (-5). Crawl run folder: 2026-12-29_17-03-56_TDJonetask-walker-crawl-s2.
  The new task moves up and down between evals without a trend (crawl 237-368, kick_l 143-200). fb_loss goes from ~228 to ~300 by 200k updates, then stays flat
  to 2M: no divergence, and no gain from longer training. Neither the FB loss, the length nor the mix gives the new task. One seed, two tasks, no pretrained-B row.
- User OK: same two runs with the adapter W trained (ours1kenrufbwgx10 = s2_train_w=1; walker s1, crawl and kick_l, everything else as ours1kenrufbgx10).
  Question: does the fixed adapter (it shrinks the new direction of B to ~4-11%) keep F / actor from learning the new task?
  Rule fixed BEFORE the results: trained - fixed adapter >= ~100 on the new-task mean, others not worse by > ~50. n = 2 pairs, one seed: a screen only.
- Result of the two trained-adapter runs (jobs 610217, 610220; pt_walker_ours1kenrufbwgx10_{crawl,kick_l}_s1; run folders 2026-12-29_18-14-49_TDJonetask-walker-{crawl,kick_l}-s2;
  ~1h04 each, both completed; mean of the last 5 evals, hpc/policy/report_pt.md). New task, fixed -> trained adapter: crawl 311 -> 420 (+109), kick_l 172 -> 178 (+6);
  mean 241 -> 299 (+57) with the others at -29 -> -32 vs zero-shot. Rule (>= ~100 on the mean) NOT met: no-go.
  Crawl is steady (408-424 in the last 5 evals, vs 286-334 with the fixed adapter), but one seed, and no pretrained-B row with a trained adapter, so it is not
  attributed to our B. W moved by 49% / 43% of its norm; its smallest singular value went 0.006 -> 0.117 (crawl) and 0.035 -> 0.082 (kick_l).
- Overnight search (scope: docs/decisions.md 2026-12-29). Runs nt_* (tools/queue_seq_tdj.py, report tools/seq_report_tdj.py -> hpc/nt/report.md), walker s1, FB loss, B frozen,
  z = share for the new task, rest = 0.5 B(s') + 0.5 uniform; 600k updates; mean of the last 5 evals (400k-600k).
  Wave 1 (one task: crawl; kick_l): u (share 0), f10, f25, f50, f25w (trained adapter), f25wf (+ singular values of the initial adapter >= 0.5), f25n (noise 0.5 around the
  task z), f25pre (pretrained B, no stage 1: control). Then: second task on top of the first, same variant, both orders, with the B stages nt_rt_walker_{crawl-kick_l,kick_l-crawl}_s1
  (jobs 624550, 624551: second reward learned, eps kick_l .027 / crawl .110; the first one kept, eps crawl .121 -> .129, kick_l -> .036).
  Rule fixed BEFORE the results: a variant is kept if the new task gains >= 100 on crawl and the others lose <= 5% (~30); final choice on the two-task sequences:
  first added task still above its zero-shot return and within ~20% of its value at the end of its own stage, all-tasks mean not below zero-shot by more than 5%.
  Check of the keep loss (nt_smoke3, job 625213, walker crawl, 20k updates): action drift keep_pi from the start of the stage: no keep 0.31, keep 10 0.044, keep 1000 0.043
  (0.0008 with lr 1e-5: the floor is Adam's step noise). Added to wave 1: f25k1, f25k10, f50k10 (s2_keep = 1 / 10 on the non-task z, F and actor).
  Wave 1 (jobs 625214-625235, hpc/nt/report.md): crawl start ~290 -> u 291, f10 402, f25 351, f50 634, f25n 408, f25pre 373, f25w 683, f25wf 692 (others -23..-51, f25wf +23, u -35).
  The trained adapter is what makes the new task learn (351 -> 683). kick_l COLLAPSES when it gets attention: 155 -> f10 5, f25 11, f50 77, f25pre 10, f25w 184, f25wf 64 (u 135).
  Cause seen in the logs: value over-estimation (q_task 161 -> 239 while the return goes to ~5; crawl f25 fixed adapter: peak 633 at 100k, then ~330, q_task still rising).
  New flag s2_pess (Q = mean - p |Q1 - Q2|, in the target and the actor; mean = pretraining = default). Wave 2: f25w / f25wf with p = 0.5, 1, 2 and with s2_keep 0.1, 1.
  Wave 1 end + wave 2 (jobs 625906-625911, 626753-626768). Keep loss with the fixed adapter blocks learning (f25k1 / f25k10 crawl 312 / 308). Pessimism does not save kick_l
  (f25wp05 118, p1 74, p2 95; f25wfp05 67, p1 99) and costs the others (p1 -62..-107, p2 -143..-190): dropped. Floor + trained adapter + keep: k = 1 blocks crawl (72),
  k = 0.1 (f25wfk01) gives crawl 683 and kick_l 237 (best kick_l of all variants).
  Diagnostic (nt_diag_kick, 627359, eval_diag=1): on the kick_l policy's own states B's reconstruction matches the true return (f25: 22 vs 30; f25w: 166 vs 171), so B is
  not the cause; F over-values a posture that earns little. The dataset itself has 0.275 reward per step on kick_l. The over-estimation reading of wave 1 is thus right about
  F, but the disagreement of the two members does not detect it.
  Wave 3: around f25wfk01 (keep 0.3; share 0.5; no floor; actor-only keep 0.3; lr 3e-5) + its two-task sequences. Hours used at launch: 17.5 of 40.

## 2026-12-30 (overnight search, continued)
- Two-task sequences, walker s1, no attention to the first task (jobs 627362-627371, 628229, 628230). First task at the start -> end of the second stage: crawl then kick_l:
  f50 645 -> 310 (its zero-shot level: fully forgotten), f25w 707 -> 434, f25wf 674 -> 557, f25wfk01 722 -> 111 (monotone fall: the keep loss on random z does NOT protect
  the first task, it is worse than no keep loss). Second task crawl: f50 674, f25w 541, f25wf 726, f25wfk01 462.
- Wave 3 (628231-628241): crawl / kick_l: f50wfk01 738 / 255, f25wfk01 683 / 237, f25wfk03 290 / 208, f25wk01 (no floor) 509 / 4, f25wfa03 396 / 187, f25wfk01l3 347 / 205.
- Why the first task fades (nt_zoverlap, 630160, tools/z_overlap.py): the stage-2 z almost never come near a real task: share of cos > 0.5 with a task z: uniform ~0.01%, B(s) 0-6%;
  'region' z (softmax average of B around a random state, t = 5): 3-92% over the 20 tasks (crawl 99th percentile .97 vs .33 for uniform). No task information used.
  New flag s2_region=1 (replaces the B(s') half). Wave 4: uwfr (share 0), f25wfr, f25wfrk01: crawl, kick_l, then both sequences. Hours used before it: 24.4 of 40.
- Wave 4 (630375-630380, 633150-633153; walker s1). One task, crawl / kick_l: uwfr 421 / 159, f25wfr 709 / 82, f25wfrk01 674 / 229. Others vs zero-shot: crawl runs -4.1%, -4.6%, -8.7%;
  kick_l runs -7.2%, -8.0%, -4.4%. Sequences: crawl after kick_l: f25wfr 709 (end of its stage) -> 601, uwfr 421 -> 394; f25wf 692 -> 557. kick_l then crawl: crawl 696 / 452, kick_l 162 / 173.
  f25wfr meets the rule fixed on 2026-12-29 (first task within 20%, all-tasks mean -4%); the other tasks alone are at -7.6% / -7.7%, about the same as with no attention at all
  (u: -11.1% / -6.5%): that drop comes from continuing the FB training, not from the new task. One seed; f25wfr vs f25wf is within noise.
- Wave 5 (last, budget): f25wfr, f25wf, f25 on seeds 2 and 3 (crawl, kick_l, both sequences) + the f25 sequences on seed 1. Hours before it: 28.3 of 40.
- Wave 5 = final result of the night (jobs 635019-635030, 636001-636014; hpc/nt/report.md; walker, seeds 1-3, FB loss, B frozen, 25% for the new task, nothing for the earlier one, 600k updates,
  mean of the last 5 evals; mean +- std over seeds). Zero-shot: crawl 312 (295 / 218 / 422), kick_l 128 (150 / 102 / 131).
    f25    (fixed adapter):                          crawl 420+-96; kick_l 10+-6;   crawl then kick_l: crawl 343+-41, kick_l 27+-9,   all tasks -13.1%; reverse: crawl 480+-69, kick_l 118+-18, all -4.8%
    f25wf  (trained adapter, floor 0.5):             crawl 663+-42; kick_l 103+-44; crawl then kick_l: crawl 479+-118, kick_l 151+-47, all tasks -4.2%;  reverse: crawl 665+-72, kick_l 169+-20, all -1.8%
    f25wfr (same + neighbourhood z, s2_region=1):    crawl 670+-37; kick_l 96+-17;  crawl then kick_l: crawl 553+-63, kick_l 168+-40, all tasks -2.0%;  reverse: crawl 688+-10, kick_l 161+-26, all -1.9%
  Crawl kept after kick_l: f25wfr > f25wf in 3/3 seeds (601/557, 482/343, 578/537); loss vs the end of its own stage -17% (f25wfr), -28% (f25wf). Never-added tasks: f25wfr -4.7% / -5.7%.
  Rule of 2026-12-29: met by f25wfr on the 3-seed mean (per seed: -15%, -28%, -9%, so seed 2 misses the 20%). Open: kick_l does not learn alone (F / actor, not B); n = 3, one env, one pair of tasks;
  seed 1 was used to choose the variant. Hours: 37.8 of 40. The keep loss and the pessimism are dropped. The script defaults are unchanged.
- User OK (2026-12-30) for cheetah and quadruped, about 30 more H100 hours. f25wfr UNCHANGED from walker, seeds 1-3, 600k updates. Tasks in the order of NEW_TASKS (fixed before):
  pairs cheetah vel10-kick_b, jump-crawl; quadruped high-up_vel, walk-side_l. f25wfr: 4 single tasks + both pairs in both orders (48 runs); f25 (fixed adapter, baseline): first pair of each env only
  (24 runs); 24 B stages. The single tasks and the B stages go first, the sequences after them.
  Rule fixed BEFORE the results (3-seed means, zero-shot = same seeds): per env, f25wfr transfers if (1) the new task alone beats zero-shot on at least 3 of 4 tasks, (2) the never-added tasks
  lose <= 5% on average, (3) after the second stage the first task is within 20% of the end of its own stage. Every task and pair is reported, including the failures.
- Result cheetah / quadruped (96 jobs, all completed, 24.4 H100 h; first wave 651699-651739, all job ids and run folders in hpc/nt/report.md; table: tools/seq_aggregate_tdj.py;
  3 seeds, mean of the last 5 evals; zero-shot -> f25wfr):
    cheetah, alone: vel10 230 -> 362, jump 197 -> 311, crawl 165 -> 240+-230 (9 / 468 / 242: unstable), kick_b 184 -> 146 (fails). Never-added tasks -0.6% to +9.1%.
      First task after the second stage vs the end of its own stage: vel10 -10%, jump -7%, kick_b -21%, crawl +1% (seeds 55 / 308 / 362).
    quadruped, alone: high 117 -> 154, up_vel 119 -> 392+-227, walk 533 -> 691, side_l 527 -> 642. Never-added tasks +1.5% to +15.0%.
      First task after the second stage: high +18%, walk +9%, side_l +2%, up_vel -52% (392 -> 188).
  Rule: (1) met in both envs (3/4, 4/4); (2) met in both; (3) NOT met in either: kick_b (-21%, cheetah) and up_vel (-52%, quadruped) miss the 20%.
  Baseline f25 (first pair only): alone vel10 355, kick_b 66, high 152, up_vel 365: f25wfr is clearly better only on kick_b. All tasks after the sequence, f25wfr vs f25:
    vel10-kick_b +8.7% / -2.3%, kick_b-vel10 +10.8% / +10.5%, high-up_vel +17.1% / +8.4%, up_vel-high +10.3% / +4.2%; but f25 keeps up_vel far better (494 vs 188).
  Confound: the never-added tasks go up as well, so part of the new-task gain may be the extra training. Control, in the rest of the 30 h: f25wfrpre = same flags, pretrained B (no stage 1),
  4 tasks x 2 envs, seeds 1 and 2 (16 runs). Rule fixed BEFORE: our B is credited with the new-task gain if f25wfr - f25wfrpre > 0 on the mean of the env AND on >= 6 of 8 task-seed pairs.
- Control result (f25wfrpre = pretrained B, same flags; jobs 653436-653451, all completed, 5.7 H100 h, folders in hpc/nt/*.folder; seeds 1-2, 4 tasks per env, new task alone, mean of the last 5 evals).
  Mean new-task return, zero-shot / pretrained B / our B: cheetah 187 / 239 / 254; quadruped 314 / 348 / 444. Ours - control: cheetah +16, 5 of 8 pairs (rule NOT met; crawl -170 / +251);
  quadruped +96, 6 of 8 (rule met, exactly at the threshold; up_vel s1 alone is +340, the mean without it is +61). Never-added tasks: the same with both Bs (+3 / +2), so their rise
  comes from the extra training, not from our B. On cheetah most of the new-task gain is also there with the pretrained B.
  Missing: the same control on walker (only the old f25pre, fixed adapter, s1: crawl 373 vs f25 351), and seed 3. Hours cheetah + quadruped: 30.1.
- User (2026-12-30): approved the remaining controls and lifted the hour limit. 26 runs: f25wfrpre walker (crawl, kick_l, run, one_leg_balance; seeds 1-3), f25wfr walker (run, one_leg_balance;
  seeds 1-3), f25wfrpre cheetah and quadruped seed 3 -> full table 3 envs x 4 tasks x 3 seeds, ours vs pretrained B, new task alone.
  Rule fixed BEFORE (same as above, scaled to 12 pairs): our B is credited in an env if ours - control > 0 on the env mean AND on >= 9 of 12 task-seed pairs.
- Full control table (jobs 655418-655444, 26 completed, 9.9 H100 h; folders in hpc/nt/*.folder; tools/seq_control_tdj.py; 4 tasks x 3 seeds per env, new task alone, mean of the last 5 evals).
  Mean new-task return zero-shot / pretrained B / our B: walker 282 / 306 / 349 (+43, 7 of 12 pairs, rule NOT met); cheetah 194 / 243 / 265 (+21, 8 of 12, NOT met);
  quadruped 324 / 350 / 470 (+119, 9 of 12, met). Per task, ours - control: walker run +3, one_leg_balance -142 (0/3), crawl +229 (3/3), kick_l +82 (3/3, but 96 < zero-shot 128);
  cheetah vel10 -11, kick_b -7, jump +49 (3/3), crawl +56 (-170 / 251 / 86); quadruped high 0, up_vel +297 (340 / -14 / 563), walk +90 (3/3), side_l +90 (3/3).
  Never-added tasks, zero-shot / pretrained B / ours: walker 595 / 556 / 573, cheetah 503 / 526 / 526, quadruped 507 / 547 / 546.
  Post hoc: the reconstruction error of the new reward (eps, stage 1 logs of ours1ken, hpc/nt/b_eps.txt) falls on every one of the 12 tasks (e.g. one_leg_balance .836 -> .210), so a better
  representation is not enough: the return does not follow it on about half of the tasks. The limit is stage 2 (F / actor) or the data, not B.
- User (2026-12-30): standing instruction, launch the next experiment as soon as one finishes, without asking.
- Correction: the one-task retention comparison (ours1ken vs noret, stage 1) already had 3 seeds (hpc/recon/report_rt.md). Rise of eps on the protected tasks, noret / ours1ken, mean of 3 seeds:
  walker crawl .098 / .050, kick_l .202 / .056, one_leg_balance .235 / .048, run -.051 / -.056; cheetah crawl .046 / .000, jump .105 / -.004, kick_b .143 / .002, vel10 -.075 / -.031;
  quadruped high .154 / .081, side_l .086 / .049, up_vel .324 / .079, walk .111 / .049. Ours lower on 11 of 12 tasks (not cheetah vel10, where both improve the protected tasks).
- User (2026-12-30): do not compare with LLM-FB (it uses a much better B(s), obtained externally). Its numbers are not used here.
- Launched (a) ch_*: retention over a chain of 4 new tasks, B only, ours1ken vs noret, 3 envs x 3 seeds (tools/queue_chain_tdj.py). Rule fixed BEFORE: retention is claimed in an env if, after the
  4th task, ours has a lower mean eps than noret on the 3 earlier added tasks AND on the protected tasks, in 3/3 seeds each.
  (b) f100wfr: DIAGNOSTIC, not the method: 100% of z on the new task; walker one_leg_balance, kick_l, cheetah crawl, kick_b, seeds 1-3. Restated before any result: compared with our own f25wfr
  and f25wfrpre on the same task and seeds. If the return rises by >= 100 in at least 2 of 3 seeds, the sharing of F between z is the limit; if not, the FB loss with our frozen B (or its hyper-parameters) cannot learn this task at all.
- Results (30 jobs 656637-656666, all completed; hpc/nt/chain_eps.txt has the run folder of every stage; tools/chain_report_tdj.py).
  (a) Chain of 4 new tasks, B only, eps after the 4th task (mean of 3 seeds), noret / ours1ken. Earlier added tasks: walker .643 / .155, cheetah .533 / .066, quadruped .384 / .202.
  Protected tasks (never added; pretrained value first): walker .365 -> .529 / .336, cheetah .485 -> .633 / .441, quadruped .132 -> .234 / .186. All tasks: walker .517 / .276, cheetah .579 / .338,
  quadruped .259 / .174. Last task: walker .014 / .030, cheetah .260 / .258, quadruped .013 / .030. Ours lower in 3/3 seeds on both criteria in the 3 envs: rule MET everywhere.
  On quadruped the protected tasks still go from .132 to .186 with ours, and 'high' is only half learned (.37 alone, .46 at the end).
  (b) f100wfr (all z on the new task; others collapse, -58% to -95%), seeds 1/2/3, f25wfr -> f100wfr: walker one_leg_balance 287/141/238 -> 129/227/285, kick_l 82/91/115 -> 228/176/207;
  cheetah crawl 9/468/242 -> 27/562/45, kick_b 137/108/194 -> 262/275/33. Rule (+100 in >= 2 of 3 seeds) met only for kick_b, so sharing F is not the main limit on the other three: with all the
  attention stage 2 still does not learn them reliably. The returns swing between evals (cheetah crawl s2: 542, 35, 487, 735).
- Launched: ch_*_rev_* (the chain in reverse order, same rule) and cs_* (stage 2 f25wfr along the forward chain, B with and without retention, 3 envs x 3 seeds; tools/queue_chain_s2_tdj.py).
  Rule for cs fixed BEFORE: retention is said to help the returns if, after the 4th task, the mean return of the 4 added tasks is higher with ours than with noret in >= 7 of 9 env-seed pairs and
  on the mean of each env. The mean over all tasks and each task are reported as well.
- Chain in reverse order, B only (657740-657757, all completed), eps after the 4th task, noret / ours: earlier added tasks walker .644 / .155, cheetah .528 / .244 (one seed .42), quadruped .446 / .120
  (ours lower in 9/9); protected tasks walker .319 / .290, cheetah .355 / .448 (ours WORSE in 3/3: rule not met; both below the pretrained .485), quadruped .286 / .206.
- User (2026-12-30): the target claim is 'remembering in B gives better policies on all added tasks'; all the focus on stage 2, and ONE new task first (no sequences until that works).
- One-task curves (f25wfr): the return often peaks early and then falls (cheetah crawl s1 488 at 50k -> 9; s3 358 -> 28; quadruped walk 922 -> ~730; with the pretrained B walker crawl 548 -> ~350).
  Hypothesis: stage 2 is unstable (the policy exploits errors of F), not unable. New flags, off by default: s2_bc, s2_tau, s2_bs; eval_diag now prints QCAL (Q of F vs the real discounted return).
  Next: screen of 5 variants (bc 0.03, bc 0.2, tau 0.005, batch 4096, lr 3e-5), one new task, walker crawl / kick_l / one_leg_balance, cheetah crawl / kick_b, seeds 1-2, everything else = f25wfr.
  Rule fixed BEFORE: a variant goes on to 12 tasks x 3 seeds if its new-task mean over these 10 pairs beats f25wfr by >= 50, it wins >= 7 of 10, and the never-added tasks lose <= 5% vs zero-shot.
- User (2026-12-30): cancel the cs_* runs (stage 2 along the chain) to focus on stage 2 with one new task. 10 cancelled part way: all 9 noret and walker ours1ken s1 (657758-657760, 657762, 657764,
  657766, 657768, 657770, 657772, 657774). The 8 other ours1ken runs had completed (657761, 657763, 657765, 657767, 657769, 657771, 657773, 657775). No noret run completed the chain, so the
  comparison and its rule are NOT evaluated.
- User (2026-12-30): do not waste compute. The unsubmitted part of the stability screen is on hold (queue state 'held'); it is decided from the runs already started. Smaller steps from now on.
- sc_{walker,cheetah,quadruped}_4tasks_s1 (docs/decisions.md 2026-12-30): new flag s2_scratch=1. The update of fb_onetask_tdj.py was compared with LLM-FB/fb_tdj.py: same loss, z mix, order of the
  updates, networks, init and learning rates; B is not whitened (LLM-FB whitens its features), its covariance has eigenvalues 0.59-2.70 (walker), 0.17-2.27 (cheetah), 0.76-1.71 (quadruped).
  Reading fixed BEFORE (1 seed, so a screen): per env, the mean return of the 4 added tasks against the pretrained FB at zero-shot (same seed) and the never-added tasks; promising if the added
  tasks gain >= 50 on average, >= 3 of 4 go up, and the never-added tasks lose <= 5%. Mean of the last 5 evals (1.6M-2M).
- Stability screen, part that ran (28 runs, 659437-659457, 659714, 660096-660098, 660355-660357, all completed; folders in hpc/nt/*.folder; one new task, seeds 1-2, mean of the last 5 evals), vs f25wfr:
  bc 0.03: -9 on average, 6 of 10, never-added tasks -8.6%; bc 0.2: -54, 7 of 10, others -31.4%; tau 0.005: +9, 4 of 8, others -2.7%. NONE meets the rule (>= +50, >= 7 of 10, others >= -5%): dropped.
  Per task, f25wfr -> bc 0.03 (s1, s2): walker kick_l 82, 91 -> 292, 293; cheetah kick_b 137, 108 -> 263, 255 (fixed and steady, but close to the average reward of the dataset: 275 per episode on
  kick_l); walker crawl 709, 665 -> 478, 442; cheetah crawl 9, 468 -> 57, 21; one_leg_balance 287, 141 -> 389, 114. The two failures seen with QCAL: F over-values its policy (kick_l without bc: Q 216
  vs 37 real), and the policy exploits errors of B's reward (one_leg_balance s2, bc 0.03: r_hat 1855 vs true 497). The held runs (batch 4096, lr 3e-5, repeats) stay unsubmitted.
- saved_latents (tools/saved_latents.py): on the existing 4-task chains (2 orders, 2 arms, 3 seeds), the z of each earlier task used with B_4 as saved, carried by T (no labels), or recomputed with labels.
  Reading fixed BEFORE: 'the latents stay valid' is claimed for a version if its error on the earlier added tasks is within 0.05 of the recomputed z on the mean of each env and order (ours).
- Result of saved_latents (job 664897, V100, 4 min; hpc/nt/saved_latents.txt). Error on the 3 earlier added tasks with B_4, ours, raw / carried / labels (fwd; rev), mean of 3 seeds:
  walker .449 / .144 / .144; .260 / .146 / .146. cheetah .507 / .058 / .058; .382 / .240 / .233. quadruped .221 / .194 / .194; .140 / .111 / .110. Rule (within .05 of the recomputed z in each env and
  order): MET by the carried z (largest gap .007), NOT by the raw z (gaps .03 to .45). So the latents stay valid once carried by T, without the old rewards; the method needs the previous B and
  unlabelled states at each stage. Without retention the carried z is at .70 / .79, .62 / .57, .45 / .48. Never-added tasks (ours, carried / labels): gaps .02 to .07.
- Result of the from-scratch runs (661283, 661286, 661288, ~1 h each; folders 2026-12-30_12-02-{22,20,40}_TDJonetask-{walker-kick_l,cheetah-crawl,quadruped-side_l}-s2; tools/scratch_report_tdj.py;
  seed 1, mean of the last 5 evals; pretrained FB at zero-shot -> from scratch on our 4-task B):
  walker added 296 -> 317 (run 390 -> 394, one_leg_balance 349 -> 203, crawl 295 -> 515, kick_l 150 -> 156), never added -5.4%: NOT met.
  cheetah added 196 -> 227 (vel10 190 -> 264, kick_b 175 -> 303, jump 224 -> 249, crawl 197 -> 94), never added +5.4%: NOT met (+31 < +50).
  quadruped added 316 -> 421 (high 135 -> 181, up_vel 114 -> 274, walk 506 -> 675, side_l 507 -> 554), never added -0.2%: MET.
  Return seen by B (r_hat) vs true return at the end, one z draw set: one_leg_balance 431 / 236, high 394 / 195, one_leg_stand 495 / 80, jump_any 504 / 104, cheetah flip 611 / 328: on these the policy
  exploits the error of B's reward, not an error of F. kick_l 189 / 192: B is right there, the policy is just weak.
- Launched the same training on the 4-task B WITHOUT retention (sc_*_4tasksnoret_s1), 1 seed. Reading fixed BEFORE: retention pays in returns in an env if the mean of the 3 earlier added tasks
  is higher with our B by >= 50; the last added task and the never-added tasks are reported too.
- User (2026-12-30): train a B on the 4 new tasks at the same time (new stage-1 flag joint_tasks; L_rec summed over the tasks, lam 100 each, same retention of the pretrained B, 120k updates = the 4 x 30k
  of the chain). ch_*_joint_s{2,3}: B only; sc_*_4tasksjoint_s1: B, then L / F / actor from scratch as the other sc_ runs. It is the reference 'all the rewards available at once', not the method.
  Reading fixed BEFORE: B - ours is called close to the joint B in an env if its mean eps on the 4 new tasks and on the never-added tasks is within .05 (3 seeds); returns - 1 seed, read only as a trend.
- Result, B on the 4 new tasks at once (669408-669416, stage 1 only here; tools/joint_report_tdj.py, folders in hpc/nt/joint_eps.txt; 3 seeds). Mean eps, new tasks / never-added tasks,
  ours fwd; ours rev; at once: walker .124 / .336; .127 / .318; .090 / .310. cheetah .114 / .452; .207 / .461; .089 / .447. quadruped .159 / .186; .184 / .206; .108 / .157.
  Rule (within .05 of 'at once' on both), fwd order (the one of the sc_ runs): met on walker and cheetah, just missed on quadruped (.051 on the new tasks). Reverse order: met on walker only
  (cheetah .118, quadruped .076 behind on the new tasks). one_leg_balance (.20) , cheetah crawl (.22) and high (.35) stay the hardest even at once: not a cost of learning in sequence.
- Result, from scratch on the 4-task B WITHOUT retention (666420-666422; folders 2026-12-30_13-{06-12,06-12,10-10}_TDJonetask-{walker-kick_l,cheetah-crawl,quadruped-side_l}-s2; seed 1, mean of the
  last 5 evals), noret / ours. Mean of the 3 earlier added tasks: walker 223 / 371 (+148, met), cheetah 59 / 272 (+213, met), quadruped 368 / 377 (+8, NOT met).
  Per task: walker run 309 / 394, one_leg_balance 125 / 203, crawl 234 / 515, last kick_l 341 / 156. cheetah vel10 148 / 264, kick_b 8 / 303, jump 20 / 249, last crawl 372 / 94.
  quadruped high 64 / 181, up_vel 121 / 274, walk 920 / 675, last side_l 778 / 554. 4 added: walker 252 / 317, cheetah 137 / 227, quadruped 471 / 421.
  Never added vs zero-shot: walker -5.9% / -5.4%, cheetah -15.8% / +5.4%, quadruped +13.2% / -0.2%. So on quadruped noret is better overall on this seed.
- Launched seed 2 of both arms, 3 envs (6 runs). Same rule, on the mean of the seeds; seed 3 only if seed 2 leaves the answer open or confirms it for the paper.
- Result, from scratch on the B trained on the 4 tasks at once (669408, 669411, 669414; folders 2026-12-30_13-{41-25,42-35,42-39}_TDJonetask-{walker-kick_l,cheetah-crawl,quadruped-side_l}-s2;
  seed 1, mean of the last 5 evals). 4 added tasks, zero-shot / noret / ours / at once: walker 296 / 252 / 317 / 304, cheetah 196 / 137 / 227 / 213, quadruped 316 / 471 / 421 / 484.
  Never added vs zero-shot, at once: -2.9% / -0.8% / +0.2%. Per task at once: run 411, one_leg_balance 110, crawl 514, kick_l 180; vel10 202, kick_b 261, jump 260, crawl 130;
  high 139, up_vel 561, walk 660, side_l 575. So ours is level with the reference on walker and cheetah and 63 below on quadruped (up_vel 274 vs 561, a task that varies a lot between runs).
  The reference itself gains only +8 (walker) and +17 (cheetah) over the pretrained FB: the ceiling there is not the sequential learning of B. B's reward on the policy's own states:
  one_leg_balance seen 461 / true 103, high 391 / 167 (exploited error); kick_l 185 / 187, up_vel 536 / 542 (right).
- User (2026-12-30): upper bound, 100% of the training on the new task, walker, 1 seed. up_walker_only_{run,one_leg_balance,crawl,kick_l}_s1: our 4-task B frozen, L / F / actor from scratch, every z = the
  task's z, FB loss, 1M updates (diagnostic). Read against the sc_ run of the same B and seed (all z mixed: run 394, one_leg_balance 203, crawl 515, kick_l 156), mean of the last 5 evals.
  Reading fixed BEFORE, per task: >= +100 -> sharing F / pi between all the z costs that much; otherwise the limit is in what B's reward asks for (QCAL: r_hat return >> true return) or in learning
  F with this B (Q >> r_hat return, or both low).
- compare_b (job 677779, V100, 5 min; tools/compare_b.py, hpc/nt/compare_b.txt; mean of seeds 1-3): pretrained B vs our 4-task B.
  Conditioning (cond of E[B B^T]): walker 18 -> 5, quadruped 3.1 -> 2.3 (better), cheetah 55 -> 144 (worse; 'at once' 2113, an almost dead direction). Not the general cause.
  Autocorrelation of B over 10 steps: walker .21 -> .18, quadruped .29 -> .29, cheetah .85 -> .74; without retention .03 / .11 / .10 (B becomes fast). Sensitivity to noise unchanged.
  Top 0.1% states by r_hat, new tasks, real mean reward with ours: one_leg_balance .93, crawl .99, kick_l 1.00, cheetah crawl .91, high .82 (pretrained B: .32, .47, .48, .42, .49). So the top of r_hat is
  right ON THE DATASET: the exploited error (one_leg_balance r_hat 431-461 vs true 103-236) is on states the policy reaches and the dataset hardly contains. This corrects the guess made before the job.
  The rewards the pretrained B misses are the short-lived ones in the data: autocorrelation of r over 10 steps: one_leg_balance .04, crawl .12, kick_l .11, cheetah crawl .17, kick_b -.44
  (run .39, vel10 .85, quadruped walk .40).
- Seed 2 of 'from scratch on the 4-task B', ours vs noret (672660-672665, all completed, ~1 h each; folders in hpc/nt/scratch_report.txt; tools/scratch_report_tdj.py). Mean return of the 3 earlier
  added tasks, noret -> ours, seeds 1 / 2: walker 223 -> 371 / 180 -> 347 (mean +157); cheetah 59 -> 272 / 148 -> 253 (+158); quadruped 368 -> 377 / 491 -> 461 (-11).
  Rule (>= +50 on the mean of the seeds): MET on walker and cheetah, NOT on quadruped. 4 added tasks, noret / ours: walker 234 / 312, cheetah 150 / 217, quadruped 527 / 452 (noret better, both seeds).
  Never added vs zero-shot, noret / ours: walker -5.9, -16.1% / -5.4, -6.3%; cheetah -15.8, -36.8% / +5.4, -6.5%; quadruped +13.2, +19.4% / -0.2, +8.3%.
  Seed 3 is put off: the training of F / pi is likely to change, and these runs would have to be redone.
- Result of the 100% runs (678035-678038, ~34 min each; folders 2026-12-30_15-{04-53,05-24,05-24,05-23}_TDJonetask-walker-{run,one_leg_balance,crawl,kick_l}-s2; seed 1, our 4-task B, from scratch, 1M
  updates, mean of the last 5 evals). Shared z -> 100% on the task: run 394 -> 463 (+69), one_leg_balance 203 -> 165 (-38), crawl 515 -> 770 (+255), kick_l 156 -> 360 (+204). Rule (+100): met on
  crawl and kick_l: B is good enough there, the loss comes from one F / pi for all z. one_leg_balance: discounted return seen by B 2074 vs true 455 (100% on the task): B's reward is wrong on the
  states the policy reaches.
- User: bigger networks, walker, 1 seed: sc_walker_4tasksbig_s1 (new flags s2_width=2048 s2_depth=2, F and actor; everything else as sc_walker_4tasks_s1, 2M updates, no task favoured).
  Reading fixed BEFORE vs sc_walker_4tasks_s1 (added 317: run 394, one_leg_balance 203, crawl 515, kick_l 156; never added 608): capacity is a cause if crawl and kick_l together gain >= 100 on
  average (the 100% runs: +230) and the never-added tasks do not fall by more than 5%.

- New task sets, B only: ch2_{walker,cheetah,quadruped}_{noret,ours1ken}_fwd_s1 (all stages of the chain from the pretrained model; models/ch2). Written before the results: go on to the policies of an
  env if, at the end of the chain, the mean eps of the tasks before the last one is lower with ours than without retention, and ours is lower than the pretrained B on the mean of all the new tasks.
- Result (jobs 682780-682785, 4-8 min each, all completed; run folders in hpc/nt/ch2_eps.txt; seed 1; eps at the end of the chain, pretrained B / noret / ours):
  tasks before the last one: walker .602 / .874 / .112, cheetah .718 / .724 / .239, quadruped .539 / .689 / .159; all the new tasks: .676 / .882 / .235, .626 / .546 / .188, .549 / .618 / .210;
  never added: .530 / .877 / .523, .480 / .521 / .486, .287 / .428 / .386. The rule is met in the 3 envs. Walker lie_down (last) is hardly learned: .972 -> .913 noret, .727 ours.
- one2_{env}_{noret,ours1ken}_s1: B with ONE new task from the pretrained model, for the tasks of the new sets that are not the first of a chain and, for high, the existing rt_ runs (result 1 of the paper order).
- Result 1 on the new sets, seed 1 (683468-683473 + stage 1 of ch2_ + rt_quadruped_high; folders in hpc/nt/one2_eps.txt; tools/new_sets_report.py), eps pretrained B / noret / ours, mean over the tasks:
  new task: walker .676 / .232 / .261, cheetah .626 / .066 / .123, quadruped .549 / .186 / .182; every other task: .561 / .680 / .576, .517 / .500 / .515, .317 / .388 / .348.
  lie_down alone is not learned (.972 -> .926 noret, .956 ours). Without retention cheetah loses nothing on the other tasks after ONE task.
- sc2_walker_one_crawl_{pre,noret,ours1ken}_s1: result 2 of the paper order, from scratch (2M steps, no extra attention), first 3 of 9 walker runs. Written before the results: continue with walk_backward,
  splits, lf_jump if ours beats the old B on crawl by >= 100 and the mean of the other tasks is within 5% of the old B's; otherwise stop and look at the training.
- Result of sc2_walker_one_crawl_* (684039-684041, ~1 h each, completed; folders 2026-12-30_16-{28-13,29-21,31-48}_TDJonetask-walker-crawl-s2 = pretrained B / noret / ours; seed 1; mean of the last 5
  evals): crawl 286 / 585 / 485; the 19 other tasks 553 / 465 / 498. Rule: crawl +199 (met), others -10% vs the old B (NOT met, limit 5%): the other 6 walker runs are not launched.
  Over all 20 evals: crawl 303 / 625 / 500, others 527 / 451 / 510 (ours -3%).
- Seeds 2 and 3 of the B tables on the new sets: ch2_*_s{2,3} and one2_*_s{2,3} (24 jobs of 2-7 min).
- B tables on the new sets, seeds 1-3 (688791-688814 all completed): docs/results/reconstruction_new_sets.md, with folders. Sequence, all the new tasks, pretrained B / noret / ours: walker .672 / .858 / .238,
  cheetah .617 / .521 / .170, quadruped .537 / .618 / .215; ours below noret in 3 of 3 seeds in every env for the new, earlier and never-added tasks. Never added vs the pretrained B: quadruped .287 -> .380 (worse).
- sc2_walker_one_crawl_{pre,ours1ken}_s{2,3}: is the drop of the other tasks (-10% in seed 1, mostly splits and split) real? Same rule, on the mean of the 3 seeds (mean of the last 5 evals): crawl >= +100
  and the other tasks within 5% of the old B -> go on to walk_backward, splits, lf_jump; otherwise work on the policy training. noret seeds 2-3 only after that.
- Result of the bigger-network run (681072, completed, 2 h 19; folder 2026-12-30_15-45-00_TDJonetask-walker-kick_l-s2; 2048 x 2, seed 1, mean of the last 5 evals) vs normal size (661283): crawl 515 -> 509,
  kick_l 156 -> 183, 4 added tasks 317 -> 312, never added 608 -> 531 (-13%). Rule (crawl and kick_l >= +100 on average, never added within 5%): NOT met. Network size is not pursued; no cheetah run.
- Result of sc2_walker_one_crawl_{pre,ours1ken}_s{2,3} (689323-689326, ~1 h each, completed; folders 2026-12-30_18-44-02_TDJonetask-walker-crawl-s2 = pre s2, .._18-44-02_.._1 = ours s2, .._18-44-02_.._2 = pre s3,
  .._18-44-05_.. = ours s3), with seed 1; mean of the last 5 evals, mean ± std of 3 seeds, old B / ours: crawl 294 ± 37 / 503 ± 18 (seeds 286, 261, 333 / 485, 522, 501); the 19 other tasks 564 ± 28 / 559 ± 52
  (553, 543, 596 / 498, 583, 594), -1%. Rule (crawl >= +100, others within 5%): MET. The -10% of seed 1 was not reproduced: splits 829, 823, 885 / 389, 887, 939; split 816, 794, 904 / 526, 805, 765 (split still
  lower with ours in 3 of 3 seeds). Per task the largest changes: walk_backward +95, one_leg_balance +62, walk +57; split -139, splits -107 (seed 1).
- With multi_task_frac=0 and s2_scratch=1 the task latent never enters the training, so the three old-B runs are the old-B column of every one-task experiment of walker: no old-B run per task.
- Launched: sc2_walker_one_{walk_backward,splits,lf_jump}_ours1ken_s1 and sc2_walker_one_crawl_noret_s{2,3}. Written before the results: a task gets seeds 2-3 if, in seed 1, ours beats the old B of seed 1 on the
  new task (walk_backward 498, splits 829, lf_jump 265); all the tasks are reported in the paper table whatever the result.
- Result (694600-694604, ~1 h each, completed; mean of the last 5 evals). Our B with ONE new task, seed 1, new task, old B of seed 1 / ours; the 19 other tasks: walk_backward 498 / 684, others 542 / 537
  (folder 2026-12-30_19-50-18_TDJonetask-walker-walk_backward-s2); splits 829 / 984, others 525 / 543 (.._19-50-18_TDJonetask-walker-splits-s2); lf_jump 265 / 374, others 555 / 555
  (.._19-50-18_TDJonetask-walker-lf_jump-s2). The rule for seeds 2-3 is met by the 3 tasks.
  B WITHOUT retention on crawl, seeds 2-3 (folders .._19-50-18_TDJonetask-walker-crawl-s2 and .._19-50-19_TDJonetask-walker-crawl-s2), with seed 1, mean ± std of 3 seeds, old B / noret / ours:
  crawl 294 ± 37 / 503 ± 95 / 503 ± 18; the 19 other tasks 564 ± 28 / 457 ± 17 / 559 ± 52 (noret 465, 468, 437; ours 498, 583, 594: ours higher in 3 of 3 seeds). Lost without retention: splits 846 -> 218,
  lie_down 745 -> 170, squat2 600 -> 313, handstand 516 -> 247.
- Launched: sc2_walker_one_{walk_backward,splits,lf_jump}_ours1ken_s{2,3} (6 runs) and the first task of the two other envs, seed 1: sc2_cheetah_one_crawl_{pre,ours1ken}_s1, sc2_quadruped_one_spin_{pre,ours1ken}_s1.
  Written before the results, per env: continue (other tasks, then seeds) if ours beats the old B on the new task by >= 100 and the other tasks are within 5% of the old B's; otherwise look at the training first.
- Result (698209-698218, ~1 h each, completed; mean of the last 5 evals; folders 2026-12-30_{20-56-06,20-59-18,20-59-39,21-00-01,21-00-22}_TDJonetask-walker-*-s2 and 2026-12-30_{21-00-25,21-01-55}_TDJonetask-cheetah-crawl-s2,
  2026-12-30_{21-02-11,21-02-31}_TDJonetask-quadruped-spin-s2 = old B, ours). Walker, one new task, 3 seeds, old B / ours, new task; the 19 other tasks: crawl 294 ± 37 / 503 ± 18; 564 / 559.
  walk_backward 543 ± 41 / 700 ± 101; 551 / 536. splits 846 ± 34 / 971 ± 20; 535 / 558. lf_jump 254 ± 68 / 342 ± 36; 566 / 549. Ours higher in every seed of every task. splits falls when another task is learned
  (-107 with crawl, -191 with walk_backward, -358 with lf_jump).
  Cheetah crawl, seed 1: 121 / 5, others 462 / 450: rule NOT met. Quadruped spin, seed 1: 264 / 352 (+89 < 100), others 494 / 489 (-1%): rule NOT met, just.
- Why cheetah crawl fails (QCAL): on the policy's own path r_hat of our B is ~0, as the true reward (B is right), but Q = 1483: F is wrong. Smallest eigenvalue of E[B B^T], cheetah: our one-task B 0.0008,
  'at once' 0.0013, pretrained 0.084, our 4-task B 0.217, noret 0.962; crawl returns 5, 130, 121, 94, 372. Hypothesis: an almost dead direction of B carries the task, so z = E[r B] hardly shows it to F and pi.
- New flag s2_whiten=1 (off by default): the frozen B is sphere(Sigma^-1/2 B(s)); LLM-FB's training whitens too, it was the step missing in ours. sc2_{cheetah_one_crawl_{pre,ours1ken},walker_one_crawl_ours1ken}wh_s1.
  Written before the results: whitening is adopted for ALL the B (old B included) if on cheetah crawl ours + whitening beats old B + whitening by >= 100 with the other tasks within 5%, and walker crawl with ours
  loses no more than 50 on crawl and 5% on the others vs no whitening. If adopted, the runs of the paper table are redone with it.
- User (2026-12-30): adaptation must be fast: fine-tune, with fewer steps. How many are needed, from scratch (walker, ours, mean of the 4 one-task experiments, 3 seeds, sc2_ runs above), new task: 487 at 100k, 582 at
  200k, 576 at 300k, 630 at 500k, 642 at 1M, 636 at 2M; the other tasks 495, 504, 521, 551, 563, 555. So 500k is about enough from scratch.
- ft_{walker_one_{crawl,walk_backward,splits,lf_jump}_ours1ken,walker_one_crawl_pre,cheetah_one_crawl_{pre,ours1ken},quadruped_one_spin_{pre,ours1ken}}_s1: L, F, actor from the pretrained ones, trained adapter
  (ridge auto, floor 0.5), FB loss, z = 0.5 uniform + 0.5 B(s'), no attention to the new task, no neighbourhood z, 300k steps, eval every 20k (step 0 = zero-shot through the adapter). ft_*_pre = old B.
  Written before the results, walker, seed 1, mean of the last 5 evals: fine-tuning replaces the training from scratch if the new-task mean of the 4 tasks is at most 50 below the 2M from-scratch runs of the same
  seed (632) and the other tasks lose at most 5% vs the pretrained FB at zero-shot. The number of steps is then read on the curves.
- User: fine-tuning with 500k steps. ft5_* = the same 9 runs as ft_* (300k) with 500k steps; same rule, on the last 5 evals (420k-500k). The ft_* runs are superseded.
- Whitening, result (701954-701956, ~1 h, completed; folders 2026-12-30_22-08-06_TDJonetask-cheetah-crawl-s2_1 = old B, .._cheetah-crawl-s2 = ours, .._walker-crawl-s2 = ours; seed 1, last 5 evals): cheetah crawl
  old B / ours, whitened 142 / 99 (not whitened 121 / 5), others 492 / 498; walker crawl ours 480 (485), others 585 (498). Rule NOT met on cheetah (ours below the old B): whitening is dropped.
- User OK: the 9 ft_* (300k) runs were cancelled (703155-703163), replaced by ft5_*.
- Fine-tuning 500k, result (703202-703210, 17-23 min each, completed; folders 2026-12-30_22-46-59_TDJonetask-{cheetah-crawl-s2 ours, cheetah-crawl-s2_1 old B, quadruped-spin-s2_3 ours, quadruped-spin-s2_1 old B,
  walker-crawl-s2 ours}, 2026-12-30_22-47-03_TDJonetask-walker-{crawl-s2 old B, lf_jump-s2, splits-s2, walk_backward-s2}; seed 1, mean of the last 5 evals; zero-shot = one eval, 5 episodes).
  New task, zero-shot / old B fine-tuned / ours fine-tuned / ours from scratch 2M; others, same order:
  walker crawl 292 / 311 / 429 / 485; 572 / 535 / 548 / 498. walk_backward 606 / 549 / 631 / 684; 556 / 522 / 545 / 537. splits 827 / 747 / 985 / 984; 544 / 512 / 523 / 543. lf_jump 370 / 198 / 314 / 374; 568 / 541 / 577 / 555.
  cheetah crawl 152 / 135 / 322 / 5; 505 / 507 / 487 / 450. quadruped spin 170 / 109 / 284 / 352; 485 / 482 / 472 / 489.
  Rule: walker new-task mean 590 vs 632 (-42, limit 50), others -4.3% at worst vs zero-shot (limit 5%): MET. Fine-tuning with 500k steps replaces the training from scratch for result 2.
  Walker lf_jump stays below zero-shot. Mean of the 4 walker tasks by steps: 401 at 20k, 466 at 80k, 558 at 200k, 564 at 280k, 591 at 300k, 600 at 500k: about 300k steps are enough.
- Launched: ft5_* for the other tasks of cheetah (lf_jump, stand_back, lie_on_back) and quadruped (sidestep, walk_backward, high), ours, seed 1; old B = the run already done of the env. Written before the results:
  seeds 2-3 for the 3 envs if, per env, ours beats the old B on >= 3 of 4 tasks and the others are within 5% of zero-shot on average.
- Fine-tuning 500k, other tasks (704195-704200, 17-21 min each, completed; folders 2026-12-30_23-15-03_TDJonetask-cheetah-{lf_jump,stand_back,lie_on_back}-s2, 23-15-10_..-quadruped-sidestep-s2,
  23-15-39_..-quadruped-walk_backward-s2, 23-15-59_..-quadruped-high-s2; seed 1, last 5 evals). New task, zero-shot (1 eval) / old B fine-tuned / ours fine-tuned:
  cheetah lf_jump 624 / 623 / 599, stand_back 407 / 549 / 566, lie_on_back 637 / 650 / 892; quadruped sidestep 213 / 305 / 377, walk_backward 266 / 223 / 320, high 117 / 202 / 168.
  Mean of the 4 tasks: walker 524 / 451 / 590, cheetah 455 / 489 / 595, quadruped 192 / 210 / 287; the other tasks, ours vs zero-shot: -2.1%, +1.2%, -0.1%. Ours above the old B on 4, 3, 3 of 4 tasks:
  the rule for seeds 2-3 is MET in the 3 envs. high: B's error stays .365 and r_hat return 315 >> true 93 (exploited error of B); its reconstruction is the weakest of the set.
- Launched seed 2 (ft5_{walker,cheetah,quadruped}_one_set{a,b}_s2: 6 jobs, 15 runs of about 20 min); seed 3 follows if, with seeds 1-2, ours is still above the old B on the mean of the 4 tasks in each env.
- Fine-tuning 500k, seed 2 (705436-705441, 33-68 min per job of 2-3 runs, all completed). Mean of seeds 1-2, last 5 evals, zero-shot / old B fine-tuned / ours fine-tuned, mean of the 4 one-task experiments:
  walker 506 / 427 / 576, cheetah 529 / 547 / 619, quadruped 178 / 200 / 279 (seed 2 alone: 489 / 402 / 562, 603 / 605 / 643, 165 / 190 / 271); the other tasks, ours vs zero-shot: -0.6%, +2.0%, -0.4%.
  Per task, old B / ours, mean of 2 seeds: walker crawl 287 / 399, walk_backward 551 / 638, splits 688 / 966, lf_jump 181 / 301 (zero-shot 357); cheetah crawl 166 / 204, lf_jump 570 / 653, stand_back 733 / 732,
  lie_on_back 719 / 887; quadruped spin 166 / 290, sidestep 270 / 363, walk_backward 193 / 295, high 169 / 167. Rule MET in the 3 envs: seed 3 launched (ft5_*_one_set{a,b}_s3).
  Cheetah crawl seed 2: old B 197 / ours 86; the curve rises to 511 at 260k, then falls to 10-80: unstable, and at the end B's reward is exploited (r_hat return 687, true 139). Folders of seed 2:
    walker/one_crawl_pre_s2  2026-12-30_23-39-49_TDJonetask-walker-crawl-s2
    walker/one_crawl_ours1ken_s2  2026-12-31_00-02-47_TDJonetask-walker-crawl-s2
    walker/one_walk_backward_ours1ken_s2  2026-12-31_00-24-56_TDJonetask-walker-walk_backward-s2
    walker/one_splits_ours1ken_s2  2026-12-30_23-39-49_TDJonetask-walker-splits-s2
    walker/one_lf_jump_ours1ken_s2  2026-12-31_00-05-30_TDJonetask-walker-lf_jump-s2
    cheetah/one_crawl_pre_s2  2026-12-30_23-39-49_TDJonetask-cheetah-crawl-s2
    cheetah/one_crawl_ours1ken_s2  2026-12-30_23-56-54_TDJonetask-cheetah-crawl-s2
    cheetah/one_lf_jump_ours1ken_s2  2026-12-31_00-13-27_TDJonetask-cheetah-lf_jump-s2
    cheetah/one_stand_back_ours1ken_s2  2026-12-30_23-40-16_TDJonetask-cheetah-stand_back-s2
    cheetah/one_lie_on_back_ours1ken_s2  2026-12-30_23-56-54_TDJonetask-cheetah-lie_on_back-s2
    quadruped/one_spin_pre_s2  2026-12-30_23-40-58_TDJonetask-quadruped-spin-s2
    quadruped/one_spin_ours1ken_s2  2026-12-31_00-01-47_TDJonetask-quadruped-spin-s2
    quadruped/one_sidestep_ours1ken_s2  2026-12-31_00-23-14_TDJonetask-quadruped-sidestep-s2
    quadruped/one_walk_backward_ours1ken_s2  2026-12-30_23-41-09_TDJonetask-quadruped-walk_backward-s2
    quadruped/one_high_ours1ken_s2  2026-12-31_00-01-35_TDJonetask-quadruped-high-s2
- 2026-12-31. Sequences launched: sq_{walker,cheetah,quadruped}_{noret,ours1ken}_{o1,o2,o3}_s1 (18 jobs, tools/queue_sequence_tdj.py; design and reading in docs/decisions.md 2026-12-31). Seeds 2-3 of ours follow
  once the seed-1 jobs are seen to run correctly and the ft5_ seed-3 runs (their first stage) are finished.
- Result 2 complete: fine-tuning 500k, one new task, 3 seeds (seed 3 = 707900-707911, all completed). Table and the 45 run folders: docs/results/policy_one_task.md (tools/one_task_policy_report.py).
  Mean of the 4 tasks, pretrained / old B / ours: walker 526 / 467 / 587, cheetah 478 / 533 / 616, quadruped 157 / 198 / 289; ours above the old B in 3 of 3 seeds in each env, 30 of 36 task-seed pairs.
  Other tasks, pretrained / ours: 581 / 562 (-3.2%), 489 / 508, 476 / 485. No gain: cheetah crawl (149 / 163 ± 138), quadruped high (157 / 156). Cheetah stand_back +25, within the spread of the seeds.
- Sequences, seed 1: stages 2-3 train as planned, no error. Seeds 2-3 of ours submitted (18 jobs, sq_*_ours1ken_{o1,o2,o3}_s{2,3}).
- Result 3, seed 1, 3 orders (708842-708860, 51-94 min each, all completed; tools/sequence_report.py). End of the sequence, mean of the last 5 evals, mean of the 3 orders, pretrained / old B fine-tuned (500k, one stage) /
  noret / ours. 4 new tasks: walker 524 / 451 / 474 / 615, cheetah 455 / 489 / 496 / 579, quadruped 192 / 210 / 240 / 289. 3 earlier tasks: 557 / 484 / 449 / 653, 450 / 496 / 486 / 594, 200 / 211 / 224 / 297.
  Last task: walker 548 / 501, cheetah 523 / 535, quadruped 287 / 262 (noret / ours). Never added: 567 / 541 / 543 / 544, 488 / 474 / 472 / 486, 581 / 562 / 548 / 588.
  Reading of 2026-12-31 (ours above noret on the 3 earlier AND the 4 new tasks): MET in the 3 envs, and in each of the 9 env-order pairs (smallest gap cheetah o1: +25 and +17). One seed of the baseline.
  Cheetah crawl is lost by both arms (36 / 49, pretrained 152). Folders of the last stage:
    cheetah/noret_o1_s1/pi4_lie_on_back  708845  2026-12-31_01-59-06_TDJonetask-cheetah-lie_on_back-s2
    cheetah/noret_o2_s1/pi4_crawl  708851  2026-12-31_02-01-12_TDJonetask-cheetah-crawl-s2
    cheetah/noret_o3_s1/pi4_lf_jump  708857  2026-12-31_02-00-52_TDJonetask-cheetah-lf_jump-s2
    cheetah/ours1ken_o1_s1/pi4_lie_on_back  708846  2026-12-31_01-38-41_TDJonetask-cheetah-lie_on_back-s2
    cheetah/ours1ken_o2_s1/pi4_crawl  708852  2026-12-31_01-44-44_TDJonetask-cheetah-crawl-s2
    cheetah/ours1ken_o3_s1/pi4_lf_jump  708858  2026-12-31_01-44-52_TDJonetask-cheetah-lf_jump-s2
    quadruped/noret_o1_s1/pi4_high  708847  2026-12-31_02-09-43_TDJonetask-quadruped-high-s2
    quadruped/noret_o2_s1/pi4_spin  708853  2026-12-31_02-12-45_TDJonetask-quadruped-spin-s2
    quadruped/noret_o3_s1/pi4_sidestep  708859  2026-12-31_02-11-50_TDJonetask-quadruped-sidestep-s2
    quadruped/ours1ken_o1_s1/pi4_high  708848  2026-12-31_01-47-43_TDJonetask-quadruped-high-s2
    quadruped/ours1ken_o2_s1/pi4_spin  708854  2026-12-31_01-53-28_TDJonetask-quadruped-spin-s2
    quadruped/ours1ken_o3_s1/pi4_sidestep  708860  2026-12-31_01-54-24_TDJonetask-quadruped-sidestep-s2
    walker/noret_o1_s1/pi4_lf_jump  708842  2026-12-31_02-10-53_TDJonetask-walker-lf_jump-s2
    walker/noret_o2_s1/pi4_crawl  708849  2026-12-31_02-17-20_TDJonetask-walker-crawl-s2
    walker/noret_o3_s1/pi4_walk_backward  708855  2026-12-31_02-16-07_TDJonetask-walker-walk_backward-s2
    walker/ours1ken_o1_s1/pi4_lf_jump  708843  2026-12-31_01-54-01_TDJonetask-walker-lf_jump-s2
    walker/ours1ken_o2_s1/pi4_crawl  708850  2026-12-31_01-55-39_TDJonetask-walker-crawl-s2
    walker/ours1ken_o3_s1/pi4_walk_backward  708856  2026-12-31_01-57-10_TDJonetask-walker-walk_backward-s2
- Result 3, ours with 3 seeds (seeds 2-3 = 710748-710765, all completed). Table and folders: docs/results/policy_sequence.md. End of the sequence, mean of 3 orders and 3 seeds, pretrained / old B / ours, 4 new tasks:
  walker 526 / 467 / 612 ± 14, cheetah 478 / 533 / 606 ± 30, quadruped 157 / 198 / 286 ± 34; ours above both in 27 of 27 sequences. Never added, pretrained / ours: 591 / 593, 492 / 510, 582 / 592.
  Seed 1 against no retention (474, 496, 240): 615, 579, 289. Cheetah crawl: 142 with ours, 154 pretrained: no gain. No retention, seeds 2-3: proposed to the user, not launched (the user asked for 1 seed).

## 2026-12-31: fixed adapter W, cheetah (user)
- ft5_cheetah_one_{lf_jump,lie_on_back}_ours1kenfixw_s1: Result 2 setup (ours, 500k, floor 0.5 on the initial W), only change s2_train_w=0. Two tasks, seed 1, no sequence.
  Compared with ft5_cheetah_one_{lf_jump,lie_on_back}_ours1ken_s1 (trained W). Tasks chosen because they have the clearest gains on cheetah with the trained W. One seed: a screen only.
- Results (jobs 725600, 725601; folders 2026-12-31_09-58-24_TDJonetask-cheetah-{lf_jump,lie_on_back}-s2; hpc/nt/ft5/fixw.txt), seed 1, mean of the last 5 evals, old B / fixed W / trained W:
  lf_jump 623 / 593 / 599; lie_on_back 650 / 822 / 892. Other tasks (mean) 467 / 480 / 486 and 464 / 459 / 481.
  Fixed W is level on lf_jump and 70 lower on lie_on_back (one low eval, 672; the 4 others 834-889). At 100k on lie_on_back: 212 fixed vs 776 trained; level from 140k (850 vs 796).
  With the 0.5 floor, training W is therefore not shown to be needed (one seed, 2 tasks). The raw least-squares W (no floor) was not tested here: its smallest singular value is 0.055 / 0.008.

## 2026-12-31: adapter ablation, fixed W with and without the floor, all envs (user)
- Result 2 setup (ours, one new task, 500k, seed 1, the 4 tasks of each env). Arms: trained W + floor 0.5 (= Result 2), fixed W + floor 0.5 (ours1kenfixw), fixed W without floor (ours1kenfixnf: s2_train_w=0 s2_sv_floor=0).
  Jobs ft5_{walker,cheetah,quadruped}_{fixnf,fixw}_s1, 22 runs (cheetah lf_jump and lie_on_back with the floor were already done). Not covered: trained W without the floor.
  Reading, fixed before the results: mean of the 4 new tasks per env, last 5 evals; one seed, so differences below the seed std of Result 2 (19-25) count as level.
- Seeds 2 and 3 of both fixed-W arms added (user: three seeds): ft5_{walker,cheetah,quadruped}_{fixnf,fixw}_s{2,3}, 48 runs in 12 jobs, launched after seeing part of the seed-1 results.
- Seed 1 complete (jobs 727722-727727 + 725600, 725601; no errors), mean of the 4 new tasks, last 5 evals: old B / fixed no floor / fixed + floor / trained + floor:
  walker 451 / 521 / 597 / 590; cheetah 489 / 454 / 504 / 595; quadruped 210 / 239 / 284 / 287. Other tasks: walker 527 / 556 / 547 / 548, cheetah 478 / 474 / 474 / 486, quadruped 474 / 473 / 471 / 483.
  Floor (fixed W): +76 / +50 / +45, above the preset margin in the 3 envs. Training W (with floor): -7 / +91 / +3; the cheetah gap is mostly crawl (35 vs 322, trained W unstable across seeds: 322 / 86 / 82). Seeds 2-3 running.
  Folders:
  727722 2026-12-31_11-08-30_TDJonetask-walker-crawl-s2_1 = walker/one_crawl_ours1kenfixnf_s1
  727722 2026-12-31_11-31-15_TDJonetask-walker-walk_backward-s2 = walker/one_walk_backward_ours1kenfixnf_s1
  727722 2026-12-31_11-53-47_TDJonetask-walker-splits-s2 = walker/one_splits_ours1kenfixnf_s1
  727722 2026-12-31_12-16-19_TDJonetask-walker-lf_jump-s2 = walker/one_lf_jump_ours1kenfixnf_s1
  727723 2026-12-31_11-08-30_TDJonetask-cheetah-crawl-s2_1 = cheetah/one_crawl_ours1kenfixnf_s1
  727723 2026-12-31_11-27-13_TDJonetask-cheetah-lf_jump-s2 = cheetah/one_lf_jump_ours1kenfixnf_s1
  727723 2026-12-31_11-45-56_TDJonetask-cheetah-stand_back-s2 = cheetah/one_stand_back_ours1kenfixnf_s1
  727723 2026-12-31_12-03-38_TDJonetask-cheetah-lie_on_back-s2 = cheetah/one_lie_on_back_ours1kenfixnf_s1
  727724 2026-12-31_11-08-30_TDJonetask-quadruped-spin-s2_1 = quadruped/one_spin_ours1kenfixnf_s1
  727724 2026-12-31_11-29-12_TDJonetask-quadruped-sidestep-s2 = quadruped/one_sidestep_ours1kenfixnf_s1
  727724 2026-12-31_11-49-23_TDJonetask-quadruped-walk_backward-s2 = quadruped/one_walk_backward_ours1kenfixnf_s1
  727724 2026-12-31_12-09-41_TDJonetask-quadruped-high-s2 = quadruped/one_high_ours1kenfixnf_s1
  727725 2026-12-31_11-08-30_TDJonetask-walker-crawl-s2 = walker/one_crawl_ours1kenfixw_s1
  727725 2026-12-31_11-30-37_TDJonetask-walker-walk_backward-s2 = walker/one_walk_backward_ours1kenfixw_s1
  727725 2026-12-31_11-52-13_TDJonetask-walker-splits-s2 = walker/one_splits_ours1kenfixw_s1
  727725 2026-12-31_12-13-47_TDJonetask-walker-lf_jump-s2 = walker/one_lf_jump_ours1kenfixw_s1
  727726 2026-12-31_11-08-30_TDJonetask-cheetah-crawl-s2 = cheetah/one_crawl_ours1kenfixw_s1
  727726 2026-12-31_11-27-13_TDJonetask-cheetah-stand_back-s2 = cheetah/one_stand_back_ours1kenfixw_s1
  727727 2026-12-31_11-08-30_TDJonetask-quadruped-spin-s2 = quadruped/one_spin_ours1kenfixw_s1
  727727 2026-12-31_11-29-51_TDJonetask-quadruped-sidestep-s2 = quadruped/one_sidestep_ours1kenfixw_s1
  727727 2026-12-31_11-50-10_TDJonetask-quadruped-walk_backward-s2 = quadruped/one_walk_backward_ours1kenfixw_s1
  727727 2026-12-31_12-10-32_TDJonetask-quadruped-high-s2 = quadruped/one_high_ours1kenfixw_s1
- Adapter ablation complete, 3 seeds (jobs 730470-730481, no errors; table and 72 run folders: docs/results/adapter_ablation.md). Mean of the 4 new tasks, old B / fixed no floor / fixed + floor / trained + floor:
  walker 467 / 520 / 597 / 587; cheetah 533 / 471 / 575 / 616; quadruped 198 / 247 / 295 / 289.
  Floor (fixed W): +77 / +104 / +48, positive on 9/9 env-seed pairs. Training W (with floor): -10 / +41 / -6; cheetah per seed +91 / -1 / +33. Fixed + floor beats old B on 9/9 env-seed pairs. Other tasks level in all arms.
- For the paper: docs/results/README.md (index, settings, caveats), docs/results/finetuning_curve.md, tools/paper_extra_tables.py. docs/method.md marked out of date.

## 2026-12-31: baseline for the paper, fine-tuning on the new task only (user)
- Question (introduction of the paper): does fine-tuning the policy on one new task make it forget the others? Pretrained B, L / F / actor fine-tuned with every z = the latent of the new task (multi_task_frac=1),
  everything else as the 'old B' arm of result 2 (ft5_*_pre, 500k updates). A100 dev (user). tools/queue_naive_tdj.py; ft5_{walker,cheetah,quadruped}_naive{a,b}_s1: 12 runs in 6 jobs, seed 1 first.
  Reading, fixed before the results, per env, mean of the last 5 evals and of the 4 new tasks: the claim holds if the mean return of the other tasks falls by 20% or more vs the pretrained model of the same seed,
  and by more than in the 'old B' arm. The gain on the new task is reported whatever it is. Seeds 2-3 follow if seed 1 runs without error.
- Result, seed 1 (746878-746883, 64-77 min per job of 2 runs on A100 dev, no error; mean of the last 5 evals). Pretrained / old B fine-tuned on all tasks / fine-tuned on the new task only; mean of the 4 tasks:
  new task: walker 524 / 451 / 602, cheetah 455 / 489 / 644, quadruped 192 / 210 / 292; every other task: 560 / 527 / 173, 480 / 478 / 151, 483 / 474 / 349. Others vs pretrained: -69%, -69%, -28%.
  Rule (others -20% or more, and more than old B): MET in the 3 envs. Mean of the 3 envs: new 390 / 383 / 513, others 508 / 493 / 224.
  Note: with the OLD B, all the training on the new task raises its return about as much as ours does (seed 1, one new task: 590 / 595 / 287), so the features are not the only cause of the weak gain of 'old B, all tasks'.
  Folders:
    2026-12-31_18-36-12_TDJonetask-cheetah-crawl-s2
    2026-12-31_18-36-12_TDJonetask-cheetah-stand_back-s2
    2026-12-31_18-36-12_TDJonetask-quadruped-spin-s2
    2026-12-31_18-36-12_TDJonetask-quadruped-walk_backward-s2
    2026-12-31_18-36-12_TDJonetask-walker-crawl-s2
    2026-12-31_18-36-12_TDJonetask-walker-splits-s2
    2026-12-31_19-07-54_TDJonetask-cheetah-lf_jump-s2
    2026-12-31_19-07-54_TDJonetask-cheetah-lie_on_back-s2
    2026-12-31_19-10-33_TDJonetask-quadruped-sidestep-s2
    2026-12-31_19-10-49_TDJonetask-quadruped-high-s2
    2026-12-31_19-13-17_TDJonetask-walker-lf_jump-s2
    2026-12-31_19-13-40_TDJonetask-walker-walk_backward-s2
- Seeds 2 and 3 launched: ft5_*_naive{a,b}_s{2,3} (12 jobs, 24 runs).
- Complete, 3 seeds (746878-746883, 756753-756762, 765009-765010, no error): docs/results/policy_new_task_only.md. Mean of the 3 envs, pretrained / old B on all tasks / new task only: new 387 / 399 / 521,
  others 515 / 513 / 225. Others vs pretrained: walker -67 to -71%, cheetah -69 to -71%, quadruped -22 to -30%: the rule (-20%, and more than old B) is met in 9 of 9 env-seed pairs.
  Ours after one new task: 497 on the new task, 518 on the others.

## 2027-01-01: motivation of the paper, the missing steps (user's flow)
- User's flow, everything trained on the new task only: (1) the policy alone (F and B fixed), (2) F and the policy (B fixed), (3) B without retention, then F and the policy; each step removes one limit, (3) motivates retention.
  (2) exists (ft5_*_naive*, 3 seeds: new 387 -> 521, others 515 -> 225). New: (1) ft5_*_pionly{a,b}_s1 (new flag s2_freeze_f=1, W = I) and (3) ft5_*_noretnaive{a,b}_s1. 24 runs, 12 jobs, seed 1, A100 dev. tools/queue_motivation_tdj.py.
  Reading, fixed before the results, seed 1, mean of the last 5 evals, mean of the 4 tasks and of the 3 envs: 'F limits the policy' if (2) - (1) >= 50 on the new task; 'B limits F and the policy' if (3) - (2) >= 50.
  Seeds 2-3 only for the steps that are kept in the paper.
- Existing runs, B updated WITHOUT retention on one task, then F and the policy on ALL z (stage 1 of sq_*_noret_o{1,2,3}_s1, 9 env-task pairs, seed 1), pretrained / old B all z / old B new task only / no-retention B all z:
  new task 360 / 347 / 463 / 492; others 510 / 496 / 212 / 490 (walker 561 -> 475, cheetah 484 -> 497, quadruped 484 -> 499). So after ONE task, missing retention costs little on the others except on walker.
- Step 4 (user): B without retention on one task, then F and the policy on ALL z. And the no-retention sequences, seeds 2 and 3 (sq_*_noret_o{1,2,3}_s{2,3}, 18 jobs, same scripts as seed 1). H100 dev, overflow to H100 t3 (user).
  The first stage of each sequence is a step 4 run (3 of the 4 tasks per env); the fourth task (walker walk_backward, cheetah lf_jump, quadruped sidestep), seeds 1-3, is in ft5_<env>_noret_<task> (3 jobs, tools/queue_step4_tdj.py).
  Reading, written after seed 1 of 3 tasks was seen and before the rest: 3 seeds, 4 tasks, mean of the last 5 evals. 'Without retention in B the other tasks are lost after one task' if the others are at least 5% below
  the old B fine-tuned on all z (ft5_*_pre, same training, only B differs) in at least 2 of the 3 envs. Otherwise retention is motivated with the end of the sequences, by the rule of docs/decisions.md (ours above no retention on the 3 earlier tasks AND on the 4 new tasks), now with 3 seeds.
