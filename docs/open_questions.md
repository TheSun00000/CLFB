# Open questions for Nazim (2026-12-16, written by Claude before stopping)

Context: docs/onetask_plan.md (Status), docs/journal.md (2026-12-16 entries). Reports: `python tools/recon_report.py` -> hpc/recon/report.md
(paired seeds, prefix rp_), `python tools/recon_report.py --prefix rc` -> report_rc.md (first round).

1. **The no-retention baseline is weak.** In the B stage L_FB is off (`fb_objective off`, fixed), so without retention nothing holds B's reward
   structure: the drift control (no new task, no retention) loses as much as noret (walker: +0.06..+0.60 eps per task). Changing the ortho weight
   does not change it (drift1, ortho 1 = drift, ortho 100). So "noret" measures "B stage without its FB objective" more than interference of the
   new task. Proposal: an option to keep L_FB on in the B stage, and an arm "L_FB on, no retention" (and maybe "L_FB on + retention").
   It changes the loss of the stage: needs your OK.

2. **Cheetah big arch was not run.** You asked for it; the reviewing subagent said NO-GO: B's network does not change with the big arch
   (only F and the actor), and nothing in LLM-FB shows it improves B. What runs instead: FB pretraining at ortho_coef 100 for walker, cheetah,
   quadruped (pre_o100_*), on the hypothesis that the ortho 1 (pretraining) / 100 (stage) mismatch caused the drift. Question 1's result
   refutes that hypothesis for walker, so these pretrainings are less useful than planned. Do you still want the big arch for cheetah?

3. **Cheetah study list.** With the current pretrained model (pre2) the study tasks jump, kick_b, spread are barely encoded (eps 0.90-0.93,
   corr 0.05-0.32) and every task improves after any B stage: no forgetting test possible. Options: (a) check whether the o100 cheetah model
   encodes them better (pre_o100_cheetah, its eval_log.csv); (b) choose cheetah old tasks the pretrained B encodes (corr >= 0.5);
   (c) a two-step protocol: fit B to old task X first, then to new task Y, measure X; (d) drop cheetah, keep walker + quadruped.

4. **Quadruped study list** (fb_onetask.py, provisional): stand, walk, side_l, on_side, high, up_vel, chosen from tools/quadruped_design.py
   (|corr| <= 0.43 on the dataset). Rewards and thresholds are mine; please confirm or change. Note: stand has mean reward 0.68, so its eps is
   dominated by the constant part (read corr too).

5. **Policy experiments.** Paused at your request. The 4-arm policy matrix (naive / frand / bnoret / ours, tools/queue_onetask.py) is ready
   but was designed before the data fixes and before point 1. When do you want policy training back, and with which arms?

6. **The November results used misaligned labels** for the walker / cheetah built-in rewards (one step late) and misaligned quadruped
   actions (only the cancelled quadruped runs). New numbers are not directly comparable with the tracker and the old tables. Rerun what
   goes in the paper, or keep the old tables with a note?

7. **Pretraining from LLM-FB (your decision, recorded in docs/decisions.md).** Which script: `fb_tdj.py` (the paper's FB, TD-JEPA config,
   the stable one: walker 654 +- 10) or `fb_jax.py` big arch (same networks as CLFB, walker 601 +- 41)? With fb_tdj.py, fb_onetask.py has to be
   ported to its networks (encoder L, B and F shapes, F members averaged, no Q loss): a sizeable change, to plan with you. The reconstruction
   results so far are on fb_pretrain.py models and would have to be redone on the new ones.

Also for your attention (no decision needed):
- LLM-FB's fb_jax.py and fb_llm.py use the misaligned quadruped actions (`action[i]`), so their quadruped runs are affected (FB 284);
  fb_tdj.py (the paper's FB, 536) already uses the aligned ones.
  The fix and the checks are in CLFB (tools/check_alignment.py, check_replay.py, check_loader.py; fb_onetask.py / fb_pretrain.py loaders).
- Still running when I stopped (finish by themselves, nothing to do): the end of the quadruped reconstruction (rp_quadruped_*) and
  pre_o100_{walker,cheetah,quadruped}. Nothing is queued locally; no submission loop is running. Pull the results with
  `python tools/recon_report.py`.
- The tracker page was not updated this session.

8. **ortho_coef in fb_onetask_tdj.py stage 1.** fb_tdj's orthonormality loss is half of fb_onetask's, and pretraining used 1. With lam 100 and
   mu_b 300 unchanged, ortho_coef=1 (pretraining value) weights orthonormality 200x less than in the walker results so far; ortho_coef=200
   keeps fb_onetask's balance. The script now refuses to run stage 1 without an explicit value. Which one (or both as an arm)?

9. **What makes a good "new task" for the paper.** Stage 1 changes B, so it can only help a task the pretrained B encodes badly (low corr).
   A task B encodes but where the zero-shot policy fails needs only stage 2 (F + actor). I am picking new tasks with low zero-shot return AND
   low corr, achievable per LLM-FB's runs (LLM-FB r1 reaches higher returns on them), and with low reward correlation to the protected tasks.
