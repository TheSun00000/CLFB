---
name: feedback_no_method_changes
description: "Never change the method (losses, training latent distributions, anchors) without the user's explicit permission; no anchors on pi or Q; adapter always on"
metadata:
  node_type: memory
  type: feedback
  originSessionId: ecc1b5aa-0884-4ed3-854e-f07cc8bdec12
  modified: 2026-11-04T13:46:53.839Z
---

Do not add or change anything that is part of the METHOD (a loss term, a training latent distribution, a regulariser, a retention distribution) on my own initiative, even as a "proposal under test" or behind a default-off flag. Propose it in words and wait for the user's yes. Tuning hyper-parameters of the agreed method (lr, steps, task share, seeds) and tooling is fine.

**Why:** 2026-11-04, the user stopped me twice: (1) "Dont use anchors on pi or q. It's against our idea of the method that the latent space changes" (`kd_actor`, `kd_q`, `kd_const` are banned); (2) after I added `multi_const` (noisy constant-reward latent in the stage-2 training latents) the user said "Dont do changes on the method like this without my permission". `nu_const` (stage-1 retention latent) was also added by me unprompted: the user answered 'drop nu_const' (removed from the code, with nu_spread, kd_const, z_const).

**How to apply:** the adapter (`b_adapter`, W = E[B0 B1^T] Sigma_1^-1) is always on in stage 2. Stage 2: 200k updates, evaluation every 5k to 50k then every 20k, V100 ONLY from 2026-11-04 afternoon (user: 'remove a100 jobs, keep only v100 jobs'; A100 queue is too slow). The launcher tools/overnight.py already defaults to V100. Before touching the loss or the training distribution, describe it in one paragraph and ask. Cancelling jobs needs the user's explicit permission each time (the auto mode classifier also blocks it). See docs/decisions.md.

**Stop rule (2026-11-04 afternoon):** the user said "Dont run newer experiments after the current ones finish". When the jobs queued at that time (round 14, seeds s2 and the s1 reruns of i4 / i3 / i1; leftover 1952285) are done, only analyse and report; submit nothing new until the user asks.
