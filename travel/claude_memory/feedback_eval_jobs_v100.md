---
name: eval-jobs-on-v100
description: Eval-only (no training) jobs must be submitted to the V100 dev partition, not A100
metadata:
  type: feedback
---

Eval-only jobs (no training, e.g. fb_continual_temp.py eval_ckpt=...) go to V100 dev (account vcj@v100, qos_gpu-dev), because jobs start easily there. Move any queued eval job from A100 to V100.

**Why:** the A100 dev queue is congested (QOSGrpCpuLimit); V100 has a separate limit and is easy to get (user, 2026-11-03).
**How to apply:** `tools/queue.py add ... --gpu v100` (automatic when every command has `eval_ckpt=`). Training jobs go to H100 dev first (user, 2026-12-29). See [[queue-experiments-authorized]] for the submission rules.
