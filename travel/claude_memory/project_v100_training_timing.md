---
name: v100-training-timing
description: V100 vs A100 training time is being measured with the cheetah B-stage sweep (c4_* on A100, c4v_* on V100); for training keep only one V100 job at a time
metadata:
  type: project
---

On 2026-11-03 the cheetah B-stage sweep (27 configs, tools/queue_cheetah_hp.py) ended up running on both partitions: c4_* (A100, 9 jobs) and c4v_* (V100, 7 jobs, same configs, model dirs c4_v_*). The user said not to cancel anything, to use this to measure V100 training time, and to keep that in mind for later; for now leave only ONE V100 training job at a time (eval-only jobs always go to V100, see [[eval-jobs-on-v100]]).

**Why:** V100 dev is easy to get but about 1.7x slower per run (measured 2026-11-03: 24:38 on V100 against 14:32 on A100 for the same 3-run B-stage job; earlier walker note 460 s vs 238 s).
**How to apply:** compare the elapsed times of c4_l*_b* (A100) and c4v_l*_b* (V100) with sacct when they finish, record the ratio in docs/journal.md, and do not submit more than one V100 training job until the user decides. Training stays on A100 otherwise.
