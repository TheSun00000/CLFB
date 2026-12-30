# Reward reconstruction on the task sets of 2026-12-30 (written by tools/new_sets_report.py)

Error = share of the reward energy that B does not explain, on held-out data (0 = perfect). **Mean ± std over seeds 1-3** (each seed starts from its own pretrained model). B only: 30k updates per task, lam 100; ours = mu_b 1000 with the energy-weighted z; no retention = mu_b 0.

Task names: walker / cheetah `lf_jump` = the jump of LLM-FB.

## Table A: ONE new task (result 1)

A separate B for each task, trained from the pretrained B on that task only and measured right after. "Other tasks" = every other evaluated task.

| Env | New task | New task: old B | no retention | ours | Other tasks: old B | no retention | ours |
|---|---|---|---|---|---|---|---|
| walker | crawl | 0.759 ± 0.005 | 0.179 ± 0.014 | 0.132 ± 0.005 | 0.551 ± 0.005 | 0.605 ± 0.034 | 0.583 ± 0.004 |
| walker | walk_backward | 0.321 ± 0.013 | 0.023 ± 0.002 | 0.074 ± 0.003 | 0.574 ± 0.004 | 0.553 ± 0.017 | 0.574 ± 0.001 |
| walker | splits | 0.635 ± 0.007 | 0.013 ± 0.003 | 0.056 ± 0.003 | 0.558 ± 0.005 | 0.721 ± 0.014 | 0.581 ± 0.006 |
| walker | lf_jump | 0.664 ± 0.028 | 0.033 ± 0.004 | 0.100 ± 0.012 | 0.556 ± 0.003 | 0.578 ± 0.029 | 0.583 ± 0.004 |
| walker | lie_down | 0.983 ± 0.011 | 0.933 ± 0.016 | 0.972 ± 0.016 | 0.540 ± 0.005 | 0.879 ± 0.008 | 0.543 ± 0.007 |
| walker | **mean** | 0.672 ± 0.003 | 0.236 ± 0.004 | 0.267 ± 0.005 | 0.556 ± 0.004 | 0.667 ± 0.014 | 0.573 ± 0.004 |
| cheetah | crawl | 0.893 ± 0.012 | 0.215 ± 0.010 | 0.229 ± 0.012 | 0.494 ± 0.003 | 0.502 ± 0.062 | 0.493 ± 0.006 |
| cheetah | lf_jump | 0.542 ± 0.008 | 0.017 ± 0.004 | 0.092 ± 0.011 | 0.523 ± 0.004 | 0.548 ± 0.024 | 0.521 ± 0.005 |
| cheetah | stand_back | 0.688 ± 0.019 | 0.022 ± 0.003 | 0.132 ± 0.007 | 0.511 ± 0.004 | 0.517 ± 0.022 | 0.509 ± 0.005 |
| cheetah | lie_on_back | 0.344 ± 0.011 | 0.012 ± 0.004 | 0.029 ± 0.001 | 0.539 ± 0.005 | 0.527 ± 0.017 | 0.538 ± 0.007 |
| cheetah | **mean** | 0.617 ± 0.008 | 0.066 ± 0.002 | 0.120 ± 0.004 | 0.517 ± 0.004 | 0.523 ± 0.021 | 0.515 ± 0.006 |
| quadruped | spin | 0.742 ± 0.013 | 0.198 ± 0.012 | 0.177 ± 0.028 | 0.332 ± 0.004 | 0.404 ± 0.001 | 0.334 ± 0.005 |
| quadruped | sidestep | 0.357 ± 0.011 | 0.089 ± 0.002 | 0.112 ± 0.012 | 0.364 ± 0.005 | 0.396 ± 0.002 | 0.396 ± 0.006 |
| quadruped | walk_backward | 0.476 ± 0.016 | 0.090 ± 0.002 | 0.103 ± 0.002 | 0.354 ± 0.004 | 0.375 ± 0.016 | 0.371 ± 0.002 |
| quadruped | high | 0.574 ± 0.011 | 0.370 ± 0.008 | 0.368 ± 0.007 | 0.209 ± 0.004 | 0.363 ± 0.008 | 0.290 ± 0.005 |
| quadruped | **mean** | 0.537 ± 0.010 | 0.187 ± 0.004 | 0.190 ± 0.009 | 0.315 ± 0.004 | 0.384 ± 0.004 | 0.348 ± 0.003 |

## Table B: SEQUENCE of new tasks (result 3, B part)

One B learns the tasks one after the other, in the order of the rows, and is measured once at the end. "Just after learning" = the error on the task right after its own stage.

| Env | Task | Old B | No retention, end | Ours, end | No retention, just after learning | Ours, just after learning |
|---|---|---|---|---|---|---|
| walker | crawl | 0.759 ± 0.005 | 0.901 ± 0.021 | 0.122 ± 0.006 | 0.179 ± 0.014 | 0.132 ± 0.005 |
| walker | walk_backward | 0.321 ± 0.013 | 0.853 ± 0.026 | 0.099 ± 0.018 | 0.021 ± 0.002 | 0.074 ± 0.004 |
| walker | splits | 0.635 ± 0.007 | 0.789 ± 0.077 | 0.070 ± 0.005 | 0.033 ± 0.005 | 0.055 ± 0.003 |
| walker | lf_jump | 0.664 ± 0.028 | 0.826 ± 0.048 | 0.127 ± 0.004 | 0.176 ± 0.007 | 0.131 ± 0.005 |
| walker | lie_down | 0.983 ± 0.011 | 0.924 ± 0.021 | 0.771 ± 0.121 | 0.924 ± 0.021 | 0.771 ± 0.121 |
| walker | **all new tasks** | 0.672 ± 0.003 | 0.858 ± 0.025 | 0.238 ± 0.025 | | |
| walker | **tasks before the last one** | 0.595 ± 0.006 | 0.842 ± 0.031 | 0.105 ± 0.007 | | |
| walker | **tasks never added** | 0.525 ± 0.004 | 0.881 ± 0.005 | 0.515 ± 0.008 | | |
| cheetah | crawl | 0.893 ± 0.012 | 0.827 ± 0.019 | 0.234 ± 0.011 | 0.215 ± 0.010 | 0.229 ± 0.012 |
| cheetah | lf_jump | 0.542 ± 0.008 | 0.584 ± 0.014 | 0.290 ± 0.173 | 0.018 ± 0.002 | 0.099 ± 0.014 |
| cheetah | stand_back | 0.688 ± 0.019 | 0.663 ± 0.070 | 0.123 ± 0.015 | 0.024 ± 0.003 | 0.124 ± 0.018 |
| cheetah | lie_on_back | 0.344 ± 0.011 | 0.010 ± 0.004 | 0.033 ± 0.001 | 0.010 ± 0.004 | 0.033 ± 0.001 |
| cheetah | **all new tasks** | 0.617 ± 0.008 | 0.521 ± 0.026 | 0.170 ± 0.037 | | |
| cheetah | **tasks before the last one** | 0.708 ± 0.011 | 0.691 ± 0.034 | 0.216 ± 0.049 | | |
| cheetah | **tasks never added** | 0.483 ± 0.005 | 0.531 ± 0.026 | 0.483 ± 0.017 | | |
| quadruped | spin | 0.742 ± 0.013 | 0.834 ± 0.008 | 0.179 ± 0.025 | 0.198 ± 0.012 | 0.177 ± 0.028 |
| quadruped | sidestep | 0.357 ± 0.011 | 0.557 ± 0.023 | 0.196 ± 0.011 | 0.100 ± 0.005 | 0.118 ± 0.004 |
| quadruped | walk_backward | 0.476 ± 0.016 | 0.678 ± 0.012 | 0.126 ± 0.003 | 0.115 ± 0.009 | 0.112 ± 0.003 |
| quadruped | high | 0.574 ± 0.011 | 0.402 ± 0.006 | 0.357 ± 0.005 | 0.402 ± 0.006 | 0.357 ± 0.005 |
| quadruped | **all new tasks** | 0.537 ± 0.010 | 0.618 ± 0.003 | 0.215 ± 0.004 | | |
| quadruped | **tasks before the last one** | 0.525 ± 0.012 | 0.690 ± 0.006 | 0.167 ± 0.007 | | |
| quadruped | **tasks never added** | 0.287 ± 0.005 | 0.429 ± 0.007 | 0.380 ± 0.005 | | |

## Runs

| Run | Slurm job | Folder in logs/ |
|---|---|---|
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-07-39_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-08-55_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-09-57_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-11-00_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_noret_fwd_s2 | 688795 | 2026-12-30_17-40-16_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_noret_fwd_s2 | 688795 | 2026-12-30_17-41-23_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_noret_fwd_s2 | 688795 | 2026-12-30_17-42-23_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_noret_fwd_s2 | 688795 | 2026-12-30_17-43-25_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_noret_fwd_s3 | 688797 | 2026-12-30_17-40-35_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_noret_fwd_s3 | 688797 | 2026-12-30_17-41-39_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_noret_fwd_s3 | 688797 | 2026-12-30_17-42-39_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_noret_fwd_s3 | 688797 | 2026-12-30_17-43-38_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-07-46_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-09-17_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-10-40_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-12-03_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_ours1ken_fwd_s2 | 688796 | 2026-12-30_17-40-25_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_ours1ken_fwd_s2 | 688796 | 2026-12-30_17-41-53_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_ours1ken_fwd_s2 | 688796 | 2026-12-30_17-43-16_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_ours1ken_fwd_s2 | 688796 | 2026-12-30_17-44-38_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_ours1ken_fwd_s3 | 688798 | 2026-12-30_17-40-44_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_ours1ken_fwd_s3 | 688798 | 2026-12-30_17-42-10_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_ours1ken_fwd_s3 | 688798 | 2026-12-30_17-43-31_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_ours1ken_fwd_s3 | 688798 | 2026-12-30_17-44-54_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-07-44_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-08-55_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-09-56_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-10-58_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_noret_fwd_s2 | 688799 | 2026-12-30_17-40-54_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_noret_fwd_s2 | 688799 | 2026-12-30_17-42-03_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_noret_fwd_s2 | 688799 | 2026-12-30_17-43-07_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_noret_fwd_s2 | 688799 | 2026-12-30_17-44-12_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_noret_fwd_s3 | 688801 | 2026-12-30_17-38-08_TDJonetask-quadruped-spin-s1_1 |
| ch2_quadruped_noret_fwd_s3 | 688801 | 2026-12-30_17-39-50_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_noret_fwd_s3 | 688801 | 2026-12-30_17-40-56_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_noret_fwd_s3 | 688801 | 2026-12-30_17-42-01_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-11-51_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-13-38_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-15-14_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-16-48_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_ours1ken_fwd_s2 | 688800 | 2026-12-30_17-41-26_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_ours1ken_fwd_s2 | 688800 | 2026-12-30_17-42-59_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_ours1ken_fwd_s2 | 688800 | 2026-12-30_17-44-28_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_ours1ken_fwd_s2 | 688800 | 2026-12-30_17-45-56_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_ours1ken_fwd_s3 | 688802 | 2026-12-30_17-38-08_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_ours1ken_fwd_s3 | 688802 | 2026-12-30_17-40-10_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_ours1ken_fwd_s3 | 688802 | 2026-12-30_17-41-38_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_ours1ken_fwd_s3 | 688802 | 2026-12-30_17-43-04_TDJonetask-quadruped-high-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-07-38_TDJonetask-walker-crawl-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-08-57_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-10-01_TDJonetask-walker-splits-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-11-03_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-12-09_TDJonetask-walker-lie_down-s1 |
| ch2_walker_noret_fwd_s2 | 688791 | 2026-12-30_17-38-08_TDJonetask-walker-crawl-s1 |
| ch2_walker_noret_fwd_s2 | 688791 | 2026-12-30_17-39-50_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_noret_fwd_s2 | 688791 | 2026-12-30_17-40-53_TDJonetask-walker-splits-s1 |
| ch2_walker_noret_fwd_s2 | 688791 | 2026-12-30_17-41-56_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_noret_fwd_s2 | 688791 | 2026-12-30_17-43-00_TDJonetask-walker-lie_down-s1 |
| ch2_walker_noret_fwd_s3 | 688793 | 2026-12-30_17-39-38_TDJonetask-walker-crawl-s1 |
| ch2_walker_noret_fwd_s3 | 688793 | 2026-12-30_17-40-41_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_noret_fwd_s3 | 688793 | 2026-12-30_17-41-43_TDJonetask-walker-splits-s1 |
| ch2_walker_noret_fwd_s3 | 688793 | 2026-12-30_17-42-46_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_noret_fwd_s3 | 688793 | 2026-12-30_17-43-49_TDJonetask-walker-lie_down-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-07-37_TDJonetask-walker-crawl-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-09-17_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-10-42_TDJonetask-walker-splits-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-12-06_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-13-32_TDJonetask-walker-lie_down-s1 |
| ch2_walker_ours1ken_fwd_s2 | 688792 | 2026-12-30_17-38-57_TDJonetask-walker-crawl-s1 |
| ch2_walker_ours1ken_fwd_s2 | 688792 | 2026-12-30_17-40-24_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_ours1ken_fwd_s2 | 688792 | 2026-12-30_17-41-50_TDJonetask-walker-splits-s1 |
| ch2_walker_ours1ken_fwd_s2 | 688792 | 2026-12-30_17-43-16_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_ours1ken_fwd_s2 | 688792 | 2026-12-30_17-44-42_TDJonetask-walker-lie_down-s1 |
| ch2_walker_ours1ken_fwd_s3 | 688794 | 2026-12-30_17-40-03_TDJonetask-walker-crawl-s1 |
| ch2_walker_ours1ken_fwd_s3 | 688794 | 2026-12-30_17-41-37_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_ours1ken_fwd_s3 | 688794 | 2026-12-30_17-43-03_TDJonetask-walker-splits-s1 |
| ch2_walker_ours1ken_fwd_s3 | 688794 | 2026-12-30_17-44-29_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_ours1ken_fwd_s3 | 688794 | 2026-12-30_17-45-54_TDJonetask-walker-lie_down-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-20-24_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-21-35_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-22-35_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_noret_s2 | 688805 | 2026-12-30_17-38-08_TDJonetask-cheetah-lf_jump-s1_1 |
| one2_cheetah_noret_s2 | 688805 | 2026-12-30_17-39-50_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_noret_s2 | 688805 | 2026-12-30_17-40-51_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_noret_s3 | 688811 | 2026-12-30_17-40-10_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_noret_s3 | 688811 | 2026-12-30_17-41-15_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_noret_s3 | 688811 | 2026-12-30_17-42-14_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-20-21_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-21-58_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-23-22_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_ours1ken_s2 | 688806 | 2026-12-30_17-38-08_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_ours1ken_s2 | 688806 | 2026-12-30_17-40-13_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_ours1ken_s2 | 688806 | 2026-12-30_17-41-40_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_ours1ken_s3 | 688812 | 2026-12-30_17-41-14_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_ours1ken_s3 | 688812 | 2026-12-30_17-42-43_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_ours1ken_s3 | 688812 | 2026-12-30_17-44-08_TDJonetask-cheetah-lie_on_back-s1 |
| one2_quadruped_noret_s1 | 683472 | 2026-12-30_16-22-53_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_noret_s1 | 683472 | 2026-12-30_16-23-59_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_noret_s2 | 688807 | 2026-12-30_17-38-08_TDJonetask-quadruped-sidestep-s1_1 |
| one2_quadruped_noret_s2 | 688807 | 2026-12-30_17-39-50_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_noret_s3 | 688813 | 2026-12-30_17-41-14_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_noret_s3 | 688813 | 2026-12-30_17-42-21_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_ours1ken_s1 | 683473 | 2026-12-30_16-23-11_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_ours1ken_s1 | 683473 | 2026-12-30_16-24-53_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_ours1ken_s2 | 688808 | 2026-12-30_17-38-08_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_ours1ken_s2 | 688808 | 2026-12-30_17-40-11_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_ours1ken_s3 | 688814 | 2026-12-30_17-42-10_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_ours1ken_s3 | 688814 | 2026-12-30_17-43-39_TDJonetask-quadruped-walk_backward-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-20-20_TDJonetask-walker-walk_backward-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-21-33_TDJonetask-walker-splits-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-22-34_TDJonetask-walker-lf_jump-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-23-39_TDJonetask-walker-lie_down-s1 |
| one2_walker_noret_s2 | 688803 | 2026-12-30_17-38-08_TDJonetask-walker-walk_backward-s1 |
| one2_walker_noret_s2 | 688803 | 2026-12-30_17-39-50_TDJonetask-walker-splits-s1 |
| one2_walker_noret_s2 | 688803 | 2026-12-30_17-40-52_TDJonetask-walker-lf_jump-s1 |
| one2_walker_noret_s2 | 688803 | 2026-12-30_17-41-53_TDJonetask-walker-lie_down-s1 |
| one2_walker_noret_s3 | 688809 | 2026-12-30_17-38-08_TDJonetask-walker-walk_backward-s1_3 |
| one2_walker_noret_s3 | 688809 | 2026-12-30_17-39-51_TDJonetask-walker-splits-s1 |
| one2_walker_noret_s3 | 688809 | 2026-12-30_17-40-56_TDJonetask-walker-lf_jump-s1 |
| one2_walker_noret_s3 | 688809 | 2026-12-30_17-42-01_TDJonetask-walker-lie_down-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-20-21_TDJonetask-walker-walk_backward-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-21-59_TDJonetask-walker-splits-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-23-25_TDJonetask-walker-lf_jump-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-24-51_TDJonetask-walker-lie_down-s1 |
| one2_walker_ours1ken_s2 | 688804 | 2026-12-30_17-38-08_TDJonetask-walker-walk_backward-s1_2 |
| one2_walker_ours1ken_s2 | 688804 | 2026-12-30_17-40-11_TDJonetask-walker-splits-s1_1 |
| one2_walker_ours1ken_s2 | 688804 | 2026-12-30_17-41-37_TDJonetask-walker-lf_jump-s1 |
| one2_walker_ours1ken_s2 | 688804 | 2026-12-30_17-43-03_TDJonetask-walker-lie_down-s1_1 |
| one2_walker_ours1ken_s3 | 688810 | 2026-12-30_17-38-08_TDJonetask-walker-walk_backward-s1_1 |
| one2_walker_ours1ken_s3 | 688810 | 2026-12-30_17-40-11_TDJonetask-walker-splits-s1 |
| one2_walker_ours1ken_s3 | 688810 | 2026-12-30_17-41-36_TDJonetask-walker-lf_jump-s1 |
| one2_walker_ours1ken_s3 | 688810 | 2026-12-30_17-43-03_TDJonetask-walker-lie_down-s1 |
| rt_quadruped_o1_ours1ken_high_s1 | 2027233 | 2026-12-16_14-27-41_TDJonetask-quadruped-high-s1_2 |
| rt_quadruped_o1_ours1ken_high_s2 | 2068319 | 2026-12-17_03-43-21_TDJonetask-quadruped-high-s1 |
| rt_quadruped_o1_ours1ken_high_s3 | 2068327 | 2026-12-17_03-43-22_TDJonetask-quadruped-high-s1_1 |
| rt_quadruped_o1_noret_high_s1 | 2027229 | 2026-12-16_14-27-41_TDJonetask-quadruped-high-s1 |
| rt_quadruped_o1_noret_high_s2 | 2068318 | 2026-12-17_03-43-22_TDJonetask-quadruped-high-s1 |
| rt_quadruped_o1_noret_high_s3 | 2068326 | 2026-12-17_03-43-21_TDJonetask-quadruped-high-s1_1 |
