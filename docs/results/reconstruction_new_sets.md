# Reward reconstruction on the task sets of 2026-12-30 (written by tools/new_sets_report.py)

Error = share of the reward energy that B does not explain, on held-out data (0 = perfect). **One seed (seed 1).** B only: 30k updates per task, lam 100; ours = mu_b 1000 with the energy-weighted z; no retention = mu_b 0.

Task names: walker / cheetah `lf_jump` = the jump of LLM-FB.

## Table A: ONE new task (result 1)

A separate B for each task, trained from the pretrained B on that task only and measured right after. "Other tasks" = every other evaluated task.

| Env | New task | New task: old B | no retention | ours | Other tasks: old B | no retention | ours |
|---|---|---|---|---|---|---|---|
| walker | crawl | 0.753 | 0.174 | 0.132 | 0.557 | 0.639 | 0.586 |
| walker | walk_backward | 0.332 | 0.021 | 0.077 | 0.579 | 0.572 | 0.575 |
| walker | splits | 0.626 | 0.009 | 0.053 | 0.563 | 0.733 | 0.584 |
| walker | lf_jump | 0.696 | 0.029 | 0.086 | 0.560 | 0.588 | 0.585 |
| walker | lie_down | 0.972 | 0.926 | 0.956 | 0.545 | 0.870 | 0.551 |
| walker | **mean** | 0.676 | 0.232 | 0.261 | 0.561 | 0.680 | 0.576 |
| cheetah | crawl | 0.894 | 0.206 | 0.220 | 0.494 | 0.450 | 0.492 |
| cheetah | lf_jump | 0.551 | 0.021 | 0.104 | 0.523 | 0.534 | 0.521 |
| cheetah | stand_back | 0.709 | 0.024 | 0.138 | 0.510 | 0.504 | 0.507 |
| cheetah | lie_on_back | 0.350 | 0.014 | 0.030 | 0.540 | 0.514 | 0.538 |
| cheetah | **mean** | 0.626 | 0.066 | 0.123 | 0.517 | 0.500 | 0.515 |
| quadruped | spin | 0.757 | 0.195 | 0.156 | 0.336 | 0.403 | 0.338 |
| quadruped | sidestep | 0.368 | 0.090 | 0.098 | 0.368 | 0.398 | 0.400 |
| quadruped | walk_backward | 0.491 | 0.090 | 0.100 | 0.358 | 0.384 | 0.368 |
| quadruped | high | 0.580 | 0.369 | 0.372 | 0.209 | 0.368 | 0.286 |
| quadruped | **mean** | 0.549 | 0.186 | 0.182 | 0.317 | 0.388 | 0.348 |

## Table B: SEQUENCE of new tasks (result 3, B part)

One B learns the tasks one after the other, in the order of the rows, and is measured once at the end. "Just after learning" = the error on the task right after its own stage.

| Env | Task | Old B | No retention, end | Ours, end | No retention, just after learning | Ours, just after learning |
|---|---|---|---|---|---|---|
| walker | crawl | 0.753 | 0.911 | 0.125 | 0.174 | 0.132 |
| walker | walk_backward | 0.332 | 0.883 | 0.120 | 0.018 | 0.078 |
| walker | splits | 0.626 | 0.821 | 0.076 | 0.032 | 0.058 |
| walker | lf_jump | 0.696 | 0.881 | 0.127 | 0.183 | 0.135 |
| walker | lie_down | 0.972 | 0.913 | 0.727 | 0.913 | 0.727 |
| walker | **all new tasks** | 0.676 | 0.882 | 0.235 | | |
| walker | **tasks before the last one** | 0.602 | 0.874 | 0.112 | | |
| walker | **tasks never added** | 0.530 | 0.877 | 0.523 | | |
| cheetah | crawl | 0.894 | 0.845 | 0.228 | 0.206 | 0.220 |
| cheetah | lf_jump | 0.551 | 0.600 | 0.375 | 0.020 | 0.109 |
| cheetah | stand_back | 0.709 | 0.727 | 0.114 | 0.026 | 0.115 |
| cheetah | lie_on_back | 0.350 | 0.014 | 0.033 | 0.014 | 0.033 |
| cheetah | **all new tasks** | 0.626 | 0.546 | 0.188 | | |
| cheetah | **tasks before the last one** | 0.718 | 0.724 | 0.239 | | |
| cheetah | **tasks never added** | 0.480 | 0.521 | 0.486 | | |
| quadruped | spin | 0.757 | 0.839 | 0.159 | 0.195 | 0.156 |
| quadruped | sidestep | 0.368 | 0.539 | 0.192 | 0.094 | 0.114 |
| quadruped | walk_backward | 0.491 | 0.689 | 0.127 | 0.122 | 0.115 |
| quadruped | high | 0.580 | 0.403 | 0.363 | 0.403 | 0.363 |
| quadruped | **all new tasks** | 0.549 | 0.618 | 0.210 | | |
| quadruped | **tasks before the last one** | 0.539 | 0.689 | 0.159 | | |
| quadruped | **tasks never added** | 0.287 | 0.428 | 0.386 | | |

## Runs

| Run | Slurm job | Folder in logs/ |
|---|---|---|
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-07-39_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-08-55_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-09-57_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_noret_fwd_s1 | 682782 | 2026-12-30_16-11-00_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-07-46_TDJonetask-cheetah-crawl-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-09-17_TDJonetask-cheetah-lf_jump-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-10-40_TDJonetask-cheetah-stand_back-s1 |
| ch2_cheetah_ours1ken_fwd_s1 | 682783 | 2026-12-30_16-12-03_TDJonetask-cheetah-lie_on_back-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-07-44_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-08-55_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-09-56_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_noret_fwd_s1 | 682784 | 2026-12-30_16-10-58_TDJonetask-quadruped-high-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-11-51_TDJonetask-quadruped-spin-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-13-38_TDJonetask-quadruped-sidestep-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-15-14_TDJonetask-quadruped-walk_backward-s1 |
| ch2_quadruped_ours1ken_fwd_s1 | 682785 | 2026-12-30_16-16-48_TDJonetask-quadruped-high-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-07-38_TDJonetask-walker-crawl-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-08-57_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-10-01_TDJonetask-walker-splits-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-11-03_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_noret_fwd_s1 | 682780 | 2026-12-30_16-12-09_TDJonetask-walker-lie_down-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-07-37_TDJonetask-walker-crawl-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-09-17_TDJonetask-walker-walk_backward-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-10-42_TDJonetask-walker-splits-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-12-06_TDJonetask-walker-lf_jump-s1 |
| ch2_walker_ours1ken_fwd_s1 | 682781 | 2026-12-30_16-13-32_TDJonetask-walker-lie_down-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-20-24_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-21-35_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_noret_s1 | 683470 | 2026-12-30_16-22-35_TDJonetask-cheetah-lie_on_back-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-20-21_TDJonetask-cheetah-lf_jump-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-21-58_TDJonetask-cheetah-stand_back-s1 |
| one2_cheetah_ours1ken_s1 | 683471 | 2026-12-30_16-23-22_TDJonetask-cheetah-lie_on_back-s1 |
| one2_quadruped_noret_s1 | 683472 | 2026-12-30_16-22-53_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_noret_s1 | 683472 | 2026-12-30_16-23-59_TDJonetask-quadruped-walk_backward-s1 |
| one2_quadruped_ours1ken_s1 | 683473 | 2026-12-30_16-23-11_TDJonetask-quadruped-sidestep-s1 |
| one2_quadruped_ours1ken_s1 | 683473 | 2026-12-30_16-24-53_TDJonetask-quadruped-walk_backward-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-20-20_TDJonetask-walker-walk_backward-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-21-33_TDJonetask-walker-splits-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-22-34_TDJonetask-walker-lf_jump-s1 |
| one2_walker_noret_s1 | 683468 | 2026-12-30_16-23-39_TDJonetask-walker-lie_down-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-20-21_TDJonetask-walker-walk_backward-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-21-59_TDJonetask-walker-splits-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-23-25_TDJonetask-walker-lf_jump-s1 |
| one2_walker_ours1ken_s1 | 683469 | 2026-12-30_16-24-51_TDJonetask-walker-lie_down-s1 |
| rt_quadruped_o1_ours1ken_high_s1 | 2027233 | 2026-12-16_14-27-41_TDJonetask-quadruped-high-s1_2 |
| rt_quadruped_o1_noret_high_s1 | 2027229 | 2026-12-16_14-27-41_TDJonetask-quadruped-high-s1 |
