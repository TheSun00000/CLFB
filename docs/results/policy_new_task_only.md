# Motivation: fine-tuning the policy on the new task only (500k updates, pretrained B)

Same runs as the "old B" arm of Result 2 (policy_one_task.md) except that every z of the training is the latent of the new task (`multi_task_frac=1`). Mean ± std over 3 seeds, mean of the last 5 evaluations; pretrained = one evaluation of 5 episodes per seed. A100 dev; written by tools/new_task_only_report.py.

| env | new task | new: pretrained | new: old B, all tasks | new: new task only | others: pretrained | others: old B, all tasks | others: new task only |
|---|---|---|---|---|---|---|---|
| walker | crawl | 319 ± 94 | 319 ± 61 | 569 ± 61 | 592 ± 33 | 559 ± 22 | 125 ± 4 |
| walker | walk_backward | 615 ± 39 | 575 ± 43 | 818 ± 60 | 576 ± 36 | 545 ± 22 | 192 ± 15 |
| walker | splits | 803 ± 21 | 742 ± 110 | 845 ± 218 | 566 ± 38 | 536 ± 22 | 183 ± 10 |
| walker | lf_jump | 365 ± 19 | 232 ± 91 | 428 ± 44 | 589 ± 37 | 563 ± 21 | 216 ± 6 |
| **walker** | **mean of the 4** | 526 ± 37 | 467 ± 75 | 665 ± 60 | 581 ± 36 | 551 ± 22 | 179 ± 5 |
| cheetah | crawl | 154 ± 61 | 149 ± 43 | 293 ± 71 | 516 ± 18 | 542 ± 35 | 189 ± 20 |
| cheetah | lf_jump | 459 ± 154 | 517 ± 105 | 560 ± 113 | 490 ± 27 | 512 ± 42 | 215 ± 8 |
| cheetah | stand_back | 609 ± 289 | 744 ± 185 | 853 ± 44 | 478 ± 5 | 493 ± 22 | 97 ± 16 |
| cheetah | lie_on_back | 690 ± 115 | 721 ± 69 | 820 ± 44 | 471 ± 13 | 495 ± 32 | 89 ± 7 |
| **cheetah** | **mean of the 4** | 478 ± 115 | 533 ± 63 | 632 ± 11 | 489 ± 14 | 510 ± 33 | 147 ± 3 |
| quadruped | spin | 182 ± 18 | 188 ± 68 | 314 ± 24 | 474 ± 18 | 478 ± 5 | 405 ± 10 |
| quadruped | sidestep | 150 ± 95 | 248 ± 51 | 336 ± 127 | 477 ± 11 | 473 ± 6 | 383 ± 11 |
| quadruped | walk_backward | 181 ± 77 | 197 ± 30 | 281 ± 16 | 474 ± 19 | 477 ± 6 | 303 ± 9 |
| quadruped | high | 115 ± 31 | 157 ± 39 | 130 ± 31 | 480 ± 16 | 480 ± 6 | 307 ± 7 |
| **quadruped** | **mean of the 4** | 157 ± 39 | 198 ± 11 | 265 ± 36 | 476 ± 16 | 477 ± 4 | 350 ± 8 |
| **3 envs** | **mean** | 387 ± 34 | 399 ± 16 | 521 ± 7 | 515 ± 7 | 513 ± 18 | 225 ± 2 |

Ours after one new task (policy_one_task.md): new task 587 / 616 / 289 (mean 497), others 562 / 508 / 485 (mean 518).

## Run folders

| run | folder |
|---|---|
| cheetah old B s1 | 2026-12-30_22-46-59_TDJonetask-cheetah-crawl-s2_1 |
| quadruped old B s1 | 2026-12-30_22-46-59_TDJonetask-quadruped-spin-s2_1 |
| walker old B s1 | 2026-12-30_22-47-03_TDJonetask-walker-crawl-s2 |
| cheetah old B s2 | 2026-12-30_23-39-49_TDJonetask-cheetah-crawl-s2 |
| walker old B s2 | 2026-12-30_23-39-49_TDJonetask-walker-crawl-s2 |
| quadruped old B s2 | 2026-12-30_23-40-58_TDJonetask-quadruped-spin-s2 |
| walker old B s3 | 2026-12-31_00-50-14_TDJonetask-walker-crawl-s2 |
| cheetah old B s3 | 2026-12-31_00-50-50_TDJonetask-cheetah-crawl-s2 |
| quadruped old B s3 | 2026-12-31_00-51-20_TDJonetask-quadruped-spin-s2 |
| cheetah crawl s1 | 2026-12-31_18-36-12_TDJonetask-cheetah-crawl-s2 |
| cheetah stand_back s1 | 2026-12-31_18-36-12_TDJonetask-cheetah-stand_back-s2 |
| quadruped spin s1 | 2026-12-31_18-36-12_TDJonetask-quadruped-spin-s2 |
| quadruped walk_backward s1 | 2026-12-31_18-36-12_TDJonetask-quadruped-walk_backward-s2 |
| walker crawl s1 | 2026-12-31_18-36-12_TDJonetask-walker-crawl-s2 |
| walker splits s1 | 2026-12-31_18-36-12_TDJonetask-walker-splits-s2 |
| cheetah lf_jump s1 | 2026-12-31_19-07-54_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lie_on_back s1 | 2026-12-31_19-07-54_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped sidestep s1 | 2026-12-31_19-10-33_TDJonetask-quadruped-sidestep-s2 |
| quadruped high s1 | 2026-12-31_19-10-49_TDJonetask-quadruped-high-s2 |
| walker lf_jump s1 | 2026-12-31_19-13-17_TDJonetask-walker-lf_jump-s2 |
| walker walk_backward s1 | 2026-12-31_19-13-40_TDJonetask-walker-walk_backward-s2 |
| cheetah crawl s2 | 2027-01-01_00-09-52_TDJonetask-cheetah-crawl-s2 |
| cheetah crawl s3 | 2027-01-01_00-09-52_TDJonetask-cheetah-crawl-s2_1 |
| cheetah stand_back s2 | 2027-01-01_00-09-52_TDJonetask-cheetah-stand_back-s2 |
| cheetah stand_back s3 | 2027-01-01_00-09-52_TDJonetask-cheetah-stand_back-s2_1 |
| quadruped spin s2 | 2027-01-01_00-09-52_TDJonetask-quadruped-spin-s2 |
| quadruped walk_backward s2 | 2027-01-01_00-09-52_TDJonetask-quadruped-walk_backward-s2 |
| walker crawl s2 | 2027-01-01_00-09-52_TDJonetask-walker-crawl-s2 |
| walker crawl s3 | 2027-01-01_00-09-52_TDJonetask-walker-crawl-s2_1 |
| walker splits s3 | 2027-01-01_00-09-52_TDJonetask-walker-splits-s2 |
| walker splits s2 | 2027-01-01_00-09-52_TDJonetask-walker-splits-s2_1 |
| cheetah lf_jump s3 | 2027-01-01_00-41-21_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lf_jump s2 | 2027-01-01_00-41-21_TDJonetask-cheetah-lf_jump-s2_1 |
| cheetah lie_on_back s3 | 2027-01-01_00-41-21_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah lie_on_back s2 | 2027-01-01_00-41-21_TDJonetask-cheetah-lie_on_back-s2_1 |
| quadruped sidestep s2 | 2027-01-01_00-44-06_TDJonetask-quadruped-sidestep-s2 |
| quadruped high s2 | 2027-01-01_00-44-41_TDJonetask-quadruped-high-s2 |
| walker walk_backward s3 | 2027-01-01_00-46-58_TDJonetask-walker-walk_backward-s2 |
| walker lf_jump s2 | 2027-01-01_00-47-06_TDJonetask-walker-lf_jump-s2 |
| walker lf_jump s3 | 2027-01-01_00-47-11_TDJonetask-walker-lf_jump-s2 |
| walker walk_backward s2 | 2027-01-01_00-47-12_TDJonetask-walker-walk_backward-s2 |
| quadruped spin s3 | 2027-01-01_08-00-37_TDJonetask-quadruped-spin-s2 |
| quadruped walk_backward s3 | 2027-01-01_08-00-37_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high s3 | 2027-01-01_08-37-17_TDJonetask-quadruped-high-s2 |
| quadruped sidestep s3 | 2027-01-01_08-37-17_TDJonetask-quadruped-sidestep-s2 |
