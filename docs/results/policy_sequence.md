# Result 3: policy at the end of a sequence of 4 new tasks

For each task: B learns it, then L, F, the actor and the adapter are fine-tuned for 500k updates on the frozen B. 3 orders: o1 = A B C D, o2 = D C B A, o3 = C A D B (order of the tasks in the per-task table).
Return = mean of the last 5 evaluations of the 4th stage. Each value: mean over the 3 orders, then mean ± std over seeds 1-3; **no retention has seed 1 only** (ours on seed 1 is given next to it).
Pretrained = one evaluation of 5 episodes per seed. Old B = pretrained B, fine-tuned 500k updates in all (the sequences: 2M). Walker lie_down is not in the sequences (B hardly learns it).

| env | tasks | pretrained | old B | ours, 3 seeds | no retention, seed 1 | ours, seed 1 |
|---|---|---|---|---|---|---|
| walker | 4 new | 526 ± 37 | 467 ± 75 | 612 ± 14 | 474 | 615 |
| walker | 3 earlier | 556 ± 33 | 498 ± 78 | 649 ± 16 | 449 | 653 |
| walker | last | 433 ± 50 | 376 ± 64 | 501 ± 9 | 548 | 501 |
| walker | never added | 591 ± 37 | 567 ± 22 | 593 ± 45 | 543 | 544 |
| cheetah | 4 new | 478 ± 115 | 533 ± 63 | 606 ± 30 | 496 | 579 |
| cheetah | 3 earlier | 493 ± 132 | 556 ± 74 | 619 ± 34 | 486 | 594 |
| cheetah | last | 435 ± 81 | 462 ± 42 | 565 ± 27 | 523 | 535 |
| cheetah | never added | 492 ± 23 | 503 ± 26 | 510 ± 24 | 472 | 486 |
| quadruped | 4 new | 157 ± 39 | 198 ± 11 | 286 ± 34 | 240 | 289 |
| quadruped | 3 earlier | 160 ± 39 | 197 ± 12 | 294 ± 35 | 224 | 297 |
| quadruped | last | 149 ± 44 | 198 ± 8 | 261 ± 32 | 287 | 262 |
| quadruped | never added | 582 ± 11 | 570 ± 9 | 592 ± 4 | 548 | 588 |

## Per task, at the end of the sequence

| env | task | pretrained | old B | ours, 3 seeds | no retention, seed 1 | ours, seed 1 |
|---|---|---|---|---|---|---|
| walker | crawl | 319 ± 94 | 319 ± 61 | 417 ± 21 | 382 | 441 |
| walker | walk_backward | 615 ± 39 | 575 ± 43 | 681 ± 27 | 445 | 682 |
| walker | splits | 803 ± 21 | 742 ± 110 | 979 ± 4 | 836 | 984 |
| walker | lf_jump | 365 ± 19 | 232 ± 91 | 372 ± 31 | 231 | 354 |
| cheetah | crawl | 154 ± 61 | 149 ± 43 | 142 ± 90 | 36 | 49 |
| cheetah | lf_jump | 459 ± 154 | 517 ± 105 | 677 ± 27 | 590 | 684 |
| cheetah | stand_back | 609 ± 289 | 744 ± 185 | 719 ± 116 | 628 | 689 |
| cheetah | lie_on_back | 690 ± 115 | 721 ± 69 | 884 ± 23 | 729 | 894 |
| quadruped | spin | 182 ± 18 | 188 ± 68 | 310 ± 74 | 272 | 298 |
| quadruped | sidestep | 150 ± 95 | 248 ± 51 | 353 ± 19 | 380 | 367 |
| quadruped | walk_backward | 181 ± 77 | 197 ± 30 | 317 ± 47 | 212 | 315 |
| quadruped | high | 115 ± 31 | 157 ± 39 | 163 ± 10 | 96 | 174 |

## Run folders (every fine-tuning stage; the first stage of ours is the one-task run, docs/results/policy_one_task.md)

| run | job | folder |
|---|---|---|
| cheetah noret o1 s1 stage 1 | 708845 | 2026-12-31_01-09-52_TDJonetask-cheetah-crawl-s2 |
| cheetah noret o1 s1 stage 2 | 708845 | 2026-12-31_01-26-11_TDJonetask-cheetah-lf_jump-s2 |
| cheetah noret o1 s1 stage 3 | 708845 | 2026-12-31_01-42-48_TDJonetask-cheetah-stand_back-s2 |
| cheetah noret o1 s1 stage 4 | 708845 | 2026-12-31_01-59-06_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah noret o2 s1 stage 1 | 708851 | 2026-12-31_01-06-49_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah noret o2 s1 stage 2 | 708851 | 2026-12-31_01-24-57_TDJonetask-cheetah-stand_back-s2 |
| cheetah noret o2 s1 stage 3 | 708851 | 2026-12-31_01-43-05_TDJonetask-cheetah-lf_jump-s2 |
| cheetah noret o2 s1 stage 4 | 708851 | 2026-12-31_02-01-12_TDJonetask-cheetah-crawl-s2 |
| cheetah noret o3 s1 stage 1 | 708857 | 2026-12-31_01-07-38_TDJonetask-cheetah-stand_back-s2 |
| cheetah noret o3 s1 stage 2 | 708857 | 2026-12-31_01-25-15_TDJonetask-cheetah-crawl-s2 |
| cheetah noret o3 s1 stage 3 | 708857 | 2026-12-31_01-42-58_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah noret o3 s1 stage 4 | 708857 | 2026-12-31_02-00-52_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o1 s1 stage 2 | 708846 | 2026-12-31_01-04-45_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o1 s1 stage 3 | 708846 | 2026-12-31_01-21-38_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o1 s1 stage 4 | 708846 | 2026-12-31_01-38-41_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o1 s2 stage 2 | 710749 | 2026-12-31_02-00-40_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o1 s2 stage 3 | 710749 | 2026-12-31_02-17-35_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o1 s2 stage 4 | 710749 | 2026-12-31_02-34-19_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o1 s3 stage 2 | 710758 | 2026-12-31_01-58-56_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o1 s3 stage 3 | 710758 | 2026-12-31_02-15-35_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o1 s3 stage 4 | 710758 | 2026-12-31_02-32-15_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o2 s1 stage 2 | 708852 | 2026-12-31_01-08-18_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o2 s1 stage 3 | 708852 | 2026-12-31_01-26-30_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o2 s1 stage 4 | 708852 | 2026-12-31_01-44-44_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o2 s2 stage 2 | 710752 | 2026-12-31_02-03-07_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o2 s2 stage 3 | 710752 | 2026-12-31_02-21-05_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o2 s2 stage 4 | 710752 | 2026-12-31_02-38-59_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o2 s3 stage 2 | 710761 | 2026-12-31_02-00-13_TDJonetask-cheetah-stand_back-s2 |
| cheetah ours1ken o2 s3 stage 3 | 710761 | 2026-12-31_02-17-56_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o2 s3 stage 4 | 710761 | 2026-12-31_02-35-48_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o3 s1 stage 2 | 708858 | 2026-12-31_01-09-06_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o3 s1 stage 3 | 708858 | 2026-12-31_01-26-46_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o3 s1 stage 4 | 708858 | 2026-12-31_01-44-52_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o3 s2 stage 2 | 710755 | 2026-12-31_02-00-26_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o3 s2 stage 3 | 710755 | 2026-12-31_02-18-25_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o3 s2 stage 4 | 710755 | 2026-12-31_02-36-02_TDJonetask-cheetah-lf_jump-s2 |
| cheetah ours1ken o3 s3 stage 2 | 710764 | 2026-12-31_02-01-23_TDJonetask-cheetah-crawl-s2 |
| cheetah ours1ken o3 s3 stage 3 | 710764 | 2026-12-31_02-20-23_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah ours1ken o3 s3 stage 4 | 710764 | 2026-12-31_02-39-46_TDJonetask-cheetah-lf_jump-s2 |
| quadruped noret o1 s1 stage 1 | 708847 | 2026-12-31_01-05-11_TDJonetask-quadruped-spin-s2 |
| quadruped noret o1 s1 stage 2 | 708847 | 2026-12-31_01-26-37_TDJonetask-quadruped-sidestep-s2 |
| quadruped noret o1 s1 stage 3 | 708847 | 2026-12-31_01-47-58_TDJonetask-quadruped-walk_backward-s2 |
| quadruped noret o1 s1 stage 4 | 708847 | 2026-12-31_02-09-43_TDJonetask-quadruped-high-s2 |
| quadruped noret o2 s1 stage 1 | 708853 | 2026-12-31_01-06-49_TDJonetask-quadruped-high-s2 |
| quadruped noret o2 s1 stage 2 | 708853 | 2026-12-31_01-29-07_TDJonetask-quadruped-walk_backward-s2 |
| quadruped noret o2 s1 stage 3 | 708853 | 2026-12-31_01-51-00_TDJonetask-quadruped-sidestep-s2 |
| quadruped noret o2 s1 stage 4 | 708853 | 2026-12-31_02-12-45_TDJonetask-quadruped-spin-s2 |
| quadruped noret o3 s1 stage 1 | 708859 | 2026-12-31_01-07-37_TDJonetask-quadruped-walk_backward-s2 |
| quadruped noret o3 s1 stage 2 | 708859 | 2026-12-31_01-29-21_TDJonetask-quadruped-spin-s2 |
| quadruped noret o3 s1 stage 3 | 708859 | 2026-12-31_01-50-36_TDJonetask-quadruped-high-s2 |
| quadruped noret o3 s1 stage 4 | 708859 | 2026-12-31_02-11-50_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o1 s1 stage 2 | 708848 | 2026-12-31_01-06-04_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o1 s1 stage 3 | 708848 | 2026-12-31_01-26-42_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o1 s1 stage 4 | 708848 | 2026-12-31_01-47-43_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o1 s2 stage 2 | 710750 | 2026-12-31_02-01-39_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o1 s2 stage 3 | 710750 | 2026-12-31_02-22-47_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o1 s2 stage 4 | 710750 | 2026-12-31_02-43-49_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o1 s3 stage 2 | 710759 | 2026-12-31_01-58-57_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o1 s3 stage 3 | 710759 | 2026-12-31_02-20-23_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o1 s3 stage 4 | 710759 | 2026-12-31_02-42-08_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o2 s1 stage 2 | 708854 | 2026-12-31_01-08-22_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o2 s1 stage 3 | 708854 | 2026-12-31_01-30-41_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o2 s1 stage 4 | 708854 | 2026-12-31_01-53-28_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o2 s2 stage 2 | 710753 | 2026-12-31_02-03-33_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o2 s2 stage 3 | 710753 | 2026-12-31_02-25-20_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o2 s2 stage 4 | 710753 | 2026-12-31_02-47-03_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o2 s3 stage 2 | 710762 | 2026-12-31_02-01-17_TDJonetask-quadruped-walk_backward-s2 |
| quadruped ours1ken o2 s3 stage 3 | 710762 | 2026-12-31_02-24-07_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o2 s3 stage 4 | 710762 | 2026-12-31_02-45-50_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o3 s1 stage 2 | 708860 | 2026-12-31_01-09-57_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o3 s1 stage 3 | 708860 | 2026-12-31_01-31-58_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o3 s1 stage 4 | 708860 | 2026-12-31_01-54-24_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o3 s2 stage 2 | 710756 | 2026-12-31_02-00-27_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o3 s2 stage 3 | 710756 | 2026-12-31_02-22-05_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o3 s2 stage 4 | 710756 | 2026-12-31_02-43-43_TDJonetask-quadruped-sidestep-s2 |
| quadruped ours1ken o3 s3 stage 2 | 710765 | 2026-12-31_02-01-21_TDJonetask-quadruped-spin-s2 |
| quadruped ours1ken o3 s3 stage 3 | 710765 | 2026-12-31_02-24-03_TDJonetask-quadruped-high-s2 |
| quadruped ours1ken o3 s3 stage 4 | 710765 | 2026-12-31_02-46-48_TDJonetask-quadruped-sidestep-s2 |
| walker noret o1 s1 stage 1 | 708842 | 2026-12-31_01-04-45_TDJonetask-walker-crawl-s2 |
| walker noret o1 s1 stage 2 | 708842 | 2026-12-31_01-26-47_TDJonetask-walker-walk_backward-s2 |
| walker noret o1 s1 stage 3 | 708842 | 2026-12-31_01-49-03_TDJonetask-walker-splits-s2 |
| walker noret o1 s1 stage 4 | 708842 | 2026-12-31_02-10-53_TDJonetask-walker-lf_jump-s2 |
| walker noret o2 s1 stage 1 | 708849 | 2026-12-31_01-06-02_TDJonetask-walker-lf_jump-s2 |
| walker noret o2 s1 stage 2 | 708849 | 2026-12-31_01-30-10_TDJonetask-walker-splits-s2 |
| walker noret o2 s1 stage 3 | 708849 | 2026-12-31_01-53-47_TDJonetask-walker-walk_backward-s2 |
| walker noret o2 s1 stage 4 | 708849 | 2026-12-31_02-17-20_TDJonetask-walker-crawl-s2 |
| walker noret o3 s1 stage 1 | 708855 | 2026-12-31_01-07-36_TDJonetask-walker-splits-s2 |
| walker noret o3 s1 stage 2 | 708855 | 2026-12-31_01-30-29_TDJonetask-walker-crawl-s2 |
| walker noret o3 s1 stage 3 | 708855 | 2026-12-31_01-53-04_TDJonetask-walker-lf_jump-s2 |
| walker noret o3 s1 stage 4 | 708855 | 2026-12-31_02-16-07_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o1 s1 stage 2 | 708843 | 2026-12-31_01-08-39_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o1 s1 stage 3 | 708843 | 2026-12-31_01-30-53_TDJonetask-walker-splits-s2 |
| walker ours1ken o1 s1 stage 4 | 708843 | 2026-12-31_01-54-01_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o1 s2 stage 2 | 710748 | 2026-12-31_02-00-23_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o1 s2 stage 3 | 710748 | 2026-12-31_02-22-39_TDJonetask-walker-splits-s2 |
| walker ours1ken o1 s2 stage 4 | 710748 | 2026-12-31_02-44-58_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o1 s3 stage 2 | 710757 | 2026-12-31_01-58-57_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o1 s3 stage 3 | 710757 | 2026-12-31_02-20-36_TDJonetask-walker-splits-s2 |
| walker ours1ken o1 s3 stage 4 | 710757 | 2026-12-31_02-42-13_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o2 s1 stage 2 | 708850 | 2026-12-31_01-08-18_TDJonetask-walker-splits-s2 |
| walker ours1ken o2 s1 stage 3 | 708850 | 2026-12-31_01-31-54_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o2 s1 stage 4 | 708850 | 2026-12-31_01-55-39_TDJonetask-walker-crawl-s2 |
| walker ours1ken o2 s2 stage 2 | 710751 | 2026-12-31_02-03-02_TDJonetask-walker-splits-s2 |
| walker ours1ken o2 s2 stage 3 | 710751 | 2026-12-31_02-26-01_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o2 s2 stage 4 | 710751 | 2026-12-31_02-49-06_TDJonetask-walker-crawl-s2 |
| walker ours1ken o2 s3 stage 2 | 710760 | 2026-12-31_02-00-14_TDJonetask-walker-splits-s2 |
| walker ours1ken o2 s3 stage 3 | 710760 | 2026-12-31_02-23-58_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o2 s3 stage 4 | 710760 | 2026-12-31_02-48-09_TDJonetask-walker-crawl-s2 |
| walker ours1ken o3 s1 stage 2 | 708856 | 2026-12-31_01-09-07_TDJonetask-walker-crawl-s2 |
| walker ours1ken o3 s1 stage 3 | 708856 | 2026-12-31_01-32-53_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o3 s1 stage 4 | 708856 | 2026-12-31_01-57-10_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o3 s2 stage 2 | 710754 | 2026-12-31_02-03-36_TDJonetask-walker-crawl-s2 |
| walker ours1ken o3 s2 stage 3 | 710754 | 2026-12-31_02-27-52_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o3 s2 stage 4 | 710754 | 2026-12-31_02-52-38_TDJonetask-walker-walk_backward-s2 |
| walker ours1ken o3 s3 stage 2 | 710763 | 2026-12-31_02-01-18_TDJonetask-walker-crawl-s2 |
| walker ours1ken o3 s3 stage 3 | 710763 | 2026-12-31_02-25-39_TDJonetask-walker-lf_jump-s2 |
| walker ours1ken o3 s3 stage 4 | 710763 | 2026-12-31_02-49-27_TDJonetask-walker-walk_backward-s2 |
