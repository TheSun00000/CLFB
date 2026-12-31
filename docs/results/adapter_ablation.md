# Adapter ablation: fixed or trained W, with or without the floor (one new task, 500k updates)

Setup of Result 2 (docs/results/policy_one_task.md: frozen B of ours; fine-tuned L, F, actor; 0% focus on the new task); only the adapter changes. Mean ± std over 3 seeds, last 5 evaluations.
Floor = singular values of the initial W raised to at least 0.5. Not run: trained W without the floor. Seeds 2-3 were launched after seeing part of the seed-1 results.

| env | new task | old B | fixed W, no floor | fixed W + floor | trained W + floor (paper) |
|---|---|---|---|---|---|
| walker | crawl | 319 ± 61 | 307 ± 90 | 403 ± 39 | 385 ± 38 |
| walker | walk_backward | 575 ± 43 | 680 ± 11 | 678 ± 50 | 654 ± 28 |
| walker | splits | 742 ± 110 | 792 ± 186 | 978 ± 4 | 971 ± 21 |
| walker | lf_jump | 232 ± 91 | 301 ± 89 | 329 ± 45 | 336 ± 63 |
| **walker** | **mean of the 4** | 467 ± 75 | 520 ± 94 | 597 ± 30 | 587 ± 23 |
| **walker** | every other task | 551 ± 22 | 560 ± 5 | 563 ± 16 | 562 ± 13 |
| cheetah | crawl | 149 ± 43 | 168 ± 90 | 76 ± 52 | 163 ± 138 |
| cheetah | lf_jump | 517 ± 105 | 549 ± 95 | 628 ± 60 | 647 ± 55 |
| cheetah | stand_back | 744 ± 185 | 497 ± 261 | 732 ± 183 | 769 ± 178 |
| cheetah | lie_on_back | 721 ± 69 | 670 ± 59 | 865 ± 39 | 886 ± 5 |
| **cheetah** | **mean of the 4** | 533 ± 63 | 471 ± 107 | 575 ± 70 | 616 ± 25 |
| **cheetah** | every other task | 510 ± 33 | 500 ± 23 | 500 ± 24 | 508 ± 19 |
| quadruped | spin | 188 ± 68 | 190 ± 70 | 358 ± 60 | 325 ± 60 |
| quadruped | sidestep | 248 ± 51 | 356 ± 35 | 356 ± 21 | 362 ± 13 |
| quadruped | walk_backward | 197 ± 30 | 306 ± 34 | 304 ± 38 | 311 ± 37 |
| quadruped | high | 157 ± 39 | 136 ± 8 | 161 ± 16 | 156 ± 19 |
| **quadruped** | **mean of the 4** | 198 ± 11 | 247 ± 15 | 295 ± 14 | 289 ± 19 |
| **quadruped** | every other task | 477 ± 4 | 479 ± 6 | 482 ± 10 | 485 ± 3 |

## Run folders

Old B and trained W: see policy_one_task.md.

| run | job | folder |
|---|---|---|
| cheetah lf_jump fixed + floor s1 | 725600 | 2026-12-31_09-58-24_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lie_on_back fixed + floor s1 | 725601 | 2026-12-31_09-58-24_TDJonetask-cheetah-lie_on_back-s2 |
| walker crawl fixed no floor s1 | 727722 | 2026-12-31_11-08-30_TDJonetask-walker-crawl-s2_1 |
| walker walk_backward fixed no floor s1 | 727722 | 2026-12-31_11-31-15_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed no floor s1 | 727722 | 2026-12-31_11-53-47_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed no floor s1 | 727722 | 2026-12-31_12-16-19_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed no floor s1 | 727723 | 2026-12-31_11-08-30_TDJonetask-cheetah-crawl-s2_1 |
| cheetah lf_jump fixed no floor s1 | 727723 | 2026-12-31_11-27-13_TDJonetask-cheetah-lf_jump-s2 |
| cheetah stand_back fixed no floor s1 | 727723 | 2026-12-31_11-45-56_TDJonetask-cheetah-stand_back-s2 |
| cheetah lie_on_back fixed no floor s1 | 727723 | 2026-12-31_12-03-38_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped spin fixed no floor s1 | 727724 | 2026-12-31_11-08-30_TDJonetask-quadruped-spin-s2_1 |
| quadruped sidestep fixed no floor s1 | 727724 | 2026-12-31_11-29-12_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed no floor s1 | 727724 | 2026-12-31_11-49-23_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed no floor s1 | 727724 | 2026-12-31_12-09-41_TDJonetask-quadruped-high-s2 |
| walker crawl fixed + floor s1 | 727725 | 2026-12-31_11-08-30_TDJonetask-walker-crawl-s2 |
| walker walk_backward fixed + floor s1 | 727725 | 2026-12-31_11-30-37_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed + floor s1 | 727725 | 2026-12-31_11-52-13_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed + floor s1 | 727725 | 2026-12-31_12-13-47_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed + floor s1 | 727726 | 2026-12-31_11-08-30_TDJonetask-cheetah-crawl-s2 |
| cheetah stand_back fixed + floor s1 | 727726 | 2026-12-31_11-27-13_TDJonetask-cheetah-stand_back-s2 |
| quadruped spin fixed + floor s1 | 727727 | 2026-12-31_11-08-30_TDJonetask-quadruped-spin-s2 |
| quadruped sidestep fixed + floor s1 | 727727 | 2026-12-31_11-29-51_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed + floor s1 | 727727 | 2026-12-31_11-50-10_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed + floor s1 | 727727 | 2026-12-31_12-10-32_TDJonetask-quadruped-high-s2 |
| walker crawl fixed no floor s2 | 730470 | 2026-12-31_12-14-58_TDJonetask-walker-crawl-s2 |
| walker walk_backward fixed no floor s2 | 730470 | 2026-12-31_12-40-43_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed no floor s2 | 730470 | 2026-12-31_13-06-37_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed no floor s2 | 730470 | 2026-12-31_13-28-51_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed no floor s2 | 730471 | 2026-12-31_12-15-04_TDJonetask-cheetah-crawl-s2 |
| cheetah lf_jump fixed no floor s2 | 730471 | 2026-12-31_12-32-24_TDJonetask-cheetah-lf_jump-s2 |
| cheetah stand_back fixed no floor s2 | 730471 | 2026-12-31_12-49-24_TDJonetask-cheetah-stand_back-s2 |
| cheetah lie_on_back fixed no floor s2 | 730471 | 2026-12-31_13-05-35_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped spin fixed no floor s2 | 730472 | 2026-12-31_12-15-06_TDJonetask-quadruped-spin-s2 |
| quadruped sidestep fixed no floor s2 | 730472 | 2026-12-31_12-35-22_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed no floor s2 | 730472 | 2026-12-31_12-55-25_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed no floor s2 | 730472 | 2026-12-31_13-15-47_TDJonetask-quadruped-high-s2 |
| walker crawl fixed + floor s2 | 730473 | 2026-12-31_12-19-59_TDJonetask-walker-crawl-s2 |
| walker walk_backward fixed + floor s2 | 730473 | 2026-12-31_12-42-13_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed + floor s2 | 730473 | 2026-12-31_13-04-02_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed + floor s2 | 730473 | 2026-12-31_13-25-46_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed + floor s2 | 730474 | 2026-12-31_12-20-04_TDJonetask-cheetah-crawl-s2 |
| cheetah lf_jump fixed + floor s2 | 730474 | 2026-12-31_12-36-24_TDJonetask-cheetah-lf_jump-s2 |
| cheetah stand_back fixed + floor s2 | 730474 | 2026-12-31_12-53-01_TDJonetask-cheetah-stand_back-s2 |
| cheetah lie_on_back fixed + floor s2 | 730474 | 2026-12-31_13-09-28_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped spin fixed + floor s2 | 730475 | 2026-12-31_12-16-48_TDJonetask-quadruped-spin-s2 |
| quadruped sidestep fixed + floor s2 | 730475 | 2026-12-31_12-37-08_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed + floor s2 | 730475 | 2026-12-31_12-57-30_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed + floor s2 | 730475 | 2026-12-31_13-17-47_TDJonetask-quadruped-high-s2 |
| walker crawl fixed no floor s3 | 730476 | 2026-12-31_12-16-48_TDJonetask-walker-crawl-s2 |
| walker walk_backward fixed no floor s3 | 730476 | 2026-12-31_12-39-15_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed no floor s3 | 730476 | 2026-12-31_13-01-20_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed no floor s3 | 730476 | 2026-12-31_13-23-26_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed no floor s3 | 730477 | 2026-12-31_12-21-44_TDJonetask-cheetah-crawl-s2 |
| cheetah lf_jump fixed no floor s3 | 730477 | 2026-12-31_12-38-07_TDJonetask-cheetah-lf_jump-s2 |
| cheetah stand_back fixed no floor s3 | 730477 | 2026-12-31_12-54-14_TDJonetask-cheetah-stand_back-s2 |
| cheetah lie_on_back fixed no floor s3 | 730477 | 2026-12-31_13-10-22_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped spin fixed no floor s3 | 730478 | 2026-12-31_12-21-44_TDJonetask-quadruped-spin-s2_1 |
| quadruped sidestep fixed no floor s3 | 730478 | 2026-12-31_12-42-21_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed no floor s3 | 730478 | 2026-12-31_13-02-57_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed no floor s3 | 730478 | 2026-12-31_13-23-55_TDJonetask-quadruped-high-s2 |
| walker crawl fixed + floor s3 | 730479 | 2026-12-31_12-21-44_TDJonetask-walker-crawl-s2 |
| walker walk_backward fixed + floor s3 | 730479 | 2026-12-31_12-44-08_TDJonetask-walker-walk_backward-s2 |
| walker splits fixed + floor s3 | 730479 | 2026-12-31_13-06-13_TDJonetask-walker-splits-s2 |
| walker lf_jump fixed + floor s3 | 730479 | 2026-12-31_13-28-25_TDJonetask-walker-lf_jump-s2 |
| cheetah crawl fixed + floor s3 | 730480 | 2026-12-31_12-21-44_TDJonetask-cheetah-crawl-s2_1 |
| cheetah lf_jump fixed + floor s3 | 730480 | 2026-12-31_12-38-04_TDJonetask-cheetah-lf_jump-s2 |
| cheetah stand_back fixed + floor s3 | 730480 | 2026-12-31_12-54-16_TDJonetask-cheetah-stand_back-s2 |
| cheetah lie_on_back fixed + floor s3 | 730480 | 2026-12-31_13-10-27_TDJonetask-cheetah-lie_on_back-s2 |
| quadruped spin fixed + floor s3 | 730481 | 2026-12-31_12-21-44_TDJonetask-quadruped-spin-s2 |
| quadruped sidestep fixed + floor s3 | 730481 | 2026-12-31_12-42-18_TDJonetask-quadruped-sidestep-s2 |
| quadruped walk_backward fixed + floor s3 | 730481 | 2026-12-31_13-02-52_TDJonetask-quadruped-walk_backward-s2 |
| quadruped high fixed + floor s3 | 730481 | 2026-12-31_13-23-55_TDJonetask-quadruped-high-s2_1 |
