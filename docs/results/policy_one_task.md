# Result 2: policy after ONE new task, fine-tuned (500k updates)


Return on the new task and mean return on every other task of the environment; mean ± std over 3 seeds, mean of the last 5 evaluations (420k-500k).
Pretrained = no training, one evaluation of 5 episodes per seed (noisy). Old B = same fine-tuning on the pretrained B. Not run: walker lie_down (B hardly learns it).

| env | new task | pretrained | old B | ours | seeds won vs old B | others: pretrained | others: old B | others: ours |
|---|---|---|---|---|---|---|---|---|
| walker | crawl | 319 ± 94 | 319 ± 61 | 385 ± 38 | 2/3 | 592 ± 33 | 559 ± 22 | 568 ± 19 |
| walker | walk_backward | 615 ± 39 | 575 ± 43 | 654 ± 28 | 3/3 | 576 ± 36 | 545 ± 22 | 550 ± 7 |
| walker | splits | 803 ± 21 | 742 ± 110 | 971 ± 21 | 3/3 | 566 ± 38 | 536 ± 22 | 550 ± 27 |
| walker | lf_jump | 365 ± 19 | 232 ± 91 | 336 ± 63 | 3/3 | 589 ± 37 | 563 ± 21 | 579 ± 2 |
| **walker** | **mean of the 4** | 526 ± 37 | 467 ± 75 | 587 ± 23 | 3/3 | 581 ± 36 | 551 ± 22 | 562 ± 13 |
| cheetah | crawl | 154 ± 61 | 149 ± 43 | 163 ± 138 | 1/3 | 516 ± 18 | 542 ± 35 | 510 ± 28 |
| cheetah | lf_jump | 459 ± 154 | 517 ± 105 | 647 ± 55 | 2/3 | 490 ± 27 | 512 ± 42 | 522 ± 31 |
| cheetah | stand_back | 609 ± 289 | 744 ± 185 | 769 ± 178 | 2/3 | 478 ± 5 | 493 ± 22 | 497 ± 10 |
| cheetah | lie_on_back | 690 ± 115 | 721 ± 69 | 886 ± 5 | 3/3 | 471 ± 13 | 495 ± 32 | 502 ± 20 |
| **cheetah** | **mean of the 4** | 478 ± 115 | 533 ± 63 | 616 ± 25 | 3/3 | 489 ± 14 | 510 ± 33 | 508 ± 19 |
| quadruped | spin | 182 ± 18 | 188 ± 68 | 325 ± 60 | 3/3 | 474 ± 18 | 478 ± 5 | 465 ± 7 |
| quadruped | sidestep | 150 ± 95 | 248 ± 51 | 362 ± 13 | 3/3 | 477 ± 11 | 473 ± 6 | 487 ± 12 |
| quadruped | walk_backward | 181 ± 77 | 197 ± 30 | 311 ± 37 | 3/3 | 474 ± 19 | 477 ± 6 | 501 ± 12 |
| quadruped | high | 115 ± 31 | 157 ± 39 | 156 ± 19 | 2/3 | 480 ± 16 | 480 ± 6 | 488 ± 9 |
| **quadruped** | **mean of the 4** | 157 ± 39 | 198 ± 11 | 289 ± 19 | 3/3 | 476 ± 16 | 477 ± 4 | 485 ± 3 |

## Run folders

| run | job | folder |
|---|---|---|
| cheetah crawl ours1ken s1 | 703202 | 2026-12-30_22-46-59_TDJonetask-cheetah-crawl-s2 |
| cheetah crawl ours1ken s2 | 705438 | 2026-12-30_23-56-54_TDJonetask-cheetah-crawl-s2 |
| cheetah crawl ours1ken s3 | 707903 | 2026-12-31_01-08-26_TDJonetask-cheetah-crawl-s2 |
| cheetah crawl pre s1 | 703203 | 2026-12-30_22-46-59_TDJonetask-cheetah-crawl-s2_1 |
| cheetah crawl pre s2 | 705438 | 2026-12-30_23-39-49_TDJonetask-cheetah-crawl-s2 |
| cheetah crawl pre s3 | 707903 | 2026-12-31_00-50-50_TDJonetask-cheetah-crawl-s2 |
| cheetah lf_jump ours1ken s1 | 704195 | 2026-12-30_23-15-03_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lf_jump ours1ken s2 | 705438 | 2026-12-31_00-13-27_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lf_jump ours1ken s3 | 707903 | 2026-12-31_01-25-45_TDJonetask-cheetah-lf_jump-s2 |
| cheetah lie_on_back ours1ken s1 | 704197 | 2026-12-30_23-15-03_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah lie_on_back ours1ken s2 | 705439 | 2026-12-30_23-56-54_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah lie_on_back ours1ken s3 | 707904 | 2026-12-31_01-07-24_TDJonetask-cheetah-lie_on_back-s2 |
| cheetah stand_back ours1ken s1 | 704196 | 2026-12-30_23-15-03_TDJonetask-cheetah-stand_back-s2 |
| cheetah stand_back ours1ken s2 | 705439 | 2026-12-30_23-40-16_TDJonetask-cheetah-stand_back-s2 |
| cheetah stand_back ours1ken s3 | 707904 | 2026-12-31_00-50-49_TDJonetask-cheetah-stand_back-s2 |
| quadruped high ours1ken s1 | 704200 | 2026-12-30_23-15-59_TDJonetask-quadruped-high-s2 |
| quadruped high ours1ken s2 | 705441 | 2026-12-31_00-01-35_TDJonetask-quadruped-high-s2 |
| quadruped high ours1ken s3 | 707911 | 2026-12-31_01-12-13_TDJonetask-quadruped-high-s2 |
| quadruped sidestep ours1ken s1 | 704198 | 2026-12-30_23-15-10_TDJonetask-quadruped-sidestep-s2 |
| quadruped sidestep ours1ken s2 | 705440 | 2026-12-31_00-23-14_TDJonetask-quadruped-sidestep-s2 |
| quadruped sidestep ours1ken s3 | 707905 | 2026-12-31_01-32-40_TDJonetask-quadruped-sidestep-s2 |
| quadruped spin ours1ken s1 | 703204 | 2026-12-30_22-46-59_TDJonetask-quadruped-spin-s2_3 |
| quadruped spin ours1ken s2 | 705440 | 2026-12-31_00-01-47_TDJonetask-quadruped-spin-s2 |
| quadruped spin ours1ken s3 | 707905 | 2026-12-31_01-11-56_TDJonetask-quadruped-spin-s2 |
| quadruped spin pre s1 | 703205 | 2026-12-30_22-46-59_TDJonetask-quadruped-spin-s2_1 |
| quadruped spin pre s2 | 705440 | 2026-12-30_23-40-58_TDJonetask-quadruped-spin-s2 |
| quadruped spin pre s3 | 707905 | 2026-12-31_00-51-20_TDJonetask-quadruped-spin-s2 |
| quadruped walk_backward ours1ken s1 | 704199 | 2026-12-30_23-15-39_TDJonetask-quadruped-walk_backward-s2 |
| quadruped walk_backward ours1ken s2 | 705441 | 2026-12-30_23-41-09_TDJonetask-quadruped-walk_backward-s2 |
| quadruped walk_backward ours1ken s3 | 707911 | 2026-12-31_00-51-30_TDJonetask-quadruped-walk_backward-s2 |
| walker crawl ours1ken s1 | 703206 | 2026-12-30_22-46-59_TDJonetask-walker-crawl-s2 |
| walker crawl ours1ken s2 | 705436 | 2026-12-31_00-02-47_TDJonetask-walker-crawl-s2 |
| walker crawl ours1ken s3 | 707900 | 2026-12-31_01-12-22_TDJonetask-walker-crawl-s2 |
| walker crawl pre s1 | 703207 | 2026-12-30_22-47-03_TDJonetask-walker-crawl-s2 |
| walker crawl pre s2 | 705436 | 2026-12-30_23-39-49_TDJonetask-walker-crawl-s2 |
| walker crawl pre s3 | 707900 | 2026-12-31_00-50-14_TDJonetask-walker-crawl-s2 |
| walker lf_jump ours1ken s1 | 703208 | 2026-12-30_22-47-03_TDJonetask-walker-lf_jump-s2 |
| walker lf_jump ours1ken s2 | 705437 | 2026-12-31_00-05-30_TDJonetask-walker-lf_jump-s2 |
| walker lf_jump ours1ken s3 | 707902 | 2026-12-31_01-13-36_TDJonetask-walker-lf_jump-s2 |
| walker splits ours1ken s1 | 703209 | 2026-12-30_22-47-03_TDJonetask-walker-splits-s2 |
| walker splits ours1ken s2 | 705437 | 2026-12-30_23-39-49_TDJonetask-walker-splits-s2 |
| walker splits ours1ken s3 | 707902 | 2026-12-31_00-50-19_TDJonetask-walker-splits-s2 |
| walker walk_backward ours1ken s1 | 703210 | 2026-12-30_22-47-03_TDJonetask-walker-walk_backward-s2 |
| walker walk_backward ours1ken s2 | 705436 | 2026-12-31_00-24-56_TDJonetask-walker-walk_backward-s2 |
| walker walk_backward ours1ken s3 | 707900 | 2026-12-31_01-34-09_TDJonetask-walker-walk_backward-s2 |
