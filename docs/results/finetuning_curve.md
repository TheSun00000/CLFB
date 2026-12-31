# Return against the number of fine-tuning updates (one new task, Result 2 runs)

Mean ± std over 3 seeds. Each value averages the last 3 evaluations up to that step (every 20k updates, step 0 left out), so the 500k column differs slightly from policy_one_task.md (last 5).
Pretrained = one evaluation at step 0. Same runs as Result 2, no new folders. Not available for the sequences: each stage starts from the 500k model of the previous one.

| env | tasks | B | pretrained | 20k | 60k | 100k | 140k | 200k | 240k | 300k | 400k | 500k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walker | mean of the 4 new | ours | 526 ± 37 | 383 ± 40 | 422 ± 42 | 486 ± 32 | 521 ± 37 | 540 ± 54 | 554 ± 64 | 556 ± 57 | 563 ± 33 | 591 ± 14 |
| walker | mean of the 4 new | old B | 526 ± 37 | 503 ± 134 | 475 ± 120 | 464 ± 109 | 451 ± 123 | 460 ± 136 | 453 ± 84 | 472 ± 64 | 451 ± 95 | 476 ± 91 |
| walker | every other task | ours | 581 ± 36 | 576 ± 30 | 566 ± 21 | 564 ± 15 | 567 ± 11 | 569 ± 20 | 561 ± 14 | 552 ± 10 | 551 ± 5 | 565 ± 11 |
| walker | every other task | old B | 581 ± 36 | 583 ± 43 | 562 ± 24 | 557 ± 26 | 562 ± 21 | 562 ± 25 | 544 ± 5 | 551 ± 8 | 550 ± 4 | 556 ± 32 |
| cheetah | mean of the 4 new | ours | 478 ± 115 | 248 ± 4 | 308 ± 41 | 421 ± 110 | 491 ± 97 | 561 ± 46 | 595 ± 9 | 618 ± 24 | 594 ± 40 | 623 ± 9 |
| cheetah | mean of the 4 new | old B | 478 ± 115 | 525 ± 111 | 525 ± 91 | 546 ± 63 | 527 ± 59 | 534 ± 65 | 550 ± 53 | 536 ± 69 | 533 ± 46 | 532 ± 75 |
| cheetah | every other task | ours | 489 ± 14 | 506 ± 11 | 507 ± 10 | 510 ± 13 | 508 ± 16 | 504 ± 17 | 502 ± 18 | 505 ± 17 | 511 ± 20 | 509 ± 22 |
| cheetah | every other task | old B | 489 ± 14 | 488 ± 12 | 497 ± 17 | 509 ± 10 | 504 ± 9 | 504 ± 23 | 515 ± 23 | 516 ± 30 | 508 ± 36 | 508 ± 37 |
| quadruped | mean of the 4 new | ours | 157 ± 39 | 216 ± 35 | 251 ± 14 | 267 ± 18 | 257 ± 10 | 271 ± 8 | 279 ± 17 | 283 ± 17 | 279 ± 42 | 300 ± 24 |
| quadruped | mean of the 4 new | old B | 157 ± 39 | 165 ± 19 | 194 ± 14 | 205 ± 13 | 192 ± 10 | 200 ± 13 | 207 ± 17 | 207 ± 15 | 200 ± 13 | 205 ± 5 |
| quadruped | every other task | ours | 476 ± 16 | 476 ± 9 | 484 ± 5 | 489 ± 1 | 486 ± 0 | 487 ± 3 | 485 ± 4 | 482 ± 3 | 484 ± 6 | 484 ± 1 |
| quadruped | every other task | old B | 476 ± 16 | 481 ± 14 | 484 ± 7 | 485 ± 10 | 477 ± 8 | 481 ± 6 | 484 ± 3 | 478 ± 7 | 486 ± 9 | 478 ± 8 |

## Ours, per new task

| env | new task | 20k | 60k | 100k | 140k | 200k | 240k | 300k | 400k | 500k |
|---|---|---|---|---|---|---|---|---|---|---|
| walker | crawl | 149 ± 75 | 161 ± 66 | 296 ± 95 | 387 ± 62 | 350 ± 24 | 401 ± 4 | 391 ± 8 | 380 ± 15 | 393 ± 41 |
| walker | walk_backward | 555 ± 116 | 584 ± 77 | 603 ± 45 | 613 ± 43 | 599 ± 50 | 629 ± 66 | 620 ± 40 | 617 ± 46 | 644 ± 22 |
| walker | splits | 667 ± 158 | 759 ± 122 | 818 ± 161 | 813 ± 150 | 906 ± 82 | 909 ± 109 | 916 ± 118 | 955 ± 28 | 963 ± 37 |
| walker | lf_jump | 161 ± 70 | 183 ± 62 | 229 ± 31 | 272 ± 12 | 306 ± 81 | 276 ± 94 | 298 ± 78 | 301 ± 60 | 364 ± 35 |
| cheetah | crawl | 143 ± 60 | 174 ± 67 | 227 ± 75 | 303 ± 9 | 282 ± 81 | 223 ± 46 | 230 ± 41 | 115 ± 97 | 182 ± 171 |
| cheetah | lf_jump | 332 ± 57 | 365 ± 82 | 445 ± 97 | 491 ± 63 | 483 ± 28 | 542 ± 32 | 594 ± 30 | 640 ± 81 | 656 ± 38 |
| cheetah | stand_back | 211 ± 195 | 246 ± 225 | 279 ± 338 | 362 ± 383 | 638 ± 173 | 743 ± 43 | 766 ± 119 | 738 ± 186 | 769 ± 186 |
| cheetah | lie_on_back | 305 ± 266 | 446 ± 265 | 735 ± 92 | 810 ± 36 | 843 ± 66 | 872 ± 29 | 882 ± 8 | 884 ± 12 | 884 ± 9 |
| quadruped | spin | 300 ± 138 | 311 ± 77 | 298 ± 39 | 290 ± 40 | 305 ± 71 | 328 ± 79 | 327 ± 99 | 298 ± 112 | 374 ± 103 |
| quadruped | sidestep | 252 ± 37 | 314 ± 34 | 340 ± 39 | 350 ± 15 | 349 ± 21 | 371 ± 53 | 370 ± 50 | 372 ± 36 | 356 ± 11 |
| quadruped | walk_backward | 182 ± 54 | 250 ± 13 | 288 ± 22 | 241 ± 57 | 284 ± 24 | 278 ± 32 | 277 ± 40 | 292 ± 27 | 317 ± 40 |
| quadruped | high | 129 ± 31 | 129 ± 28 | 142 ± 22 | 146 ± 12 | 147 ± 40 | 138 ± 26 | 159 ± 17 | 155 ± 14 | 151 ± 17 |
