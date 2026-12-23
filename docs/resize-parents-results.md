# Starting drawings change the apparent advantage of an edit response

[Plan](resize-parents.md) · [Counts](../reports/resize_parents.csv) · [Paired effects](../reports/resize_parents_pairs.csv) · [Reuse and fallback counts](../reports/resize_parents_reuse.csv)

## Raw drawings

Only 58 of 500 Program drawings passed independent verification before projection. They supplied 888 edits including 20 unavailable spans. The 59 equality-projected parents in [S110](pinned-resize-results.md) also supplied 888 edits by coincidence. The cohorts share 43 design IDs and differ on 31. All methods below used identical interventions on each eligible raw drawing.

| Response | Passes | Mean pass rate by parent | Mean additional movement in mm |
|---|---:|---:|---:|
| Hold | 225 | 27.55% | 0 |
| Ratio | 483 | 59.22% | 11.503 |
| Loose | 503 | 57.96% | 9.976 |
| Guarded Equal | 728 | 80.42% | 11.214 |
| Emitted | 718 | 79.31% | 9.308 |
| Lookup | 705 | 77.16% | 9.219 |
| Release | 511 | 61.77% | 10.169 |
| Retrieved | 499 | 59.65% | 9.944 |
| Reverse | 493 | 60.29% | 11.842 |

Of 744 seams, 86 initially violated equality and therefore retained a tight measured ratio under Guarded Equal. No emitted or lookup request used that fallback on Raw. We [separate this fallback](resize-guard.md) before interpreting the comparison. Even when an independent edit passes, the response may violate its own instructions. The summary counts this separately. Movement sums L1 displacement across unpinned vertices. It is averaged first over all proposals in a parent and then over parents.

Release gained 35 and lost seven passes against Ratio, a parent mean difference of +2.55 percentage points. Resampling the 19 generated graphs gave a descriptive 95% interval [+0.06,+7.07]. It saved an average 2.482 mm [0.946,4.739] on shared successes across 53 contributing parents. Both methods trail the full programs.

Emitted gained 15 and lost two against Lookup (+2.16 points, graph interval [+0.63,+5.23]). On the 703 common successes its average motion difference was zero at recorded precision. Counting all attempts Emitted used 0.089 mm more. Against Guarded Equal it gained 20 and lost 30 (−1.11 points, graph interval [−5.02,+2.59]), while moving 2.404 mm less [1.257,3.902] on the 698 common successes. This leaves a tradeoff between motion and success.

## Keep membership and movement separate

| Parent | Available | Edits | Guarded Equal | Emitted | Lookup | Emitted minus Guarded Equal in parent mean points |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 58 | 888 | 728 | 718 | 705 | −1.11 |
| Equality projection | 59 | 888 | 629 | 608 | 592 | −2.22 |
| Emitted projection | 76 | 1,232 | 931 | 939 | 924 | +0.60 |
| Lookup projection | 73 | 1,160 | 873 | 866 | 849 | −0.37 |

The sign changes on the Emitted cohort. For the 43 shared parents with 600 identical edit addresses, Raw, Emitted and Lookup starts yielded the same responses. Emitted passed 451 versus 446 for Guarded Equal, yet the equally weighted parent difference was −0.048 points. The equality-projected start gave 454 versus 473, or −2.76 points. The counts alone can reverse the interpretation. The mean advantage over Guarded Equal on the full Emitted cohort does not persist on the shared parents.

Each shared parent has the same topology in each cohort. For 23 the Raw coordinates and response programs exactly match the equality-projected start. For the other 20 the equality projection changes the common starting state. The reused projections are dependent observations. Membership selection, repeated graphs and prior development analyses limit the interpretation. No held-out or physical claims follow.

Run `predict_resize_parents.py` under `experiments/structure` with the [S110 paths](pinned-resize-results.md#reproduction) excluding the last peers argument. Then run `grade_resize_parents.py` with all four paths. Append `--published` for replay on a complete archive. The grade step must reproduce both original S110 tables byte for byte.
