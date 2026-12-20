# A fixed-drawing ceiling on autonomous joint success

[Registered comparison](guarded-autonomous.md) · [Scores](../reports/guardauto_counts.csv) · [Selection](../reports/guardauto_flow.csv) · [Paired changes](../reports/guardauto_pairs.csv) · [Decision](../reports/guardauto_gate.csv) · [Post hoc bounds](../reports/guardbound_joint.csv)

The 8B models generated both geometry and stitch addresses from the same 500 development images. We reused their frozen outputs. Program emitted its own operations. Procedure retrieves operations from training and Equal requests equal seam lengths. Each comparison changes only the projection of a fixed set of requests. The first value uses the archived one-step projection. The second permits two guarded iterative starts inside the same 10 mm displacement budget. Both include all rejections and unmatched cases.

| Source | Own requests | T2 | Verified | Joint | T1 failures | Joint upper bound |
|---|---:|---:|---:|---:|---:|---:|
| Program emitted | 156 → 171 | 108 → 110 | 76 → 76 | 64 → 64 | 38 → 38 | 64 |
| Program procedure | 154 → 163 | 104 → 106 | 73 → 73 | 58 → 58 | 30 → 30 | 61 |
| Program equal | 117 → 137 | 96 → 102 | 59 → 61 | 32 → 32 | 50 → 50 | 32 |
| Geometry procedure | 165 → 171 | 109 → 111 | 76 → 78 | 63 → 65 | 28 → 28 | 68 |
| Geometry equal | 114 → 136 | 102 → 109 | 65 → 68 | 34 → 34 | 49 → 49 | 34 |

The primary arm had 32 generation rejections, 11 more cases without a match and no solver failures. Among 468 valid generations, 156 already satisfied every emitted request. Independent edge intervals ruled out 293 of the remaining 312. Of the 19 left, a first linearization from raw reached tolerance on four. Iteration from either start reached 16 and accepted 15 after cutting checks. The 15 additional self-consistent drawings give +3.0 percentage points (95% grouped bootstrap interval +1.54 to +4.77 across 325 groups). Thirteen lacked a complete initial correspondence. Neither remaining drawing recovered all the rules. T2 permits partial correspondence. Two T2 gains therefore coexist with zero verified or joint gains and losses.

Compared with the common raw drawings the number of repaired seams rose from 332 to 351, with 140 newly failing seams under both projections. Mean contour IoU changed from .671157 to .671136 and stitch F1 from .610480 to .610429. On the 111 unfamiliar contours the primary method satisfied three more of its own programs and retained zero joint successes. No primary drawing changed among the 42 novel structures. The registered threshold of three extra joint passes failed. Keep the existing baseline. The two extra joint passes for Geometry procedure are exploratory and use different drawings from Program.

## Why the primary joint count cannot increase by projection alone

We derived this bound after grading. [Full rule recovery](rule-recovery.md) requires a complete initial bijection and correct instructions under the receiver test. Both depend only on the initial drawing, its requests and the reference. Joint success additionally requires every predicted request to pass at the adjusted coordinates and independent verification, including rematching and cutting checks.

For each method, take the union of joint successes observed under either solver as a lower bound. For every remaining full-rule case, test each requested seam with independent edge intervals and also solve a [shared-vertex relaxation](shared-endpoint-bounds.md) of all predicted requests. Replay the dual multipliers. Remove the union of certified exclusions from the full-rule count for an upper bound. The two certificates can overlap.

Program emitted has 126 complete correspondences and 67 full-rule cases. Of these, 64 already achieved joint success. Both tests exclude all three others. Even the smallest of their three dual lower bounds exceeded 9.41 mm against a 3 mm tolerance. Thus the lower and upper bounds coincide at 64/500. This statement holds only for fixed raw geometry, seam addresses, commands, correspondence protocol, fixed arc endpoints and interior controls, and the 10 mm per-vertex L1 budget. It does not bound T2, the effect of redrawing panels or the held-out score. Each Procedure arm has three unresolved cases between its observed count and its bound.

The next intervention should change the construction of the initial drawing and its seam plan. Optimizing the same requests more accurately cannot raise the primary joint count here.

## Replay

Use the validation, address and reference paths from the [paired 8B study](paired8-results.md), and the private structure-study root. Run each line first with `--first`, then in full, then with `--published`. The first line has no access to the reference argument. Complete each stage before moving on.

```sh
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B experiments/structure/guarded_autonomous.py "$val" "$addr" "$star" execute
python -B experiments/structure/guarded_autonomous.py "$val" "$addr" "$star" grade --refs "$refs"
python -B experiments/structure/verify_guarded_ceiling.py "$val" "$addr" "$star" "$refs"
```

Revision 832fec67 produced selection 7e8de92e and grading 97b36853. Revision 7a9e7c4d produced proof archive 712e2bb4. The reference enters the independent grading and post hoc bounds. All source drawings, case records and multipliers stay on the research server.
