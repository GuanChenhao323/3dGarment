# Selecting a response when the original lengths admit several commands

[Protocol and derivation](resize-choice.md) · [Totals](../reports/resize_choice.csv) · [Paired differences](../reports/resize_choice_pairs.csv) · [Implementation](../experiments/structure/seam_envelope.py)

We used the 58 raw Program drawings that had passed verification out of 500. Each of 888 attempted edits had two candidate responses, except for the 20 zero spans which always fail. G was guarded equality. The second option used the emitted program or the training lookup. We selected before joining any per-edit scores. This is a retrospective development comparison using two solves per edit and the archived parent mask. A certificate applies to the specified length checks on a valid parent, with the original addressing and vocabulary. It includes the pinned edit, motion budget and cutting checks. It cannot certify fit, drape or an arbitrary garment.

| Selection with Emitted | Independent passes | Certified | G-only successes taken / 30 | Emitted-only successes taken / 20 | Mean unpinned movement in mm |
|---|---:|---:|---:|---:|---:|
| Always G | 728 | 437 | 30 | 0 | 11.214 |
| Always Emitted | 718 | 379 | 0 | 20 | 9.308 |
| Fallback | 748 | 437 | 30 | 20 | 11.408 |
| Motion | 698 | 379 | 0 | 0 | 9.114 |
| Robust | 748 | 461 | 30 | 20 | 10.350 |
| Reader first | 718 | 379 | 0 | 20 | 9.314 |
| Protected | 748 | 461 | 30 | 20 | 10.350 |

Both candidates passed 698 edits and both failed 140. Protected reached the [previously observed union](resize-guard-results.md) without per-edit reference knowledge. So did two simpler selectors. The certificate alone identifies just six of the 30 G-only winners and zero of the 20 Emitted-only winners. All certified responses passed the independent checks. Protected used Emitted on 97 of 868 nonzero edits, versus 34 for Fallback. Mean movement sums unpinned absolute coordinate changes within an attempt and gives parents equal weight.

Compared with G, Protected gained 20 edits without losses. Its parent-weighted difference was +1.58 percentage points with a 95% bootstrap interval of [+0.10,+5.09] across 19 named stitch graphs. It saved 1.168 mm [0.378,2.357] on the 728 shared successes. Relative to Fallback, it saved 1.170 mm [0.378,2.359] across 748 shared successes but gained zero passes. It used 1.085 mm more on common successes than fixed Emitted. The precondition for favoring Protected over Fallback failed.

With Lookup as the alternative, 43 edits passed G alone and 20 passed Lookup alone. Fallback, Robust and Protected again passed 748. This gives no evidence that maximizing coverage here requires the emitted commands. It also leaves open whether the second solve needs **any** learned command. We [test geometry-only alternatives](envelope-projection.md) next.

Run `predict_resize_choice.py` with the same three arguments as [the S111 predictor](resize-parents-results.md) and then `grade_resize_choice.py ROOT`, each under `experiments/structure`. ROOT denotes the private study root. Append `--published` for replay. The first eight eligible parents were replayed before all 500 positions.
