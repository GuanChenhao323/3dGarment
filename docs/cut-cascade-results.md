# Conditional fallback reproduces every PostEarly drawing

The [scheduled execution](cut-cascade.md) made **580 projection calls** for 500 designs. It skipped 420 of the 1,000 calls needed to compute both candidates on every design. This is a 42% reduction in projection calls. We did not benchmark end-to-end runtime. Generating both initial drafts, evaluation, rule prediction and internal iterations of the optimizer are separate costs.

| Result of first projection | Designs | Second projections | Selected output |
| --- | ---: | ---: | --- |
| Clean | 420 | 0 | Early |
| Failed, Wide clean | 18 | 18 | Wide |
| Both failed | 62 | 62 | Early with failure recorded |

[Counts](../reports/cut_cascade.csv) · [Original outcomes](cut-route-results.md) · [Execution code](../experiments/structure/cut_cascade.py)

When Early passes, it wins whether Wide passes or fails. If Early fails, the second solution is necessary to apply the fixed priority. Only the acceptance test and the fixed priority govern this choice. The code received the neutral and conditioned drafts with matching stitch addresses and predicted Separate operations. The independent scorer retains the original Interval attachment.

All attempted solution records matched the archived records exactly. Every selected branch, vertex array, native pattern serialization and set of final cutting failures matched its original counterpart. Independent results therefore carry over without rescoring or adding samples. The 112 signed verifications and 88 signed Joint passes compare with 111 and 87 for Early alone. The larger benefit of the fallback is 18 fewer cutting failures.

From 72a22129 run `python -B experiments/structure/cut_cascade.py ROOT` with checkout and scripts on PYTHONPATH. Use a single thread per process because the original projector temporarily sets its radius during a solve. Add `--full` after the pilot and `--published` to audit all 500. Receipt `6fb6814b58af9662b2f67542d057577e0e3b701973af672c323e8bfcd99136cd`.
