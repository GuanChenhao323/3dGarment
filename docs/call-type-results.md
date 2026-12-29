# S258. A sewing call often repeats the same wrong decision

[Protocol](call-type-errors.md) · [Native trace](../experiments/structure/call_type_errors.py) · [Voting](../experiments/structure/call_vote.py) · [Origin counts](../reports/call_type_origins.csv) · [Design effects](../reports/call_type_effects.csv) · [Decision](../reports/call_type_decision.csv)

The [long-list experiment](wide-source-results.md) recovered all directed operations on three of 28 new graphs after supplying the correct named layout and verifying that each required role was available. We investigated how the remaining type errors were related in the original drafting program. We recovered all 913 sewing calls behind the 1,445 segments in these 28 designs. We also checked all 34 layouts including those missing roles. The harvested records regenerated both serialized strings exactly. Recompiling the selected source decisions reproduced the earlier classifications and the score at fixed addresses.

## Where could another segment help?

We partition the 134 type errors by their reference call within each garment. A mixed call has more than one declared type. For calls with one declared type, we distinguish unanimous wrong predictions, different wrong predictions with no correct segment and errors with at least one correct sibling. No error was on a single-segment call. Every error with a correct sibling also had one on a different panel pair.

| Emitter | Errors | Mixed | Unanimously wrong | Split, all wrong | Correct sibling | Fixed by plurality | New errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| MetaGarment | 53 | 15 | 0 | 0 | 38 | 10 | 9 |
| Sleeve or BodiceHalf | 41 | 0 | 28 | 0 | 13 | 3 | 2 |
| SkirtLevels | 17 | 6 | 8 | 0 | 3 | 0 | 0 |
| Cuff classes | 23 | 0 | 20 | 2 | 1 | 0 | 0 |
| Others | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 134 | 21 | 56 | 2 | 55 | 13 | 11 |

The 25 failed designs had errors in one call on nine designs and in several calls on sixteen. A plurality vote within each real call, keeping the original type on ties, raised whole-design type recovery from 3 to 8. This vote ignores donor and amount. It can impose the wrong uniform type on a mixed call. On all 34 designs the count also rose from 3 to 8. On the 24 with adjustable support it rose from 3 to 7.

For the primary 28, the net gain of two seams exceeded the 95th percentile of −37 for [200 random partitions](../reports/call_type_control.csv) preserving each design's call sizes. The random control damages many correct decisions. The comparison with unchanged predictions is the relevant measure of absolute gain. Only 55 of 134 errors had a correct sibling on a homogeneous call, below the registered threshold of 67. This test does not justify learning a grouping for plurality voting.

## Consequence for the representation

A component join and a cuff present different difficulties. Even knowing the exact call, voting fixed only one net error at component joins. Twenty of the 23 cuff errors involved unanimous wrong predictions. The next question is whether a model sees evidence for a sleeve or cuff decision outside the repeated segments. [Wang et al.](https://arxiv.org/html/2607.21213v1) use anatomical panel classification and panel adjacency to guide seam correspondence from supplied 2D panels. Here the conditioning image has to supply evidence before the panels are known. A useful control would vary the relevant image region while retaining the predicted connection and testing the direction of the change in operation scores. A supplied anatomical label would be diagnostic information.

## Reproduction

Use the [S257 environment and receipts](wide-source-results.md#reproduction) with the existing private harvest folders indexed by the frozen validation statistics. A pilot also checks four eligible records. To check a sealed full archive add `--published` to the last line.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.call_type_errors "$data" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.call_type_errors "$data" "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.call_type_errors "$data" "$star" "$paired" "$refs" --full
```

Protocol `f69017c9`, implementation `f04d3bfd`. The first and full receipts start with `e072aa55a0f6006c` and `553db7354645379e`. Index and address data remain private.
