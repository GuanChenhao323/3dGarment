# Can neighboring seams predict the missing multiplier?

[Decision rule](neighbor-gather-readout.md) · [Predictor](../experiments/structure/neighbor_gather_readout.py) · [Independent scoring](../experiments/structure/grade_neighbor_gather_readout.py) · [Scores](../reports/neighbor_readout.csv) · [Paired transitions](../reports/neighbor_readout_pairs.csv) · [Decision](../reports/neighbor_readout_gate.csv)

## The missing variable

[SketchGen](https://arxiv.org/abs/2106.02711) encodes heterogeneous primitives and constraints in a sequence. [DAVINCI](https://arxiv.org/abs/2410.22857) jointly infers CAD sketch parameters and constraints from an image. In the garment setting two edges can have the correct partner and operation yet carry a wrong scalar. This experiment isolates the number, after the [fixed-command bound](fixed-program-bound-results.md) precluded an endpoint-only improvement for the original Program emissions.

Use three autonomous development conditions. E reads Program's predicted operations and donor sides. P uses the training lookup on those same 8B drawings. G uses the lookup on the Geometry model's independent drawings. No ground-truth geometry, labels or matches enter any readout.

The [Contour reader](contour-conditioned-amounts.md) selects observed numbers that explain many training examples weighted by proximity to two generated curve lengths. For Context, we temporarily omit every gather and apply the original local solver only to equalities and ease constraints, with ease limits from Contour. This may change the length of an omitted edge through a shared endpoint. We use the two resulting lengths to query the same bank for the gather multiplier. Reverse asks for the opposite length changes, floored at zero. Neither condition applies its temporary changes to the final drawing. The training bank, initial vertices, pairings and donor decisions all stay fixed.

## What changed?

No auxiliary solve failed. The raw Contour results reproduced all three original whole-program and per-stitch counts. E had 126 complete initial assignments and P uses the same ones. G had 141. In the table, *lengths changed* counts gather pairs for which the auxiliary projection changed at least one measured length. *New values* counts different predicted multipliers relative to Contour. *Correct* requires the right operation, physical donor and numerical tolerance at the same independent address.

| Source | Gathers | Lengths changed | New values, Context | New values, Reverse | Correct for each reader | Full programs for each reader /500 |
|---|---:|---:|---:|---:|---:|---:|
| E | 2,288 | 365 | 36 | 30 | 6,585 / 7,632 | 72 |
| P | 2,186 | 342 | 3 | 5 | 6,622 / 7,632 | 69 |
| G | 2,101 | 367 | 11 | 10 | 6,698 / 7,823 | 75 |

Context changed an answer on 18 E, three P and eleven G drawings. Reverse clipped five, four and five length coordinates to zero respectively. The identical final counts do not hide offsetting gains and losses. Each policy passed exactly the same individual reference commands with all three readers. None achieved complete recovery on any of the 111 unfamiliar oriented contours. Context failed the requirement to beat both controls on E, so we did not pass these new numbers to the final solver. No new verification or Joint score is implied.

## Which predictions did the intervention reach?

After observing the zero transitions we [audited every altered value](../experiments/structure/readout_applicability.py) against the reference key, donor and measured receiving length. [All classifications](../reports/neighbor_applicability.csv) are exhaustive. This analysis uses the labels retrospectively.

For E, **none of the 36 Context changes reached a matched gather with the correct donor**. Nineteen had no match, sixteen had another reference type, and one had the wrong donor. An improved value at any of these addresses could not yield a new correct instruction at that address under the original comparison. Of the three P changes, two were unmatched and the third remained numerically wrong. Of the eleven G changes, ten were unmatched and one remained numerically wrong.

We separately counted complete drawings for which every type and side agreed, with at least one command error and *all* errors confined to gather multipliers. E had 19, P had nine and G had sixteen. This is a necessary opportunity set for converting an incorrect program to a correct one by changing gather numbers alone. It does not imply those values can be predicted or executed. Neither Context nor Reverse changed any value on any completely matched design, including these cases. A null outcome on this intervention does not demonstrate that neighboring constraints contain no information about the intended ratio. The query and training decision rule failed to deliver different answers where a numerical fix could have counted.

## Reproduction

Use the private [paired validation paths](paired8-direction-results.md#replay) with the original Contour bank and one CPU thread. The scorer checks the full prediction receipt before joining the independent labels. Each request uses the existing 3 mm semantic tolerance on the reference receiver.

```bash
set -e
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.neighbor_gather_readout "$star" "$val" "$addr" "$val/../conditional_amounts" $phase
done
sealed=$(sha256sum "$star/neighbor_gather_readout/all/done.json" | cut -d" " -f1)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.grade_neighbor_gather_readout "$star" "$val" "$addr" "$refs" "$sealed" $phase
done
```

For full replay use `--full --published` on each module.

| Stage | SHA-256 of done.json |
|---|---|
| Training bank | `c275a5996212a77246739c23adc4c535c182f13da1d2f90f506b15be774b0150` |
| Blind predictions | `bb3a4729bd50056bee2d000f533b17b82bb0c1336652306b1aa35830831882b1` |
| Independent command grades | `717cd5ffe743089fd2473e89407cd79b19cd8171ca835620b45250a5d3b59261` |
| Applicability audit | `e8ccaac56b4d556d434d7624c036b048bfdc28c93fa4d4b7a1e2247f16f0857f` |

After sealing the grades run the retrospective audit on the same private inputs.

```bash
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.readout_applicability "$star" "$val" "$addr" "$refs" $phase
done
```
