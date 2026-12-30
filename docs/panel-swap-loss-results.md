# S298–302. When does an improved panel assignment survive verification?

[Training design](panel-swap-loss.md) · [Initial matching](../reports/panel_swap_screen.csv) · [Paired differences](../reports/panel_swap_pairs.csv) · [Expansion criteria](../reports/panel_swap_gate.csv)

## Before projection

Adding a penalty for exchanging two panel assignments increased complete matches from 190 to 196 on the same 500 autonomous Height layouts. This recovered the original Coupled count. The two comparisons give different answers to whether the change helped.

| Outline model | All stitches matched | Matched stitches | All commands correct | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Coupled | 196 | 10,007 | 96 | 87 | .74359 | .76258 |
| Point | 190 | 9,996 | 94 | 90 | .74540 | .76218 |
| Swap | 196 | 10,165 | 97 | 85 | .74506 | .77190 |

Each method produced all 500 drawings. Against Point, Swap gained seven complete assignments and lost one (+1.20 percentage points, paired 95% interval +0.19 to +2.46). Stitch F1 improved by .00972 (+.00370 to +.01649). Mean IoU changed by −.00034 (−.00074 to +.00004). The number of cut failures decreased by five. This met the criterion for projection on all 500. All six net gains in completeness came from familiar contours. Intervals use 325 reference contour groups.

Against Coupled, Swap gained five complete assignments and lost five (0.00 points, −1.22 to +1.25). On the 111 unfamiliar contours, nine matched completely with either correction compared with ten under Coupled. On the nested 42 unfamiliar panel multigraphs, each method had one complete assignment and zero complete programs. The new loss changed which stitches were matched. Before projection 1,384 of 10,165 matched stitches exceeded tolerance with Swap and 1,328 of 9,996 with Point. The two violation counts refer to different sets of stitches.

## What the model learned

Point and Swap use the [same neighboring-panel network](panel-feedback.md), initialized identically and trained on the same 10,000 garments, 301,662 stitches and eight orders. Both predict displacements before coupled length allocation and closure. Each adds 14,786 trainable parameters. The support descriptor sees centered chord endpoints in 16 directions. It omits curved controls and interior concavities. In the last epoch, averaging the 313 batch means in physical units, the pointwise error was 16.873 mm for Point and 16.861 mm for Swap. The mean hinge penalty fell from 1.257 to 1.169 mm. These are training measurements only.

At inference each model sees the same image features, generated layout and predicted seam instructions. Before scoring, the generator reproduced the archived Coupled drawing on every input. Both corrections use the original curve classes and control parameters. Reference outlines enter only the independent evaluation. Model-induced changes to the starting drawing precede the 10 mm solver budget.

## After bounded projection

[All outcomes](../reports/panel_swap_outcomes.csv) · [Paired estimates](../reports/panel_swap_outcome_pairs.csv) · [Transitions](../reports/panel_distance_transfer.csv)

| Model | Self pass | T2 | T2 and complete | Cut failures | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coupled | 477 | 164 | 117 | 86 | 103 | 96 | .74357 | .76192 |
| Point | 478 | 165 | 114 | 90 | 101 | 94 | .74527 | .76192 |
| Swap | 477 | 166 | 118 | 85 | 102 | 96 | .74499 | .76917 |

Swap gained two joint successes against Point and lost none (+0.40 percentage points, 0.00 to +1.06). Both were among the seven new complete matches. One already passed with Coupled. Against Coupled, Swap gained one joint pass and lost one (0.00 points, −0.59 to +0.60). Its mean stitch F1 improved by .00725 against Coupled (+.00132 to +.01371). Higher stitch F1 did not deliver more complete verified designs. The new head corrected 56 matched length errors, introduced six, and lost 127 correspondences on rematching. All three methods solved every drawing. Each passed jointly on five unfamiliar contours and zero unfamiliar multigraphs. The 42 unfamiliar graphs are a subset of 111 unfamiliar contours within this procedural dataset.

![Paired effects on assignment, instruction correctness, verification and joint success](../paper/panel_swap.svg)

## Which geometry determines the change?

[Crossed assignments](../reports/panel_swap_trace.csv) · [Protocol](panel-swap-trace.md) · [Distance audit](panel-distance-audit.md) · [Results](../reports/panel_distance_costs.csv)

For each of the eight changes in complete assignment between Swap and Point, we independently exchanged the panel mapping and the coordinates used for edge matching. Five outcomes changed with the panel mapping alone, each involving two exchanged panels. The other three depended on edge matching alone. Two of the five transpositions were below the training separation threshold on target support. None of the five showed the corresponding reversal of preference under the training proxy. These cases were selected by the change in the official assignment.

Even after including curved outlines, directional support reproduced zero of five reversals. Straight-chord Chamfer at 2 mm and full curves sampled at 32 points reproduced one each. Measuring each of the 32 samples to the opposing curve segments reproduced zero, below the threshold of three for retraining. The independent 2 mm metric reproduced all five as expected. Each had a gap below 0.1 mm in mean assignment cost on at least one drawing. This is a difference in matching cost, separate from the 3 mm seam tolerance.

## Sensitivity to panel sampling

[Selected cases](panel-phase-check.md) · [Outcomes](../reports/panel_phase_check.csv) · [Cohort protocol](panel-resolution-check.md)

On the eight selected transitions, we retained the drawings, stitch partners, commands, solver steps and independent edge matching. We changed the panel boundary samples used to choose the initial and final assignments. At the original 2 mm spacing, every checked field reproduced the archived outcome. A half-step phase shift retained seven complete gains, one loss and both joint gains. At 1 mm there were five complete gains, one loss and one joint gain against one joint loss. At 0.5 mm there were five complete gains, zero losses and one joint gain with zero losses. Only one of the two original joint gains survived all settings. These counts alone cannot describe the other 492 inputs.

### Full-cohort sensitivity check

[Counts and exclusions](../reports/panel_resolution.csv) · [Paired contrasts](../reports/panel_resolution_pairs.csv)

We therefore repeated the joint check at 1 mm over all 500 designs, including unchanged Coupled. The original grading at 2 mm remains primary. There is no evidence that 1 mm is the true correspondence. We retained the original phase, sampling cap, edge matcher and manufacturing tests. Failures of cutting, self-compliance or equal stitch counts remain failures at any panel spacing. The other inputs were all reassessed, including six eligible S301 replays per new method. This check changes no drawing.

| Model | Official 2 mm | At 1 mm | Pass at both | Gained at 1 mm | Lost at 1 mm |
|---|---:|---:|---:|---:|---:|
| Coupled | 96 | 95 | 95 | 0 | 1 |
| Point | 94 | 96 | 93 | 3 | 1 |
| Swap | 96 | 97 | 95 | 2 | 1 |

At 1 mm Swap gained two and lost one against Point (+0.20 points, 95% interval −0.43 to +0.92). Only one gain was common to both comparisons. A pass at both spacings is a property of one method. A gain at both spacings requires that method to pass and the other to fail at each spacing. Against Coupled neither of the two gains at 1 mm was the gain seen at 2 mm. Each method retained five passes among the 111 unfamiliar contours and none among the 42 unfamiliar graphs.

**Decision.** Keep the existing generator. The loss improved mean stitch F1 and restored initial coverage relative to Point. Whole-design differences are comparable in size to the sensitivity to panel sampling. Further evaluation should separate assignment ambiguity from missing structural predictions. The failure on unfamiliar graphs persisted under both spacings.

## Reproduction

Use the [S278 environment](panel-feedback-replay.md) with frozen S272 dependencies. All stages are available at b0abf8b8. Keep one CPU thread, no GPU, PYTHONHASHSEED=264 and the same private inputs. Start new studies in a fresh namespace with the upstream archives available. The diagnostic stages require the exact sealed parents. For an existing archive use the corresponding full call with `--published` added. The raw corrections are measured from Coupled. Only the final projection has a 10 mm bound. Rebuild the plot with `python -B -m experiments.structure.plot_panel_swap`.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/small" "$vectors/small" "$star" --small
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/small" "$vectors/small" "$star" --small
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_panel_swap "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.screen_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_draw/all/done.json"|cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.screen_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_draw/all/done.json"|cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.screen_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_draw/all/done.json"|cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_panel_swap "$star" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_panel_swap "$star" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.project_panel_swap "$star" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_projection/all/done.json"|cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_projection/all/done.json"|cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_projection/all/done.json"|cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.trace_panel_swap "$star" "$paired" "$refs" "$(sha256sum "$star/panel_swap_screen/all/done.json"|cut -d" " -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_distance_audit "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_distance_audit "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_distance_audit "$star" "$paired" "$refs" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_phase_check "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_phase_check "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_phase_check "$star" "$paired" "$refs" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_resolution_check "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_resolution_check "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.panel_resolution_check "$star" "$paired" "$refs" --full
```
