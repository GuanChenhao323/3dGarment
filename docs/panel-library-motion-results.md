# Endpoint motion leaves a gap between self-satisfaction and declared lengths

[Protocol](panel-library-motion.md) · [Motion results](../reports/panelmove_counts.csv) · [Fixed-witness audit](../reports/panelgap_partition.csv) · [Decision](../reports/panelmove_gate.csv)

We kept the exact supplied stitch plan on the same 42 novel and 42 matched familiar inputs. The primary test asks whether **every** join at its given address satisfies the original declaration within 3 mm. It does not require recovered instructions, geometric rematching or a cutting pass. It does not estimate image-only generation performance.

## What is possible, and what did the solver achieve?

Each movable vertex has a 10 mm L1 budget from the selected initial outline. Circular arc endpoints are fixed. We used the original line and Bézier length bounds and allowed adjacent edges to claim inconsistent movements at a shared vertex. This supplies a **necessary** test. For the extended pool, all incident edges still have to use the same panel choice. The solver actually ran on the original drawing or the [fixed minimum-worst-error selection](panel-library-compatibility-results.md) computed before moving any vertex. That selection can change the starting drawing without a movement limit. It cannot be credited as a correction inside the 10 mm budget of the original drawing.

| Novel, n = 42 | Before solve | Upper bound under motion | Met requests after solve | Also met independent declarations | Final cutting failures |
|---|---:|---:|---:|---:|---:|
| Original, declarations | 1 | 4 | 2 | 2 | 22 |
| Extended pool, declarations | 1 | 23 | 2 | 2 | 22 |
| Original, predicted | 24 | 36 | 34 | 1 | 23 |
| Extended pool, predicted | 24 | 37 | 32 | 1 | 21 |

For the original drawings optimized for predicted requests, **33 satisfied only the predictions, one satisfied both and eight satisfied neither**. On the 42 familiar controls those counts were 29, two and eleven. The solver introduced no newly failing seam against its optimization requests. It left 545 violations against independent declarations on the original novel drawings. Solving with the declarations instead reduced that count to 469. The original declared arm permitted at most four whole-design passes even under independent endpoint motion. Changing only the final solver on this same input and budget has little room.

On novel inputs the declared extended witness reduced its median worst post-solve error to 17.862 mm versus 76.279 mm for the original drawing. It still had 906 violations across 2,194 seams. Minimizing the worst initial residual and minimizing the number of failed joins are different objectives. On familiar inputs declared success went from three original to six extended witnesses, with seven designs passing on at least one.

## Accounting for the missing 21 successes

The registered half-cohort exclusion threshold required at least 21 novel exclusions. We found 19. The following **post hoc** audit used the exact chosen panels without new selection.

| Stage, declared extended set | Novel | Familiar |
|---|---:|---:|
| No choice survives the relaxed test | 19 | 16 |
| A choice survives but the selected starting panels are ruled out | 6 | 8 |
| Selected panels survive the relaxation but the actual solve fails | 15 | 12 |
| Actual solve meets all declarations | 2 | 6 |

In the novel set, 15 of the first 19 already lacked an admissible pair on some individual seam. Four more could not choose a common panel assignment across neighbors. Of the 23 not excluded, six were lost to selection, 15 remain unresolved and two passed. The unresolved 15 might require incompatible displacements of shared vertices or a different optimization strategy. A loose bound cannot distinguish these explanations. The two successes also passed the cutting test. We have no new rematching or simulation claim.

## Replay

Run each command with `--first` for two pairs, then without it for all 42 pairs, and use `--published` to recompute completed runs. Use the [panel bank](panel-library-results.md) and compatibility archives on the research server.

```sh
python -B experiments/structure/library_motion.py "$star" "$paired"
python -B experiments/structure/audit_library_motion.py "$star" "$paired"
```

Motion revision d0f7edbc, pilot 063d30f4 and full 3b78b99e. Audit revision 495060cf, pilot 57920b37 and full ce27954f. Run `experiments/structure/verify_panel_library.py ROOT` to check source manifests, the 84 paired records and public tables.
