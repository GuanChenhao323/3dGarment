# How much does the interpretation of ease matter?

The [harvester](../sewable/harvest/hooks.py) converts some sub-1.10 ruffle ratios to directed upper bounds. This is a modelling choice. The [source program and two additional checks](ease-semantics.md) distinguish projected amounts from permitted intervals. We kept every original evaluation and added the fixed-amount condition to its successes. This is a retrospective sensitivity analysis of development outputs. It does not replace T2 or provide physical ground truth.

## Source audit

Of 14,266 development stitches, 1,089 were labelled ease across 239 garments. Of these, 1,000 arose from explicit coefficient pairs, 60 involved reconstruction from program parameters and 29 had projection metadata. We conservatively kept every projection-involved case outside the explicit subset. We matched each shard to its frozen encoded design and checked all reference addresses, types, directions and rounded factors. Six allowances rounded to zero.

On the original shards, 1,063 ease stitches passed the interval test and 1,050 met the fixed-amount condition. On the encoded references the counts were 1,064 and 1,048 respectively, with losses across six designs. The added condition therefore rejects some reference stitches as well. In the explicit subset it retained 963 of 978 accepted encoded stitches. [Reference counts](../reports/ease_origins.csv) report the number of affected designs, which can overlap between sources. The rounded-zero column always refers to the encoded factor.

## Which results depend on permitting a range?

Each row uses all 500 scheduled images. The arrows compare the original result with the subset of successes also meeting the fixed-amount condition at matched explicit ruffle addresses. The predictions, coordinates and evaluation correspondence are unchanged. The first seven rows are the [paired 8B development study](paired8-results.md). The last three are the [separate construction study](bundle-consensus-results.md), with its own drawn outlines and common ease fallback.

| System | T2 retained | Verified retained | Verified exposed | Joint retained |
|---|---:|---:|---:|---:|
| Geometry raw | 80 → 72 | 59 → 58 | 22 | — |
| Geometry equal | 102 → 56 | 65 → 36 | 30 | 34 → 34 |
| Geometry procedure | 109 → 98 | 76 → 73 | 26 | 63 → 62 |
| Program raw | 83 → 75 | 58 → 55 | 22 | — |
| Program equal | 96 → 57 | 59 → 34 | 26 | 32 → 32 |
| Program procedure | 104 → 95 | 73 → 69 | 26 | 58 → 58 |
| Program emitted | 108 → 97 | 76 → 69 | 29 | 64 → 63 |
| Joint planner with Separate | 179 → 98 | 115 → 64 | 54 | 90 → 58 |
| Joint planner with NoEase | 178 → 102 | 114 → 65 | 52 | 91 → 59 |
| Joint planner with bundle selection | 177 → 99 | 113 → 64 | 52 | 90 → 58 |

Exposed counts verified designs with at least one tested seam. Joint retains the original rule-recovery and self-compliance requirements, with the additional independent check. Raw has no Joint endpoint. Extending the check to every ease address left the first seven rows unchanged. The three construction methods retained 63, 64 and 63 verifications in that order.

The emitted model's verification difference against Geometry raw shrank from +3.4 percentage points (95% paired interval +1.0 to +5.8) to +2.2 (−0.2 to +4.4). Its T2 advantage remained positive under the added check, +5.0 points (+2.6 to +7.6). Against Geometry procedure the verification tie changed to 11 gains and 15 losses, −0.8 points (−2.8 to +1.2). These are paired design bootstrap intervals using 10,000 draws and seed 1212. They do not establish either predictor as superior.

All three disputed seams in the [two previous losses](../reports/consensus_losses.csv) came from explicit coefficient pairs. Under the narrower condition the new drawings still failed all three, but Separate passed only one. Both former Separate successes then failed, so this pair of losses depends on the interval interpretation. The earlier decision to drop the extra adapter stands. Future experiments should separate an instruction's target amount from permission to deviate.

[All arms](../reports/ease_scenarios.csv) · [Paired contrasts](../reports/ease_scenario_pairs.csv) · [Prior losses](../reports/ease_scenario_losses.csv)

## Reproduction

Use the two independently frozen training manifests. Their validation geometry streams must be byte-identical. Use the original private environment and paired development archives. Run each command with `--first`, then without it, then with `--published`. The pilot is ranks 1–8 and 113–120. The [daily log](../reports/daily/2026-12-18.md) records completion hashes.

```bash
nice -n19 "$py" -B scripts/trace_ease_sources.py "$star" "$paired" "$refs" "$HOME/sim_outputs/shards_full/shards"
nice -n19 "$py" -B scripts/measure_ease_sensitivity.py "$star" "$validation" "$addresses" "$refs" "$paired"
```
