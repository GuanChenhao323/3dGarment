# Simultaneous length feasibility on fixed panel selections

The [preregistered study](panel-shared-motion.md) kept the supplied topology and each [previous panel selection](panel-library-motion-results.md) fixed. The solver can move each eligible vertex by at most 10 mm in L1 distance from its initial position. Controls stay fixed. The criterion here is a maximum length residual of 3 mm. Cutting quality is a separate check.

| Support and requests | Drawing | Interval excluded | Previously reached | Jointly excluded | Newly reached | Open | Attainable out of 42 |
|---|---|---:|---:|---:|---:|---:|---:|
| Novel, declared | Original | 38 | 2 | 0 | 2 | 0 | 4 |
| Novel, declared | Selected | 25 | 2 | 1 | 14 | 0 | 16 |
| Familiar, declared | Selected | 24 | 6 | 0 | 11 | 1 | 17–18 |
| Novel, predicted | Original | 6 | 34 | 0 | 2 | 0 | 36 |
| Novel, predicted | Selected | 5 | 32 | 0 | 5 | 0 | 37 |

On the 15 unresolved novel selections under declarations, a replayed dual bound of 3.9541 mm excluded one design. Its two conflicting requests touch the same movable vertex. Both initially failed and each admits a separate solution. The other 14 have explicit simultaneous witnesses. One first linearization from the original position met tolerance. Recomputing directions reached 13 from that start and 13 from the previous solver output, with 14 distinct successes across the two starts. The relaxation's mean displacement attained 13, all covered by iteration.

Only three of the 14 new iterative witnesses passed cutting checks. Ten of the 14 starting selections already failed cutting checks. Of the four initially clean selections, three had a clean iterative witness. We did not optimize over all cut-clean solutions. The exact count of 16 concerns length feasibility only and applies to this particular selection. Different selections remain possible.

For predicted requests on the novel selected drawings, iteration newly satisfied four drawings. None of these four witnesses passed all independent declarations at the supplied slots. The relaxation supplied one additional predicted witness. Each instruction source chose its own panels. Comparing the two rows directly would confound request quality with panel choice.

One shared conflict falls below the allocation threshold of eight. Three clean iterative witnesses trigger the [autonomous experiment](guarded-autonomous.md). See [counts](../reports/sharedmove_counts.csv), [conflicts](../reports/sharedmove_cores.csv) and [decisions](../reports/sharedmove_gate.csv).

## Replay

Use the private study root and paired training stream from the panel selection experiment. Run `experiments/structure/study_shared_motion.py "$star" "$paired"` with `--first`, then without, then with `--published`. The full manifest is `f32f08d49eb8968fdc7f8bb8583f53c8d0fdcdd79f97e23a488200304e479e27`.
