# Requiring specific keys prevents most new damage on Geometry

[Protocol](sewn-address-backoff.md) · [Counts](../reports/slotguard_counts.csv) · [Paired changes](../reports/slotguard_pairs.csv) · [Decision](../reports/slotguard_gate.csv)

The earlier [8B analysis](sewn-address-failures-results.md) informed this rule. Choose Ordinal for a changed drawing only when all changes use training addresses containing both sewn degrees. Otherwise use Named. All 1,500 decisions on 500 shared images were sealed before this comparison. Reuse one entire archived solve per decision. The initial match was used only for stratification.

| Stream | Switches on complete / incomplete maps | Joint | Verified | T2 | Cutting failures | Damaged seams |
|---|---:|---:|---:|---:|---:|---:|
| Geometry Named | — | 63 | 76 | 109 | 28 | 68 |
| Geometry selected | 70 / 94 | 66 | 76 | 108 | 29 | 67 |
| Program Named | — | 58 | 73 | 104 | 30 | 59 |
| Program selected | 61 / 98 | 62 | 73 | 105 | 36 | 60 |
| Joint Free Named | — | 71 | 78 | 105 | 70 | 124 |
| Joint Free selected | 91 / 254 | 74 | 77 | 105 | 69 | 114 |

On Geometry, unrestricted Ordinal damaged 205 matched seams. Requiring a degree-specific key brought the number down to 67, one below Named, while retaining four joint gains and one loss. Cutting failures increased on two designs and decreased on one. T2 gained one and lost two. Program retained six additional cutting failures. [Joint Free](sewn-address-joint-results.md) still lost one verified design. No stream passed. Close the fallback and retain Named. A specific local key can occur even when the whole drawing lacks a complete correspondence.

## Replay

Revision 0e96aa3d. Run `experiments/structure/backoff_sewn.py VAL ADDRESS_ROOT ROOT PAIRED predict` then change `predict` to `grade` once both drawing archives have been graded. Use `--first` before each full pass, or `--published` to check archived cases and tables. Prediction a665f75f, grade 907e7d17. Run `experiments/structure/verify_sewn.py ROOT` to validate receipts, reconcile selected outcomes with original drawing records and recompute the public tables without a new solve.
