# A correct auxiliary request can still be broken

[Protocol](exchange-harms.md) · [Events](../reports/exchange_events.csv) · [Instruction classes](../reports/exchange_event_types.csv) · [Decision](../reports/exchange_priority.csv)

We compared the two [connected outputs](exchange-primary-results.md) on 7,632 original independent matches across 500 Program inputs. Both methods used the same drawings and operations in opposite roles. We counted a directed failure when the declared donor and amount gave a residual over 3 mm. An unmatched prediction cannot create a transition in this analysis. The 32 rejections and eleven further drawings without a match remain in the cohort.

| Transition from raw | Emitted only | Procedure only | Both |
| --- | ---: | ---: | ---: |
| Failure introduced | 29 on 13 designs | 14 on 8 | 16 on 7 |
| Failure repaired | 82 on 41 designs | 56 on 27 | 229 on 89 |

A design can occur in several cells. These counts reproduce the differences of 15 additional failures and 26 additional repairs. Of the 29 Emitted-only failures, 24 retained their original reference pair under both final rematches. All 29 had differing operations. All 29 ended within tolerance under the emitted request itself, yet none had a correct emitted instruction under the independent receiver test. Only three such requests already passed on the initial drawing. All three shared moved vertices with initially violated requests. Shared vertices alone cannot explain the full difference.

**Procedure was correct on 26 of those 29 pairs.** It specified ease in 18 cases and equality in five where Emitted specified gathering. On three more it specified gathering where Emitted specified equality. In all 26 cases the Procedure request passed before motion and failed on the Emitted output. The same signal was much rarer in the opposite direction, six of 14 Procedure-only failures. On the 16 shared failures neither instruction was correct. In contrast, 45 of 82 Emitted-only repairs occurred with identical instructions at the affected seam. Other requests and the choice of coordinates also matter.

## How did the previous screen miss them?

A follow-up joined the 26 alerts with the [choice records](exchange-primary.md). All were on drawings with some unmet primary request after full projection. Fourteen ended on Minimum, ten on a mixture and two on projection. No mixed drawing was vetoed among these failures. A global choice between two candidates cannot protect a passing auxiliary request if both candidates violate it. The old Minimum optimizer protects requests already met by the projected primary. This includes harmful corrections that honor an incorrect primary. Test protection of initially satisfied requests directly, using both sources without access to these labels.

## Reproduction

Use the private [paired development inputs](exchange-primary-results.md) and run `python -B -m experiments.structure.exchange_harms "$val" "$addr" "$refs" "$star" --published`. Omit `--published` on a new archive. Code 6bea9d55 checks the eight-case prefix and all 500 designs. Full receipt `e195c4732fec03753831ff3bad31ae98bf816198a786539798221956eb6dcfa8`. The archived event index uses sorted stitch addresses, with raw and final satisfaction under both readers.
