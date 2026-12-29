# S281. Length-preserving reflection rarely clears a whole design

[Protocol and geometric context](cut-reflection.md) · [Search](../reports/reflection_search.csv) · [Outcomes](../reports/reflection_scores.csv) · [Design changes](../reports/reflection_changes.csv)

Reflecting a chain about its two endpoints can move a vertex while preserving every arc length. We tested this on failed cuts of the existing Coupled solutions. In each case the chain could pass through straight and Bézier edges, leaving arcs untouched. The movement certificate was measured from the original unsolved drawing, including the control points. The 10 mm cap did not restart after the first solve. We checked all lengths to within 0.000001 mm.

## Search on 42 designs

| Input | Failed designs | Failed panels | Nontrivial chains | In budget | Clean in budget | Panels recovered | Designs recovered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Autonomous | 25 | 54 | 2,537 | 40 | 2 | 2 | 0 |
| Supplied layout and declarations | 25 | 50 | 4,023 | 36 | 3 | 2 | 1 |

Allowing a longer chain recovered no additional panel over the single-edge control. One of the two selected supplied-input corrections used an interior vertex. The maximum movement bound among edited panels was 4.236 mm on autonomous outputs and 5.257 mm on supplied outputs. No joint or verified decision changed in either condition. Every command, directed reference decision and pairing was preserved on the original correspondence. The autonomous generator stayed at 25 cut failures and zero joint passes. The supplied drawing attained 24 cut failures and three joint passes.

Ignoring the motion cap would give some cut-safe option on eleven autonomous panels and seven supplied panels. Even then, only four autonomous designs and three supplied designs had an option on every failing panel. These counts describe one reflection per panel and say nothing about reachability with continuous changes. No unbounded edit received credit. The registered condition for expansion failed. Test [continuous corrections](continuous-cut.md) while retaining the existing reference checks.

## Replay

From `3dbc68b5`, use the [S279 setting](panel-feedback-replay.md). The [reflection implementation](../experiments/structure/cut_reflection.py) searches before the [grader](../experiments/structure/grade_reflection.py) consults the independent assignment. We use the frozen development ordering, starting with eight ranks and then retaining only the 42 new graphs for this analysis.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_reflection "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_reflection "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_reflection "$star" "$paired" "$refs" --full
sha256sum "$star/cut_reflection"/{first,all}/done.json
```

Pilot receipt `38ade2c4d74c573a12fe6d098f9f2e7c63e2a86d8967c27ad34a6f2eaecff6da`. Full receipt `57836547875145b9334dc0feb7e1704b111ddfb50aa3e4ba880552c6ee8dc77d`.
