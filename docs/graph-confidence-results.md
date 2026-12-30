# S336. Scoring the five candidates still falls short of Joint

[Design](graph-confidence.md) · [Scores](../reports/graph_confidence_scores.csv) · [Paired changes](../reports/graph_confidence_pairs.csv) · [Gate](../reports/graph_confidence_gate.csv)

| Selection | Graph | Signed | Exact | Named commands | Graph on unfamiliar 42 |
|---|---:|---:|---:|---:|---:|
| Height | 331 | 323 | 195 | 77 | 8 |
| Joint | 347 | 336 | 211 | 77 | 8 |
| Agreement | 342 | 331 | 209 | 78 | 7 |
| Shifted scores | 319 | 309 | 194 | 79 | 5 |
| Aligned scores | 339 | 328 | 205 | 80 | 8 |

Scoring with the intended image produced 20 more graph matches than with shifted scores. Against the primary control Joint it gained seven and lost 15 (−1.60 percentage points, 95% interval −3.52 to +0.20). Seven gains and four losses on named programs did not compensate for reduced structural recovery. The original drawing and transfer test is still required for geometry claims.

On Height's 169 incompatible designs the selector recovered 24 graphs and only one named program. The five candidates omitted the correct graph on 116 images, including 30 of the 42 unfamiliar graphs. Stop selecting among these same candidates. Additional proposals would need to improve recovery without a reference-informed selector. Keep the existing geometry branch and preserve the original comparison.

## Reproduction

Use the CPU environment of [S314](boundary-energy-results.md) with the S243, S314 and S328 receipts. Selections require the original generated plans. The second selector also requires the original frozen weights. On each pair of steps, replay the full predictions and grades with `--full --published` once the tables are in place. Git revisions af3689e8 and f4041a6b implement S335 and S336 respectively.

```bash
python -m experiments.structure.graph_proposal_vote "$star" "$paired"
python -m experiments.structure.graph_proposal_vote "$star" "$paired" --published
python -m experiments.structure.graph_proposal_vote "$star" "$paired" --full
python -m experiments.structure.grade_graph_proposals "$star" "$paired" "$refs" "$(sha256sum "$star/graph_proposal_vote/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_graph_proposals "$star" "$paired" "$refs" "$(sha256sum "$star/graph_proposal_vote/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.grade_graph_proposals "$star" "$paired" "$refs" "$(sha256sum "$star/graph_proposal_vote/all/done.json"|cut -d' ' -f1)" --full
python -m pytest -q --tb=short -p no:cacheprovider tests/test_graph_confidence.py
python -m experiments.structure.graph_confidence "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
python -m experiments.structure.graph_confidence "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
python -m experiments.structure.graph_confidence "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
python -m experiments.structure.grade_graph_confidence "$star" "$(sha256sum "$star/graph_confidence/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.grade_graph_confidence "$star" "$(sha256sum "$star/graph_confidence/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.grade_graph_confidence "$star" "$(sha256sum "$star/graph_confidence/all/done.json"|cut -d' ' -f1)" --full
```
