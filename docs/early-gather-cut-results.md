# S369. Why a passing fallback comparison can be misleading

[Registration](early-gather-cut.md) · [Outcomes](../reports/early_cut_scores.csv) · [Failure counts](../reports/early_cut_failures.csv) · [Decision](../reports/early_cut_gate.csv)

The [S368](early-gather-transfer-results.md) comparison missed its cut safeguard by one design. We applied the existing [S351 policy](joint-initial-cut-results.md) to both late and early correction. If the raw Coupled drawing failed the cutting check, the solver received the corresponding Free drawing with the same instructions. This decision uses only the predicted geometry. The instructions still include corrections from S365 with reference access. Selection reproduced the original S351 choices on A.

| All 500 designs | Raw fallbacks | Also failed on raw Free | Cuts removed | Cuts added | Final cut failures | T2 | Verified | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AC with safeguard |87|64|23|1|62|180|118|112|
| CC with safeguard |87|64|23|0|62|191|129|123|

On the 23 interventions, both arms switched once. In each case the replacement Free drawing also had a raw cutting defect. AC had recovered from its initial defect during projection. After switching it finished with one cutting failure. CC had one failure with or without switching. The difference in joint passes stayed at eleven and the difference at fixed Free addresses stayed at ten. The post hoc comparison met the numerical rule by **worsening AC's cut count**. It provides no evidence that the fallback remedied CC's additional defect. We keep the original negative decision.

Both CC failures passed their own commands and had complete transfers with the correct instructions. Neither changed correspondence on rematching. One failed the reference residual check, both before and after rematching of the projected drawing. One failed cutting. The two archived case records place the errors on different designs. The design with a cutting defect passed T2. For AC thirteen designs failed jointly. Eleven had a reference residual above tolerance before rematching and twelve after. Three changed correspondence.

The [new edit study](bounded-gather-direction.md) tests a different question under an absolute movement limit, without any correction from reference values. Its decision does not alter S368.

## Reproduction

Use the S368 directories with the S351 choices. For a clean experiment run the following commands.

```bash
stages early_gather_cut "$star"
run early_gather_cut "$star" --full --published
grade=("$star" --receipt "$(receipt early_gather_cut)")
stages early_gather_cut "${grade[@]}"
run early_gather_cut "${grade[@]}" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_early_cut_tables.py
```

Choices have receipts 1d7954ff and e70ced76. Evaluation has receipts 4f6507a5 and 0c7ce54f.
