# Recheck the generated-plan comparisons

These development checks cover 500 images with two separate planners. [Gather attribution](gather-attribution.md) fixes the Conditional planner and compares requests. [Outline supervision](relative-outline-results.md) fixes the Joint planner and changes the vectors. Pair interventions only within each experiment.

## Rebuild the tables from private evidence

Run from the repository root on the research server. Set `root` to the private Conditional experiment directory, with the archived `draw`, `garments`, `controls`, `intent_links`, `intent_rules`, `plan_clusters` and downstream stages. Keep the versioned code and original Linux line endings. Use the same Python environment as for the [planner](conditional-link-results.md).

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
check() { nice -n18 "$py" -B scripts/check_plan_evidence.py "$root" "$@"; }
check all --first
check initial --published
# After both follow-up studies have sealed and their tables have been published
check all --published
```

`initial`, `gather` and `projected` can be checked separately. Without flags the command verifies the full private archive and rebuilds the tables in memory. The pilot uses ranks 1–8 and 113–120. A full run checks the pilot hashes, all 500 ranks, source manifests, code, cohort sizes and input references for each row. It checks the joint-success identities per design before regenerating counts, paired differences, overlap and graph intervals. The combined run checks the same paired set, reference file and per-design support tags across the three archives. With `--published` it also requires byte equality to each public CSV. It reads hashes of upstream case files from their manifests and verifies the contents of the scoring records themselves. It does not rerun the generator or geometric matcher.

## Recreate the gather controls

Start from the sealed [Conditional drawings and scoring archives](plan-rule-outcomes.md) through graph clustering. Use a fresh private experiment root for the new outputs, with the same upstream stages. Set `features`, `data`, `serial`, `plain`, `relations`, `receiver` and `vectors` as for the [outline fits](relative-outline-results.md). The last two are the parent folders of the original fits. The solver never receives `refs`.

```bash
both() {
    nice -n18 "$py" -B "$@" --first
    nice -n18 "$py" -B "$@"
}
both scripts/draw_gather_attribution.py "$features" "$data" "$serial" "$plain" \
    "$relations" "$receiver/full" "$vectors/full" "$root"
both scripts/grade_gather_attribution.py "$paired" "$refs" "$root"
check gather
```

For the geometry comparison, follow [initial scoring](relative-outline-results.md) and the [projection gate](outline-projection.md). After passing that gate, run the two stages below.

```bash
both scripts/project_relative_outlines.py "$root"
both scripts/verify_relative_outlines.py "$paired" "$refs" "$root"
check projected
```
