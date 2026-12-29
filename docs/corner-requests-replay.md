# Replaying the corner-conditioned vector experiment

[Study design](corner-requests.md) · [Model](../experiments/structure/corner_requests.py) · [Paired fitting](../experiments/structure/train_corner_requests.py) · [Drawing](../experiments/structure/draw_corner_requests.py) · [Grading](../experiments/structure/grade_corner_requests.py) · [Statistics](../experiments/structure/corner_stats.py)

Use the server's private archives and the research checkout at `bb56965e` or the same module versions. Set the environment through the definition of `vectors` in the [common instructions](sewn-spacing-replay.md). The repository contains neither per-design data nor weights. The original experiment used CPU 27 with a single thread and PYTHONHASHSEED=264. The variables below refer to the existing cached training set, S245 generated streams and the S268 evaluation. Keep evaluations and weights under the server home directory.

## Direction convention

A seam is indexed in the order returned by the compiler. The opening action carries its training label. It may refer to the second compiled edge. The local donor bits and log ratios are expressed relative to the compiled sides. We assign a message to the start vertex's outgoing block and the end vertex's incoming block. Reversing the two compiled edges while exchanging donor bits leaves vertex features unchanged. A two-stitch test checks both roles at one shared corner. The training code checks that no port is reused.

Let A and B be initial predicted arc lengths, in donor order. For a ray of slope r in A versus B the closest point is (rt,t) with t = (rA+B)/(r²+1). Use r=1 for equality and the predicted gather multiplier for a gather. An ease fraction e permits B ≤ A ≤ (1+e)B. Below or above that interval use the corresponding boundary ray, otherwise retain (A,B). The two signed cost features are the resulting length changes divided by 120 mm. These inputs come from the image decoder's uncorrected prediction. Coupled applies the same formula again after predicting vector corrections. The projected lengths are targets. Closing a panel may change them. We grade the rendered curves after closure and again after the common solver.

## Fit

```bash
export PYTHONHASHSEED=264
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_corner_requests.py tests/test_corner_stats.py --tb=short
for part in small full; do
    extra=()
    if [[ "$part" == small ]]; then extra=(--small); fi
    taskset -c 27 "${cpu[@]}" -m experiments.structure.train_corner_requests "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/$part" "$vectors/$part" "$star" "${extra[@]}"
done
```

The original Free head already exists. Both fits reuse its initialization and 156 → 96 → 64 → 2 architecture. The pilot replays the Free weights exactly. Signals use the program declarations on training examples and predictions at inference. The two new fits use 313 batches per epoch for 18 epochs. Each epoch contains 223,993 equality, 22,573 ease and 55,096 gather requests. Only the training data have those counts. Last-epoch training losses are diagnostic and do not select checkpoints.

| Artifact | SHA-256 |
|---|---|
| Pilot receipt | `38ebfa440453d694d724e088f0c12e752353304b6e1adf7fab6b9a57bbcfee37` |
| Full receipt | `c6b24ab037286eb853dd693002435e9dfc501502a234975c2e0f5ac929331acb` |
| Signal | `9dd8e8dd546b61895c18c234dcb7997ee511922a5f7f1376146b7233d61696d0` |
| Coupled | `7525fa3727d206262e7af7130e54458438261df61c2a2bf89b3a93933e3b5728` |

## Generate before scoring

```bash
corner_draw() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.draw_corner_requests "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$@"
}
corner_draw
corner_draw --published
corner_draw --full
```

Each unique predicted drawing stores the unclosed vectors, their lengths, the selected goals and the measured lengths after closure. Use the owner map to recover identical drawings. The image and mode commands can coincide. The first-eight drawing receipt is `ad6e242d1d0297e5b1e0b4ba77c0313bc7da20cf181f821c7a3563b7a7005492`.

## Score

```bash
corner_grade() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_corner_requests "$star" "$paired" "$refs" "$(sha256sum "$star/corner_draw/all/done.json" | cut -d' ' -f1)" "$@"
}
corner_grade
corner_grade --published
corner_grade --full
```

On completed archives use `--full --published` for recomputation. The grade reads the S268 archive to verify the original independent drawing and each projection. Raw metrics include the issued instructions on unchanged coordinates. Final metrics check the same instructions after projection against the original independent matches and a new geometric match. Each rejection remains in the denominator. The initial shift is the peak L1 vertex difference from Free before the final solver and has no solver cap. The final peak uses that arm's own raw drawing as origin. Binary paired effects and fidelity differences use millionths. Distances use micrometers.

## Check the intermediate lengths

The 500-image drawing receipt was `cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453`. The [stage audit](corner-stages.md) rechecks each projected pair by comparing distances to candidate rays. It evaluates the recorded vectors, goals and integrated lengths, then computes actual curve lengths before and after solving. Groups without a command of a given kind have no row. The two equality arms thus have no gather or ease group.

```bash
corner_stages() {
    taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_corner_stages "$star" cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453 "$@"
}
corner_stages --first > /dev/null
corner_stages | cmp - reports/corner_stages.csv
```

Add `--grade` followed by the final grade receipt to compare raw and final outcomes against every independently graded case. The first eight grading records produced `66e40db5549ca08026793b3834af80dba4d3485cbd55828d25072a7025666ddb`.

## Independent outcomes

The grade receipt was `839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4`. Compare the [paired scores](corner-requests-results.md) with the retrospective transition counts.

```bash
corner_stages --grade 839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4 | cmp - reports/corner_stages.csv
taskset -c 27 "${cpu[@]}" -m experiments.structure.corner_transitions "$star" | cmp - reports/corner_transitions.csv
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_corner_stage_reports.py tests/test_corner_stages.py tests/test_corner_reports.py tests/test_corner_transition_reports.py
```
