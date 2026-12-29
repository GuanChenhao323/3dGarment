# S267. Local interval votes exchange three full programs for three others

[Plan](local-gather-vote.md) · [Fit](../experiments/structure/fit_local_gather.py) · [Prediction](../experiments/structure/predict_local_gather.py) · [Scores](../reports/local_gather_scores.csv) · [Paired comparisons](../reports/local_gather_pairs.csv) · [Decision](../reports/local_gather_gate.csv)

## Predicting within a directed panel pair

The training pass reproduced 301,662 stitch labels and the support and medians of the original instruction bank. For each variable gather it computed the 3 mm interval on its training receiver. We verified all 52,278 variable gather receivers against the original stitch order. Of those, 29,481 required an endpoint exchange after sorting by panel and edge. [Independent reconstruction](../experiments/structure/verify_gather_training.py) from the ordered program JSON reproduced every directed group with a maximum interval endpoint deviation of 1.76 × 10⁻⁷ or less after log encoding. All 43,864 votes from 1,059 groups admitted a common value for the same donor side within that record and refinement. One vote can represent several segments. The training groups exclude fixed 1.1 requests.

We used the [Global generator](branch-supervision-results.md) and retained all 500 development images, including 279 without a completely correct directed program. The six policies use identical generated panel layouts, sewn edges, flips, directed types and ease. Each intervention changed 2,279 of the 2,289 predicted variable amounts. The table counts hits at named addresses on the 1,161 variable gathers with matching connections and directions. The full program check allows a consistent signed correspondence and checks every operation.

| Reader | Named variable hits | All named hits | Full / 500 | Gained / lost vs Median | Full / 32 newly directed |
|---|---:|---:|---:|---:|---:|
| Median | 164 | 8,591 | 118 | 0 / 0 | 2 |
| Prior without image selection | 176 | 8,603 | 117 | 2 / 3 | 3 |
| Whole grid | 175 | 8,602 | 117 | 2 / 3 | 3 |
| Reversed window | 174 | 8,601 | 120 | 5 / 3 | 4 |
| Next image | 159 | 8,586 | 117 | 2 / 3 | 3 |
| Local | 162 | 8,589 | 118 | 3 / 3 | 4 |

Local gained 88 and lost 90 matched gather hits against Median. Its whole-program difference was zero with a descriptive 95% interval from −0.76 to +0.85 percentage points after resampling 325 contour groups. All approaches passed four of 111 unfamiliar contours and none of 42 new graphs. The chosen window failed both the five-design gain and named-hit criteria. We keep the original predictions for drawing.

## Which changes came from image selection?

We inspected the paired outcomes after scoring. Only nine images changed whole-program status under any intervention. Three passed only under Median. Two of the three Local gains also occurred under all four other voting policies, including Prior. Only one required Local among these policies. Three more passed only under Reverse. Thus the common voting rule already accounts for all three losses. A local image neighborhood was sufficient for one additional success over Prior. The reversed window passed two more designs than Local. Its difference against Median was +0.4 percentage points with a 95% contour interval from −0.54 to +1.45 points. The evidence does not justify selecting an image band by flat placement for this estimator.

This result concerns amounts under a generated refinement. It cannot establish whether a rendering contains the information to identify an exact gather ratio. The 32 cases were selected after inspecting a previous comparison. No geometric execution, reserved inputs or simulation outcomes enter these numbers.

## Reproduction

Use the [S264 environment](gather-response-results.md#reproduction) with [S262 plans](branch-axis-results.md#reproduction). Keep the private training grid, individual ballots and raw command predictions on the server. When verifying a published result add `--published` to both full commands. Receipt prefixes are `d78cf1a7eb3ccf05` and `d24fc38fa24ca32d` for training, `b20d9dd4c0b15028` and `b5c2d9f27b63726a` for generation, `43228897b1599c71` and `3452441d4d9d8b41` for scoring. Protocol `19d8c3d4`, corrected training, generation and grading `f4b46a65`, independent audit `eea5f81c`. The initial implementation omitted the endpoint swap bit on training examples. All figures here replace the withdrawn run at `5e7cfa9e`. The protocol is unchanged.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_gather_vote.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_local_gather "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.fit_local_gather "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_gather_training "$star" "$paired"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_local_gather "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_local_gather "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_local_gather "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --full
sha256sum "$star/ordered_gather_draw"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_local_gather "$star" "$paired" "$refs" "$(sha256sum "$star/ordered_gather_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_local_gather "$star" "$paired" "$refs" "$(sha256sum "$star/ordered_gather_draw/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_local_gather "$star" "$paired" "$refs" "$(sha256sum "$star/ordered_gather_draw/all/done.json"|cut -d' ' -f1)" --full
sha256sum "$star/ordered_gather_grade"/{first,all}/done.json
```

The following supplementary audit prints only aggregated counts. Full outcomes are indexed by membership in the 32 and the six policies in table order. Named transitions use Median, Prior and Local.

```bash
taskset -c 27 "${cpu[@]}" - "$star" <<'PY'
from collections import Counter
from pathlib import Path
import sys,json
root=Path(sys.argv[1])
policies="median prior grid reverse shift local".split()
full=Counter()
hits=Counter()
sizes=Counter()
for i in range(1,501):
 def get(study):
  return json.loads((root/study/f"case_{i:03d}.json").read_bytes())
 r=get("ordered_gather_grade")
 d=get("ordered_gather_draw")
 bits=tuple(r["results"][k]["full"] for k in policies)
 if len(set(bits))>1:
  full[r["new"],bits]+=1
 for x in zip(*(r["trace"][k] for k in policies),strict=True):
  if x[0]!=x[-1]:
   hits[x[0],x[1],x[-1]]+=1
 for votes in d["votes"].values():
  sizes[tuple(votes[k][0]==votes["prior"][0] for k in ("grid","reverse","shift","local"))]+=1
print(full,hits,sum(sizes.values()),sizes[True,True,True,True],sep="\n")
PY
```
