# Can the image predict how many panels and stitches to draw?

The [gather substitution study](measured-distribution.md#privileged-joint-projection) left 355 valid drawings without complete correspondence. This study first checks which of those drawings could support a one-to-one assignment. It then changes the generator to test whether advance estimates of both counts help. All results are exploratory on the same 500 development designs.

## Which drawings could be reassigned?

The [structural audit](../reports/incomplete_structure_500.csv) keeps the original four failures, 355 incomplete drawings and 141 complete drawings. Of the 141, 66 verified after supplying privileged gather declarations. Complete correspondence uses geometric assignment of panels and then edges, followed by unordered stitch pairs. It does not require cyclic order or flip agreement. Seven of the 141, including one of the 66, fail both oriented tests below.

| First applicable test among incomplete drawings | Designs |
|---|---:|
| Unequal stitch counts and unequal panel counts | 216 |
| Unequal stitch counts, equal panel counts, different simple panel graphs | 29 |
| Unequal stitch counts, equal panel counts, isomorphic simple panel graphs | 19 |
| Equal stitch counts, incompatible multigraphs on participating panels | 11 |
| Compatible multigraphs only | 2 |
| Oriented match with original boundaries | 37 |
| Oriented match only after merging consecutive unstitched edges | 41 |
| Total | 355 |

The first three rows include 174 drawings with too few stitches and 90 with too many. In the CSV, `missing` and `extra` refer to stitches. The suffix `panels` indicates unequal panel counts in either direction. Simple graphs drop loops and multiplicities and include isolated panels. Multigraphs keep loops and multiplicities and exclude isolated panels. A one-to-one reassignment preserving panel incidence is impossible for the first 275 drawings. Among 104 incomplete drawings on unseen topologies, 90 differ in stitch count and five more fail the multigraph test.

An oriented match preserves cyclic successor, stitch partner and flip. We first test the full edge sequence. Where that fails we allow consecutive free edges to count as one run, including across the boundary origin. This leaves all coordinates unchanged. For the 78 aligned cases we enumerate compatible component maps under the applicable test. We minimize the sum of symmetric Chamfer distances over sewn edges, sampled at 16 parameter values relative to their panel centroids, then transfer the reference declarations.

Three questions give different numbers.

* **Does any admissible mapping work?** Under the 10 mm whole-curve L1 motion budget and 3 mm seam tolerance, 54 drawings fail even individual length intervals for every mapping. Three more fail the joint constraints. For 21 there is a feasible solution, and all 21 minimum-radius witnesses pass the cut checks. Sewn chords keep their direction, and unstitched straight edges can turn. This bound applies only to these mappings and degrees of freedom. All eight aligned, incomplete drawings on unseen structures fail individual intervals.
* **Can geometry select such a mapping?** The minimum-cost assignment gives 20 feasible cases. Fourteen of the 78 cases had multiple component choices.
* **Did the existing projections already pass under those addresses?** Across 1,820 readdressed stitches, the original drawings, equality projection and program median projection have 1,343, 470 and 454 violations. Respectively 1, 20 and 20 drawings pass all transferred length and cut checks. Equal totals need not denote identical drawings.

All three require reference structure. No diagnostic passes are added to the original score.

## Count intervention

Use the same frozen image generator and greedy legal mask for all arms. Train two residual next-event heads from the same zero final layer initialization, example orders and optimizer schedule for 18 epochs on 10,000 training designs. Each sees the 96-dimensional forward state and two counters. Only tokens strictly before the current action contribute. Closing a stitch leaves the cumulative number of openings unchanged.

| Arm | Inputs to the counters |
|---|---|
| plain | Original model without a residual head |
| prefix | Panel separators and stitch openings so far |
| forecast | Predicted totals minus counts so far |
| shifted | Same remaining-count head with predicted totals rolled by one design, wrapping around |
| true_counts | Same head supplied with the two reference totals after sealing all blind generations |

The remaining-count head learns from training totals. At inference each negative remainder saturates at zero. The counters steer logits and never force a token. The original 320-action limit remains. The image classifier uses two cross-entropies on the number of panel separators (panels minus one) and stitch openings. Its two marginal modes may give a combination absent from training. Forecasting requires additional training and parameters beyond the matched residual heads. The shifted control has exactly the same prediction cost and distribution of input count pairs as the forecast arm.

The zero-residual decoder must reproduce the original action logs for all 500 images. Before the diagnostic runs, the blind manifest binds paths, counts and drawings for all three additional blind arms. We score plan accuracy separately from output accuracy. The `plan_*` columns apply only where `guided=1`. The `both` column checks both counts on generated drawings. The `collapsed` score includes exact matches. Failures contribute zero to complete correspondence, IoU and F1. The unseen subset consists of 111 designs whose reference topologies were absent from the training inventory. It does not establish coverage outside the source component library.

## Reproduction

Use the environment, Bash arrays and private study paths defined in [the measured supervision study](measured-distribution.md#reproduction). Finish the privileged projection first. Run from the repository root with new output folders inside the home directory. Keep drawings, checkpoints and per-design records private.

```bash
set -e
dest="$j/counts"
for flag in --first ""; do
  "${py[@]}" scripts/audit_incomplete_structure.py "$PAIR" "$REF" "${inputs[@]}" "$j/privileged" "$dest/audit" $flag
done
for part in pilot full; do
  flag=""
  if [[ "$part" == pilot ]]; then flag=--small; fi
  "${py[@]}" scripts/train_remaining_counts.py "${base[@]}" "$dest/fit/$part" $flag
  args=("${base[@]}" "$d/plain_pred" "$dest/fit/$part" "$dest/decode/$part")
  "${py[@]}" scripts/predict_remaining_counts.py "${args[@]}"
  "${py[@]}" scripts/predict_remaining_counts.py "${args[@]}" --reference "$PAIR" "$REF"
  "${py[@]}" scripts/score_remaining_counts.py "$PAIR" "$REF" "$d/plain_pred" "$d/plain_score" "$dest/decode/$part" "$dest/score/$part" $flag
done
```

The pilot trains the added modules for two epochs on the first 128 examples and scores eight designs. It reuses the full frozen model. The paired tables use 10,000 bootstrap resamples of designs and two-sided sign tests on untied outcomes. Intervals are descriptive and unadjusted for multiple comparisons. The 2,000-input test remains untouched.

## What changed on the 500 development inputs?

The [aggregate scores](../reports/remaining_counts_500.csv) separate agreement on both output counts, exact directed topology, topology after collapsing free runs, and complete geometric correspondence. All four original failures reached the action limit. Every additional arm produced 500 valid drawings.

| Arm | Both counts | Exact | Collapsed | Complete | IoU | Stitch F1 | Complete on unseen / 111 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 225 | 129 | 212 | 141 | 0.6743 | 0.6631 | 5 |
| Prefix | 247 | 133 | 230 | 142 | 0.6944 | 0.6811 | 4 |
| Forecast | 235 | 132 | 218 | 146 | 0.6831 | 0.6500 | 1 |
| Shifted | 156 | 83 | 146 | 103 | 0.5995 | 0.5218 | 2 |
| Reference counts, diagnostic | 346 | 183 | 301 | 184 | 0.7032 | 0.7085 | 6 |

Each residual head has 17,569 trainable parameters. The image classifier adds 227,538. It predicts both counts correctly for 203 designs, including only eight on unseen topologies. In the [paired comparisons](../reports/remaining_counts_paired_500.csv) the forecast gains 20 complete drawings over the prefix control and loses 16. The net gain of 0.8 percentage points has a 95% design bootstrap interval of −1.6 to +3.2. IoU falls by 0.0113 (−0.0191 to −0.0034) and F1 by 0.0312 (−0.0478 to −0.0147). The forecast beats shifted counts by 8.6 percentage points on complete correspondence. Misaligned guidance can damage a drawing.

Supplying reference counts instead of forecasts gains 40 complete drawings and loses two. Relative to the prefix control this diagnostic gains 46 and loses four. Even with correct counts, 154 drawings do not realize both totals. Only six of 111 unseen designs achieve complete correspondence. This limits the case for improving the classifier alone.

### Did the decoder follow the plan?

This exploratory breakdown conditions on realized outputs. It describes where the failures occur and cannot be used to select a method at inference.

| Plan correct | Output follows plan | Output counts correct | Designs | Complete with prefix | Complete with forecast | Complete with reference counts |
|---|---|---|---:|---:|---:|---:|
| No | No | No | 183 | 9 | 0 | 23 |
| No | No | Yes | 40 | 9 | 14 | 13 |
| No | Yes | No | 74 | 4 | 0 | 16 |
| Yes | No | No | 8 | 0 | 0 | 0 |
| Yes | Yes | Yes | 195 | 120 | 132 | 132 |

The forecast yields 132 complete drawings on the 203 correct plans compared with 120 for the prefix control. On the 297 incorrect plans the corresponding counts are 14 and 22. All 14 forecast successes there depend on departing from the incorrect plan. Hard enforcement would prevent those recoveries. We retain the prefix model as a control and do not advance forecast guidance to projection. A subsequent test should isolate how much pair structure can be inferred when counts agree, especially on unseen topologies.

To reproduce the breakdown after scoring, use the same shell and private output directory.

```bash
python -B - "$dest/decode/full" "$dest/score/full" <<'PY'
import hashlib, json, sys
from pathlib import Path
decode, score = map(Path, sys.argv[1:])
def read(p):
    return json.loads(p.read_bytes())
def check(p, expected):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
seal = read(score/"done.json")
check(score/"protocol.json", seal["source"])
check(decode/"diagnostic/done.json", read(score/"protocol.json")["diagnostic"])
check(decode/"diagnostic/protocol.json", read(decode/"diagnostic/done.json")["source"])
check(decode/"blind/done.json", read(decode/"diagnostic/protocol.json")["blind"])
root = decode/"blind/forecast"
check(root/"sealed.json", read(decode/"blind/done.json")["files"]["forecast"])
for name in ("draw.json", "counts.json"):
    check(root/name, read(root/"sealed.json")["files"][name])
plans, draws = (read(root/k) for k in ("counts.json", "draw.json"))
assert len(plans) == len(draws) == 500
groups = {}
for i, (plan, draw) in enumerate(zip(plans, draws, strict=True), 1):
    name = f"case_{i:03d}.json"
    check(score/name, seal["files"][name])
    r = read(score/name)
    assert r["rank"] == draw["rank"] == i and draw["status"] == "ok"
    g = draw["geometry"]
    follows = plan == [len(g["panels"]) - 1, len(g["stitches"])]
    f = r["forecast"]
    key = (f["plan_both"], int(follows), f["both"])
    groups.setdefault(key, []).append(r)
for k, rows in sorted(groups.items()):
    print(*k, len(rows), *(sum(x[m]["complete"] for x in rows)
                           for m in ("prefix", "forecast", "true_counts")))
PY
```

The [ordered sewing audit](stitch-vertex.md) separates incidence, direction and subdivision errors at equal counts. It motivates testing geometric information from the opposite panel at each vertex.
