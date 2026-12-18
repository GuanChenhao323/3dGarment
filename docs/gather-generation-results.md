# Predicting gather amounts and recovering missing connections

## Numerical prediction on autonomous 8B drawings

The [previous intervention](chord-reach-results.md) showed a numerical bottleneck when complete, independently matched drawings already existed. That result used exact reference values and a 20 mm vertex budget. We [tested a learned alternative](visual-gather-votes.md) with the original 10 mm local solver. Each policy receives the Program model's generated contours, stitch addresses and instructions. It may change only the ratio of an already predicted gather. Unknown types, reversed donor directions and omissions remain errors. All policies retain generation failures.

We indexed 55,096 training gathers from 10,000 programs by directed address, sewing flip and edge counts, relaxing edge counts for scarce addresses. For a training ratio r and a proposed ratio v, a vote is one if |v − r| L ≤ 3r, using the generated receiver length L in mm. Frequency averages these votes. Image estimates their conditional mean by ridge regression on frozen projected image descriptors. A single linear weight vector per query scores all candidate ratios by summing its entries over the training intervals covering each candidate. Rotated assigns images to other training targets within the same address. All three policies retain the emission if support is below ten.

The 8B predictions included 2,288 gathers. Across the three policies, identical programs on the same drawing shared one result. There were 771 new solves. We replayed the pilot's original projections and sealed the numerical predictions before loading validation declarations. The independent grader checked the original mapping, solved curves and remapped correspondence. Joint requires verification, complete instruction accuracy, and compliance with the program reported by the method.

Of the predicted gathers, 1,583 used the full key and 303 used the shorter key. The other 402 retained the emission. Of 675 matched nonmodal reference gathers, 454 had the correct type and donor. An amount alone could not correct the other 221.

| Method | Nonmodal hits / 675 | Complete instructions | T2 | Verified | Joint | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Emitted | 45 | 67 | 108 | 76 | 64 | .671157 | .610480 |
| Frequency | 60 | 67 | 108 | 76 | 63 | .671265 | .607497 |
| Image | 68 | 68 | 108 | 77 | 64 | .671208 | .607865 |
| Rotated | 50 | 66 | 106 | 75 | 63 | .671184 | .606993 |

All whole-design metrics count the 500 attempts, including 32 generation rejections. Image changed 1,744 ratios and gained 54 nonmodal hits while losing 31. In the 37 complete nonmodal drawings the balance was **16 gains and 17 losses**. The net increase of 23 across all drawings therefore came from a net gain of 24 on incomplete drawings. Those cannot verify with the frozen mapping. Relative to Frequency the net increase was only eight across all drawings. The 95% interval for extra nonmodal hits per design versus Emitted was [−.032, .138], versus Frequency [−.037, .070] and versus Rotated [−.025, .108]. We used 10,000 paired resamples of 325 contour groups with seed 1212. See [counts and fidelity](../reports/visual_gather_scores.csv) and [group intervals](../reports/visual_gather_pairs.csv).

Three designs changed verification. All had the right type and direction on all six stitches. The table gives the largest directed residual under the independent reference, in mm. Joint requires the predicted operations to pass their own check as well.

| Development rank | Instructions correct, Emitted → Image | Maximum residual, Emitted → Image | Outcome |
|---|---:|---:|---|
| 77 | 4 → 6 | 27.676 → 1.052 | Gained verification and Joint |
| 153 | 4 → 5 | 7.933 → 1.039 | Gained verification, one instruction still wrong |
| 344 | 6 → 6 | 2.990 → 5.506 | Lost verification and Joint |

Each failed drawing in this table failed one T2 gather check. At rank 344 the maximum error under the predicted operations was 2.99 mm in both drawings. The largest ratio change was only .00849. Both predictions satisfied the instruction metric at the reference receiver, yet the new solution exceeded tolerance under the independent operation. This repeats the [boundary sensitivity](program-number-results.md) previously found for ease. Ranks 77 and 344 belong to the same contour group and their opposite Joint transitions cancel even within that group. The zero aggregate difference does not imply identical outcomes.

The [reference selector](../reports/visual_gather_bounds.csv) could obtain at most 65 Joint successes by picking a complete output for each design. Even choosing among the four predictions separately at each stitch would recover only three complete instruction sets among the 303, up from one. There is no evidence that those mixtures would execute. The [registered decision](../reports/visual_gather_gate.csv) keeps Emitted and redirects work to the generation of complete drawings.

## What prevents correspondence in the other drawings?

![First structural obstruction and panel replacement diagnostics](../paper/gather_radius.svg)

Of the 303 designs with a ratio other than 1.1, neither 8B generation had a complete initial correspondence on 251. This group differs from the [earlier failure set of the smaller planner](cross-generator-results.md). We tested [necessary structural conditions](gather-panel-radius.md) on the two generated drawings of each image, retaining the better of the two independently for each criterion. We ignored isolated panels for this test. A one-to-one match carrying every stitch to a reference stitch must preserve the multigraph on incident panels, including loops and parallel edges. The 500-design replay found no contradiction on any complete match.

| First obstruction across the two 8B proposals | Designs out of 251 |
|---|---:|
| Both rejected | 7 |
| Number of panels participating in stitches | 121 |
| Number of stitches | 77 |
| Multiset of panel degrees | 14 |
| Which panels connect at those degrees | 1 |
| Pass all these tests, but lack complete correspondence | 31 |

Thus 220 designs have no acceptable incident graph in this pair, even if vertex motion were unlimited. An independently trained [Joint image planner](conditional-links.md) produced compatible connections on 85 of these 220, including six of the 39 cases with panel multigraphs absent from training. Across eight drawing schedules using that planner, 23 of the 220 reached complete correspondence but zero verified. This is an upper bound on selecting among already generated drawings. It illustrates the gap between correct panel connections and executable geometry. The [structural counts](../reports/gather_radius_scores.csv) also include all panels, sewing order and exact contour structure.

## What could a small edit achieve?

We allowed a reference-assisted search over all deletions of at most two panels per side, with incident stitches removed. A match must preserve the signed cyclic sewing order on the other panels and at least half of the larger original stitch count. Deleting different numbers on each side permits insertion or removal. The remaining panels can be renamed and their contour starts rotated. This test does not involve movement or actual synthesis of replacement panels.

One stitch insertion, deletion or replacement was sufficient to reach signed sewing order on five of 220. Changing one panel covered 19 and changing up to two covered 56, including all five one-stitch cases. Removing the half-inventory condition raised 56 to 63. The [decision](../reports/gather_radius_gate.csv) narrowly passed the required 55 designs. The two-panel test lets many stitches change at once, so the [comparison](../reports/gather_radius_edits.csv) does not equate effort.

The [follow-up](gather-patch-ports.md) repeated the search with additional restrictions on panels outside the replaced region. A contact is a position previously joined to a removed panel. When unmarked, it becomes available like any other free position. When marked, it must contact a replacement panel again. All cases allow new partners and flips on the crossing stitches.

| Requirements on the remaining panels | Either 8B drawing on 220 | Either 8B drawing on 135 | Joint planner on 135 |
|---|---:|---:|---:|
| Signed sewing order | 56 | 19 | 75 |
| Preserve runs of free edges | 48 | 16 | 53 |
| Preserve all individual edge positions | 28 | 7 | 25 |
| Preserve runs and mark contact positions | 10 | 3 | 14 |
| Preserve all positions and mark contacts | 5 | 2 | 11 |

The 135 exclude cases where Joint already has a compatible graph. Holding every edge position fixed while permitting contact changes retained exactly half of the 56 possibilities. Of these 28 designs, 23 required changing where the replacement contacted surrounding panels. On the common failures, retaining every edge position cost Joint 50 of its 75 opportunities. The [result](../reports/gather_patch_ports.csv) and [decision](../reports/gather_patch_decision.csv) favor testing reassignment of contact positions on 8B outputs. For Joint a method that allows free-edge subdivisions has substantially more room. A reference witness cannot tell which positions to change from the image or whether the resulting shapes can be cut and sewn. None of these interventions changes E1.

## Reproduction

Use the [single-threaded environment and twice function](typed-links-results.md#replay), [validation and drawing paths](paired-contour-results.md#replay), [archived 8B grades](chord-reach-results.md#replay) and [earlier graph comparisons](cross-generator-results.md#replay). The feature directory contains projected quadrant descriptors. We checked that the original paired program files agree by hash with the 8B pairing and that the 500 validation ranks have the same image, design and garment identifiers. All runs use private caches. The [daily log](../reports/daily/2026-12-18.md) records pilot and full archive hashes.

```bash
export CUDA_VISIBLE_DEVICES=""
data="$HOME/sim_outputs/stitch_program_0f9e492/paired"
features="$HOME/sim_outputs/visual_a15c70a/frozen_e127656/project_6eb8869/full/features"
twice scripts/visual_gather_votes.py "$data" "$features" "$val" "$draw" "$star"
twice scripts/grade_visual_gather_votes.py "$val" "$refs" "$draw" "$lookup" "$star"
twice scripts/gather_panel_radius.py "$data" "$val" "$refs" "$star"
twice scripts/gather_patch_ports.py "$data" "$val" "$refs" "$star"
```

On sealed archives check the nine summary tables without new solves and regenerate the figure.

```bash
nice -n19 "$py" -B scripts/grade_visual_gather_votes.py "$val" "$refs" "$draw" "$lookup" "$star" --published
nice -n19 "$py" -B scripts/gather_panel_radius.py "$data" "$val" "$refs" "$star" --published
nice -n19 "$py" -B scripts/gather_patch_ports.py "$data" "$val" "$refs" "$star" --published
"$py" -B scripts/plot_gather_radius.py
```

To inspect the three changed verification outcomes using their saved coordinates, run the following on the server.

```bash
vg="$star/visual_gather"
nice -n19 "$py" -B - "$val" "$refs" "$vg" "$draw" <<'PY'
import sys,json
from pathlib import Path
from select_by_draft import predictions
from paired_controls import references
from score_stitch_program import parse_output,reference,checked,matched_ops
from score_rule_recovery import expected,score
from solve_local_seam_graph import residual
from sewable.eval.sewability import intent_transfer
val,refs,vg,draw=map(Path,sys.argv[1:])
data,texts=predictions(val)
cases=[data["cases"][i-1] for i in (77,153,344)]
rt=references(cases,"val",refs)
for c in cases:
 i=c["rank"]
 n=f"case_{i:03d}.json"
 ref=reference(rt[c["garment_id"]])
 text=texts["program"][i-1]
 p,ops,_=parse_output(text,"program")
 grade,info=intent_transfer(p,*ref)
 v=json.load(open(vg/n))
 d=json.load(open(draw/n))["drawings"]["program"]["variants"]
 for tag,z in [("emitted",d[d["emitted"].get("owner","emitted")]),("image",v["solutions"][v["owners"]["image"]])]:
  q=p.copy()
  for k,m in q.panels.items():
   m.vertices[:]=z["vertices"][k]
   m.sync_edges()
  result,_,_=checked(q,grade)
  fail=[item["check"] for item in result["items"] if item["level"]=="T2" and item["status"]=="fail"]
  acc=score(expected(*ref),json.loads(text)["stitches"],z["operations"],info["per_stitch"])["all"]
  print(i,tag,"type,side,three,matched",*[acc[k] for k in ('kind','side','three','match')],"T2 failures",fail,"maximum mm (own, independent)",*[round(max(residual(q,x) for x in lst),5) for lst in (z["operations"],matched_ops(grade))])
PY
```
