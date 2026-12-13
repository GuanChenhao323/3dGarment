# Does the drawing model need exposure to generated topology?

These experiments separate two points of failure. A topology decoder can fail to propose the right stitching graph. Even when generated seams admit a complete correspondence, geometric errors may exceed the solver budget. We reuse the [paired image and relation models](completed-pairs.md), the [bounded candidate diagnostic](selective-ease.md) and the same 500 development images. The reserved cohort remains sealed.

## Supervision under a changed graph

[SewFusion](https://arxiv.org/html/2609.23548v1) trains geometry with generated topology after a teacher-forced warm-up. Here a rule points to specific edges, so changing connectivity can invalidate its address. Our adaptation asks whether replacing only verifiable panel contexts improves the simpler [Free vector head](panel-vectors.md). It does not update the topology or relation networks, replay a geometry flow, or assume a correspondence between arbitrary panels at the same index.

For each training image the frozen Plain decoder generates a greedy path with width one. Encode each panel as an ordered word of free edges, openings with their two stored bits and closures without their relative pointer number. Find a longest common subsequence of panel words. At every dynamic programming tie, intersect the sets of panel matches across all optimal predecessors. Thus only pairs shared by **every** maximal-length alignment survive. For each such panel, check every stitch against the map, including opposite panel, local edge index and flip. A failed check excludes the entire panel. This establishes a local structural correspondence under the serialization, which can still confuse visually different panels. It is conservative about changed cyclic origins and disconnected ambiguities.

For retained panels recompute the entire frozen context on the generated sequence, including incoming and outgoing peer features, curve types and controls. Replace these inputs together on the original training row. Keep its true geometry and edge length targets. The Free head processes rows locally, balances and integrates one complete ring at a time, and has no cross-stitch projection in training. A seam with just one retained side still has two independent length targets. Incompatible and absent predictions leave the corresponding training inputs unchanged. This experiment cannot teach the head to draw an entirely new unmatched panel.

The [training audit](../reports/context_training.csv) covers 10,000 training images. Of 9,918 completed greedy sequences, 2,526 already matched exactly. Another 3,098 designs supplied 13,782 replacement panels out of 109,440, covering 70,408 vertices. We replayed the original training schedule and matched all four epoch-average losses exactly for the first six epochs. For epochs 7–18 we applied the same stored replacement set, keeping 301,662 seams per epoch, the minibatch sequence and optimizer unchanged. The 128-design pilot used one warm-up and one replacement epoch. Greedy training differs from the width-eight mean-score selection at evaluation. Exposure adds an offline training-time decoding pass.

### Autonomous evaluation

Recreate the original Plain drawings and check exact equality with the archive before substituting learned weights. Free uses independent lengths before the final solve. Late uses the archived independent gather predictions during closure and the final solve. Both approximate ease by equality. Their equal-projection controls change only the final solve, so Late with that control has already used predicted gathers in closure. See [scores](../reports/exposed_geometry.csv) and [paired effects](../reports/exposed_geometry_pairs.csv). Intervals use 10,000 paired bootstrap draws over designs. They do not account for model seeds or repeated development comparisons.

| Training | Closure | Complete | Independent T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Free | 180 | 127 | 84 | 59 | .704307 | .713623 |
| Exposed | Free | 182 | 127 | 83 | 59 | .704209 | .716395 |
| Original | Late | 181 | 171 | 110 | 77 | .701093 | .712193 |
| Exposed | Late | 181 | 170 | 109 | 76 | .701056 | .711697 |

Both paired verification contrasts gained zero and lost one of 500. Free stitch F1 increased by 0.002772, with a 95% interval from −0.001871 to 0.007376. Late dropped eight residual violations from the total, while its matched seam count also dropped by 16. These are different correspondences. We retain the original head. Neither Late run verified any of the 303 designs with nonmodal gathers.

We separately redrew all 163 stitch-count-compatible paths on 93 unseen nonmodal inputs. All other paths are ineligible for complete correspondence by definition. [Eight paths across five designs](../reports/exposed_candidates.csv) had complete correspondence after exposure, versus nine over five previously. [Seven paths retained correspondence, one gained and two lost it](../reports/exposed_candidate_changes.csv). Even with transferred declarations none of the eight satisfied the hard 3 mm constraints within 10 mm under the current fixed sewn directions. No reranking of these lists can produce a verified pass using these drawings and the measured policies.

## Increasing the influence of the image on seam count

A complete generated stream has exactly one opening per stitch. We therefore test intervening before beam pruning on the relative probability of opening a seam, keeping action preferences within each group intact. This inference-only experiment follows the general idea of [autoregressive guidance](https://arxiv.org/abs/2306.17806). The reference branch receives the average embedding of the 10,000 training images. This is a heuristic reference, without unconditional training or marginalization over images.

The two recurrent states read the same generated prefix and undergo the same beam reindexing. Call their logits a and b. For a logit vector z let D(z) be logsumexp over opening symbols minus logsumexp over all other vocabulary entries. Before the original legal-action mask, add 0.5 × (D(a) − D(b)) to every opening logit. Compare this Open policy with the original logits, sharpening to 1.5a and changing all logits to 1.5a − 0.5b. All policies use the frozen Detached action decoder, width eight and mean path log probability. The second recurrent pass adds inference cost.

| Policy | Selected exact / 500 | Any exact / 500 | Valid / 93 | Selected correct count / 93 | Selected oriented / 93 | Selected exact / 93 | Any correct count / 93 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 183 | 269 | 83 | 10 | 2 | 0 | 29 |
| Sharp | 179 | 266 | 87 | 8 | 2 | 0 | 33 |
| All | 147 | 220 | 77 | 14 | 9 | 1 | 32 |
| Open | 154 | 243 | 77 | 17 | 10 | 2 | 29 |

[Structural counts](../reports/guided_structure.csv), [paired comparisons](../reports/guided_structure_pairs.csv) and [new coverage](../reports/guided_coverage.csv) retain all failures. In the 93-design subset, Open gained 12 correct stitch counts and lost five (paired p = 0.143). Its eight additional oriented successes were all on inputs for which Plain already had an oriented candidate. Plain also already had an exact candidate on both newly selected exact designs. Across all 500, Open gained nine and lost 38 exact selections, a difference of −5.8 percentage points (95% interval −8.4 to −3.2). We retain Plain.

We evaluated the selected Open path on every hard input with the original and exposed Late heads. The [93-image grading](../reports/guided_late.csv) uses the frozen independent predicted roles and amounts at closure and projection. It keeps the 16 uncompleted generations. Both heads had two complete matches, two independent T2 passes with partial matches and zero verified designs. The plain baseline had no complete match. An additional [error audit](../reports/guided_issues.csv) separates the 39 designs whose oriented order occurred during training from 54 with a novel oriented order. The gain from 2 to 10 oriented matches occurred entirely in the former. Neither decoder recovered the oriented order on any of the latter.

In the same two completely matched designs, each head left 16 joins above the independent directed tolerance. All 16 passed their individually predicted rules. Ten reference gathers became equality, four had the correct gather side but an incompatible executed amount, and two ease instructions were treated as gathers. These are two observations at garment level. The counts for the two heads overlap and must not be pooled. We separately substituted gather roles and amounts **before** closure and in the downstream solve. Amount replaces the ratio only on existing correct donor assignments. Role corrects the gather and donor indicators, retaining any predicted ratio and assigning 1.10 to missing gathers. Both supplies the reference gather indicators, directions and ratios. All other joins still use equality, including reference ease. Rules were mapped on the original complete transfer, then each new drawing was independently rematched. The 10 mm budget applies after each closure, so these interventions change the starting geometry.

| Privileged intervention | Residual failures / 58 joins | Verified / 2 eligible | Exact and verified |
|---|---:|---:|---:|
| Original | 16 | 0 | 0 |
| Amount | 12 | 0 | 0 |
| Role | 14 | 0 | 0 |
| Both | 0 | 2 | 1 |

Both heads gave the [same intervention counts](../reports/guided_interventions.csv). This locates a correctable failure on two matched designs. It does not establish autonomous success or say how to handle the remaining 91 inputs. The next model should explicitly test whether it can infer the long side and ratio together from generated context. Structural learning remains necessary for novel sewing orders.

## Reproduction

Use the shell variables from [completed pairs](completed-pairs.md#reproduction) and [selective ease](selective-ease.md#reproduction). Use the personal home directory, CPU execution with single-threaded math libraries, and the same Python environment. Set VSMALL and RSMALL to the two-epoch vector and receiver pilot directories from the earlier studies. H/full contains the original full vector weights. Paths below are private. The tables in this repository are aggregate statistics.

```bash
set -e
export TMPDIR="$HOME/cache"
mkdir -p "$TMPDIR"
B="$C/context"
mkdir -p "$B"
X="$B/exposed"
Y="$B/weights"
for part in small full; do
  opt=()
  r="$Rcv/full/fit"
  v="$H/full"
  if test "$part" = small; then opt=(--small); r="$RSMALL"; v="$VSMALL"; fi
  "${py[@]}" scripts/expose_panel_context.py "${base[@]}" "$X/$part" "${opt[@]}"
  "${py[@]}" scripts/train_exposed_vectors.py "${args[@]}" "$r" "$v" "$X/$part" "$Y/$part" "${opt[@]}"
done
ctx=("${args[@]}" "$Rcv/full/fit" "$H/full" "$Y/full")
for flag in --first ""; do
  "${py[@]}" scripts/draw_exposed_vectors.py "${ctx[@]}" "$P" "$H/draw" "$B/draw" --workers 3 $flag
  "${py[@]}" scripts/guide_openings.py "${base[@]}" "$A/full/fit" "$C/full" "$P" "$B/guided" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_exposed_vectors.py "$PAIR" "$REF" "$S" "$B/draw" "$H/grade" "$B/grade" --workers 3 $flag
  "${py[@]}" scripts/score_guided_openings.py "$PAIR" "$REF" "$B/guided" "$S" "$H/grade" "$B/structure" $flag
  "${py[@]}" scripts/audit_exposed_paths.py "${ctx[@]}" "$P" "$C/unseen" "$PAIR" "$REF" "$B/audit" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/evaluate_open_guidance.py "${ctx[@]}" "$B/guided" "$B/structure" "$PAIR" "$REF" "$B/late" --workers 2 $flag
done
"${py[@]}" scripts/audit_context_results.py "$X/full" "$Y/full" "$H/full" "$B/guided" "$B/structure" "$B/draw" "$B/grade" "$C/unseen" "$B/audit" "$B/late" "$B/check"
"${py[@]}" scripts/trace_open_failures.py "$B/structure" "$B/late" "$B/trace"
"${py[@]}" scripts/intervene_open_gathers.py "${ctx[@]}" "$B/guided" "$B/late" "$PAIR" "$REF" "$B/intervention"
python -B -m pytest -q -p no:cacheprovider tests/test_expose_context.py tests/test_guide_openings.py tests/test_context_tables.py
```
