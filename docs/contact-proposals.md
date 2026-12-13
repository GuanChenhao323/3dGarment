# Can predicted panel contacts guide free-form generation?

In the [boundary experiment](panel-boundaries.md), a reference can match two generated panels even when there is no seam between them. Here every proposed start includes at least one specific seam. We test whether an image can select a useful contact, whether the decoder can complete it and whether the resulting drawing verifies against program-derived rules.

## A contact is an addressed pair of panels

For each pair of distinct panels joined by any number of seams, start each oriented cycle at a shared seam. Try all shared seams and both panel orders. For each order, serialize the two cycles using free edges, openings, exact live pointers on closure and a panel separator. Keep the lexicographically smallest sequence after dropping direction and flip on openings. The final token distinguishes the end of a two-panel design from the start of a longer one. The key retains subdivisions, self-joins, all connections between the two panels and open endpoints leading to later panels. It does not specify who will close the remaining endpoints.

Each of 10,000 training designs votes at most once for a key. There are 4,802 distinct keys and 125,352 design–key occurrences. For each key we retain the most frequent directed training prefix using original edge starts, breaking ties lexicographically. The initialization is a lookup from training. Free continuation can produce a new complete graph. We make no claim of generating a previously unseen contact at initialization.

The image model maps the frozen pooled descriptor through a 256-unit hidden layer, layer normalization and SiLU to independent logits. We initialize output biases with smoothed training frequencies and minimize binary cross-entropy for 18 epochs. A second network trains on a fixed permutation of the same image rows with identical initialization and label order. Other controls use label frequency or votes from 32 nearest standardized training descriptors by Euclidean distance. Score ties use training support then key order. The outputs and hashes are sealed before scoring. We independently replay every available training witness against its target.

## Local results

We use the first 112 internal development cases and 112 external renders, the latter repeated after background filtering. Each design contributes at most one hit per distinct type. Unlike a stitch count, this gives no extra credit for the second instance of a mirrored contact. There are 1,271 design–type occurrences internally, 1,263 available in training. Of 768 external occurrences, only 320 are available. Counting all panel-pair instances reproduces the [independent inventory](external-search.md) at 1,660 of 1,668 and 400 of 992.

| Top eight | Internal types | Internal designs with a hit | External types | Filtered external types |
|---|---:|---:|---:|---:|
| Frequency | 168 | 56 | 0 | 0 |
| Nearest 32 | 450 | 108 | 0 | 0 |
| Image | 532 | 109 | 16 | 16 |
| Shuffled training images | 115 | 52 | 0 | 0 |

The apparent external advantage is confined to 16 waistband skirts. All 111 nonidentity cyclic shifts of the image predictions still produce 16 hits, including all 96 shifts between different series. The internal shifts instead give 37 to 87 hits versus 532 when paired. These rotations are a sensitivity check, not independent trials. External top-64 frequency proposals give 48 hits against 33 for the original images. We cannot attribute the external top-eight result to recognizing individual garments. [Counts](../reports/contact_proposals.csv), [paired changes](../reports/contact_proposal_moves.csv) and [rotation controls](../reports/contact_continuation_shifts.csv).

## Completing the design

We use the contact-order action model from the [paired order study](external-search.md). Each of eight proposals starts one greedy continuation, capped at 320 actions including the prefix. Each forced event must pass the actual mask and its log probability counts toward selection. Equal starts are evaluated once per design. We record failures. The prior beam uses the same network with eight competing search slots. The two schedules allocate those slots differently. We use mean action log probability as the main selection. Priority chooses the first completed start. Overlap ranks a completed design by set F1 against the eight proposed types.

| Internal development | Completed designs | Exact graph in pool | Exact mean-score choice | Mean local set F1 |
|---|---:|---:|---:|---:|
| Global beam | 105 | 52 | 38 | .519913 |
| Frequency starts | 111 | 7 | 7 | .276446 |
| Nearest starts | 110 | 38 | 20 | .400574 |
| Image starts | 111 | 41 | 22 | .422565 |
| Shuffled starts | 111 | 9 | 7 | .193803 |

Exact here compares unsigned cyclic graph structure, with no coordinates or seam flips. Of 532 correct internal image proposals, 489 complete. On original external inputs, only four of the 16 correct starts complete. Seven designs have a correct panel count somewhere in the image pool, one has the correct stitch count and none has an exact graph. No external method selects an exact graph. Local type overlap ignores multiplicity. A complete design can even contain the right local type elsewhere when its seed was wrong. [Candidate pools](../reports/contact_continuation_pools.csv), [selected designs](../reports/contact_continuation_scores.csv) and [paired results](../reports/contact_continuation_moves.csv).

## Reranking the same designs

As an exploratory check we keep every candidate fixed. For a candidate contact set S and image probabilities p over training keys, the score is twice the probability mass on S divided by the sum of |S| and the total predicted mass. Unknown types remain in the denominator. We break ties by the original mean action score. Unavailable candidates still count as failures. The nearest-neighbor and frequency controls use empirical rates, while the two networks use sigmoid probabilities.

Within the image-start pool on internal images, exact unsigned matches increase from 22 to 30 (10 gains and two losses). Nearest-neighbor rescoring gives 29. The global beam remains at 38 with seven gains and seven losses, although its mean contact-set F1 rises from .519913 to .549335. For the 18 internal designs whose unsigned graphs are absent in training, neither pool ever contains the exact graph. The 94 others account for every exact match. The gains are selection effects on familiar structures. The following solver comparison uses the original mean-score choices, fixed before reranking. [Fixed-pool scores](../reports/contact_set_ranks.csv).

## Independent geometry and sewing checks

![Image displacement test and verified drawings](../paper/contact_transfer.svg)

On the same 112 internal images only, we draw the selected action streams using the frozen vector and Separate relation heads. We first reproduce the original eight control drawings. The internal scoring script reads the independent program declarations only after the drawing stage. It counts all missing, rejected and failed cases. The direct models may change the order in which the geometry head sees a garment. That change is part of their downstream performance.

- Post applies an equality projection to a free closure. Fixed applies predicted rules to the same coordinates. The panel and seam correspondences for directed residuals are fixed before projection. This is the comparison that isolates the projection rule.
- Equal and Separate apply their rules during closure as well as during terminal projection. Their starting coordinates and hence matches can differ. The maximum vertex L1 displacement limit of 10 mm applies to the terminal projection from each respective closure.
- Verified requires complete reference correspondence, directed residuals within 3 mm, cut checks, independent T2 and stable correspondence on rematching. The exact-verified subcount also checks the graph with flip bits, unlike the earlier unsigned structural diagnostic. Final contour IoU averages over target panels with missing targets scored zero. Stitch F1 uses the rematched edge pairs. These development results do not constitute the formal T2 test.

| Search | Valid | Post → Fixed verified | Over 3 mm on the same matches | Equal → Separate verified | Separate IoU | Separate stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Global beam | 105 | 18 → 23 | 329 → 278 of 1,810 | 21 → 26 | .674837 | .680155 |
| Nearest starts | 110 | 11 → 14 | 315 → 305 of 1,522 | 14 → 17 | .662167 | .555866 |
| Image starts | 111 | 14 → 17 | 339 → 309 of 1,524 | 18 → 21 | .664088 | .548880 |

In the global beam comparison, Fixed repairs 77 errors relative to Post and introduces 26. The repairs and new errors break down as 42 and 18 on equality, 3 and 1 on ease and 32 and 7 on gathering. These changes compare two projected outputs. The table columns named fixed and harmed instead compare each projection with its own raw closure. The signed imbalance in errors need not agree with garment-level verification. In particular Separate has 145 residual failures across 1,779 global-beam matches, versus 143 across 1,763 for Equal, even as verification improves.

Every verified gain in these six comparisons comes from the same five distinct designs in the union. Within each search, the same designs gain under both projection timings. All five have familiar unsigned graphs and exact signed structures on the successful branch. No verified design is lost by changing the projection rule within any of the three searches. The largest paired contrast has only five discordant designs and a two-sided exact sign probability of .0625 before any allowance for multiple comparisons. Do not count repeated views of the same five gains as independent evidence. [Geometry scores](../reports/contact_geometry.csv) and [paired changes](../reports/contact_geometry_moves.csv).

The direct contact strategy improves proposal termination while reducing verified designs and fidelity compared with global search. Keep global search for the primary comparison. The internal rule result warrants a matched control for memorized contact-specific rules on exactly the same geometry. The external image representation still fails the displacement control. Increasing search width alone has no demonstrated remedy for this failure.

## Replay

Use the [paired order archives](external-search.md#replay), including the shell function both, the original paired validation references REF and the [frozen vector and relation paths](external-fronts.md#replay). Set Q to a fresh directory under the server home. No individual samples, candidate sequences or learned weights leave the server. The first fit uses 128 samples for two epochs. Prediction and structural grading pilot on 8 internal and 7 per external arm. Geometry pilots use 8 internal cases. The single reader supplies cached examples to at most four CPU graders. We compared all eight pilot records and both pilot tables with the serial implementation before the full run.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
common=("${args[@]:0:4}")
both scripts/fit_contact_images.py "${common[@]}" "$Q/fit"
both scripts/propose_contact_images.py "${common[@]}" "$Q/fit" "$W/blind" "$Q/proposals"
both scripts/grade_contact_images.py "$Q/fit" "$W/search" "$Q/proposals" "$Q/grade"
both scripts/continue_contact_images.py "${common[@]}" "$W/fit" "$Q/fit" "$W/blind" "$Q/proposals" "$Q/full"
both scripts/score_contact_continuations.py "$Q/fit" "$W/search" "$Q/proposals" "$Q/full" "$Q/eval"
both scripts/draw_contact_continuations.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$P" "$F/draw" "$Q/full" "$Q/draw"
both scripts/grade_contact_geometry.py "$PAIR" "$REF" "$Q/full" "$Q/draw" "$Q/geometry" --workers 4
both scripts/rank_contact_sets.py "${common[@]}" "$Q/fit" "$Q/proposals" "$Q/full" "$Q/rank"
both scripts/grade_contact_sets.py "${args[1]}" "$W/search" "$Q/full" "$Q/rank" "$Q/rank_grade"
python -B scripts/plot_contact_transfer.py
python -B -m pytest -q -p no:cacheprovider tests/test_contact_image_tables.py tests/test_contact_geometry_tables.py
```

The following paired audit checks the identity of the gains across searches and restores both terminal solutions before comparing individual reference residuals. It only reads the local generated archives.

```bash
PYTHONPATH="$PWD/scripts:$PWD" "${py[@]}" - "$Q/geometry" "$Q/rank_grade" "$Q/draw" <<'PY'
from pathlib import Path
import sys,json,hashlib
a,b,d=map(Path,sys.argv[1:])
def checked(root,name):
    path=root/name
    proof=json.loads((root/"all/done.json").read_bytes())
    body=path.read_bytes()
    assert hashlib.sha256(body).hexdigest()==proof["files"][name]
    return json.loads(body)
data={}
for i in range(1,113):
    g=checked(a,f"case_{i:03d}.json")
    t=checked(b,f"internal_{i:03d}.json")
    assert i==g["rank"]==t["rank"]
    data[i]=(g["scores"],t["group"])
gains={}
for method in ("beam","nearest","image"):
    for trt,ctrl in (("fixed","post"),("separate","equal")):
        def passed(k,metric):
            return {i for i,(s,group) in data.items() if s[method][k][metric]}
        add=passed(trt,"verified")-passed(ctrl,"verified")
        gains[method,trt]=add
        print(method,trt,len(add),len(add&passed(trt,"exact_verified")),
            sum(data[i][1]=="unseen" for i in add),
            len(passed(ctrl,"verified")-passed(trt,"verified")))
    print("same",len(gains[method,"fixed"]&gains[method,"separate"]))
for k in ("fixed","separate"):
    print(k,"union",len(set.union(*(gains[m,k] for m in ("beam","image","nearest")))))
from collections import Counter
from free_boundary_lengths import restore
from score_stitch_program import parse_output
from solve_local_seam_graph import residual
from sewable.gen.stitch_program import compact
counts=Counter()
for i in range(1,113):
    f=f"case_{i:03d}.json"
    g=checked(a,f)
    raw=checked(d,f)
    assert g["input"]==hashlib.sha256((d/f).read_bytes()).hexdigest()
    for m,scores in g["scores"].items():
        if not scores["post"]["valid"]:
            assert not scores["fixed"]["valid"]
            continue
        owner=raw["owners"][m]
        entry=raw["entries"][owner]
        p=parse_output(compact(entry["drafts"]["free"]["geometry"]),"geometry")[0]
        ops=g["proofs"][owner]["free"]["correspondence"]["ops"]
        bad={}
        for k in ("post","fixed"):
            q=restore(p,**entry["steps"][k]["step"])
            bad[k]={j for j,op in enumerate(ops) if residual(q,op)>3}
            assert len(bad[k])==scores[k]["over"] and len(ops)==scores[k]["matched"]
        for j,op in enumerate(ops):
            state=("wrong" if j in bad["fixed"] else "repaired") if j in bad["post"] else ("new" if j in bad["fixed"] else "clean")
            counts[m,op[0],state]+=1
for (m,op,state),n in sorted(counts.items()):
    print(m,op,state,n)
PY
```
