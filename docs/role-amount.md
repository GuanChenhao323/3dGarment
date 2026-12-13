# Does the model know which side to gather, or how much?

On [the first 112 designs](order-replays.md), a learned reader and a training lookup disagreed on exactly three verified garments when both affected initial closure. The learned reader avoided false gathers on two. The lookup supplied different amounts on the same two donor edges of the third. This motivated an exchange of roles and amounts on **development ranks 113–500**. These ranks were excluded from that contact-order analysis but have informed other development experiments. The separate 2,000-input comparison remains reserved.

## Frozen comparison

The [07:26 registration](../reports/daily/2026-12-14.md) specifies the hybrid as a candidate only if it beats both parent policies in verified garments. The [blind generator](../scripts/draw_role_amount.py) exactly replays the first eight archived searches, early drawings and solutions, then generates from 388 image descriptors using width-eight search and mean action log probability. The frozen model produces free panel boundaries and stitch pointers. Of the 388 images, 17 have no completed plan and remain in every overall denominator.

Every policy sees the same selected plan, initial coordinates and predicted edge vectors. The role is equality or a gather on a specified donor. These policies have no separate ease prediction. An independent checker still uses the reference ease bounds.

| Early policy | Source of type and side | Amount when both select the same donor | Otherwise |
|---|---|---|---|
| Equality | All equal | — | — |
| Learned | Learned | Learned | Learned |
| Lookup | [Backoff](action-lookup.md) | Lookup | Lookup |
| Hybrid | Learned | Lookup | Learned |
| Reverse | Lookup | Learned | Lookup |

An early instruction enters initial panel closure and final projection. When two methods issue identical instructions, they share the drawing and solution. The late controls project the identical free-closure drawing with equality, learned or lookup rules. All use a final L1 motion limit of 10 mm per vertex. The limit applies after closure. The initial geometry can change across early policies.

The [grader](../scripts/grade_role_amount.py) fixes a correspondence before final projection for each drawing. It uses program declarations at matched stitches to score directed errors over 3 mm. It then rematches for final panel IoU and stitch F1. Verified requires complete nonempty initial correspondence, no directed failures, no cut failures, a stable match meeting the directed tests after projection, and a T2 pass. [Common-seam changes](../reports/role_amount_seams.csv) require the same generated and reference endpoints, reference constraint ID and directed requirement. We also count any matches entering or leaving that comparison.

The [stage check](../scripts/score_unprojected_roles.py) compares the first coordinate readout, free closure and all five rule-conditioned closures before the final projection. The [join](../scripts/join_role_stages.py) independently reconciles the initial counts and fidelity against the grader. In this development protocol T2 allows warnings, requires a matched seam and checks that every generated stitch was evaluated. SPR additionally requires no T1 failure. Missing reference matches use the existing equality fallback. Neither T2 nor SPR requires complete correspondence. The proposal specifies a paired T2 comparison between two matched generators on 2,000 inputs. These shared-plan policy interventions cannot substitute for it.

The [rule audit](../scripts/audit_role_amount.py) holds initial free-closure correspondence fixed. At each matched reference gather let D be the reference donor length, R the receiver length, t the true ratio and p a proposed ratio. Where both methods identify the correct donor, the primary amount discrepancy is D |1/p − 1/t| mm. Holding the receiver fixed instead gives [the earlier measure](rule-recovery.md) R |p/t − 1| mm. Both quantities measure differences in the amount requested. Actual solved edges may have other lengths. False gathers on equality and ease, missed gathers and reversed direction are separate outcomes.

In all tables the seen/unseen split is by the unsigned cyclic target graph in the 10,000 training designs. An unseen graph does not imply a design outside the component library. Reference groups are no gather, all gathers at 1.1 within 0.000001, and at least one other ratio. The swapped group contains designs with at least one predicted amount change, including unmatched stitches. These different partitions overlap.

## Results

The hybrid failed its retention criterion. It verified 73 garments, losing two and gaining none against Learned. Relative to Lookup it gained one and lost two. Reverse verified 76. Its one-garment net advantage over Learned came from two wins and one loss. We keep the original policies for the next comparison. These estimates have substantial paired uncertainty.

![Paired verification rates and uncertainty on the 388 development images](../paper/role_amount.svg)

| Policy | Complete | T2 | T2 with complete match | Verified | Verified with exact graph | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equality late | 122 | 78 | 46 | 42 | 23 | .6673 | .6779 |
| Learned late | 122 | 94 | 63 | 59 | 39 | .6688 | .6724 |
| Lookup late | 122 | 96 | 63 | 59 | 40 | .6677 | .6703 |
| Equality early | 122 | 188 | 63 | 61 | 34 | .6528 | .6650 |
| Learned early | 120 | 126 | 77 | 75 | 50 | .6648 | .6713 |
| Lookup early | 117 | 138 | 75 | 74 | 50 | .6590 | .6641 |
| Hybrid | 116 | 123 | 74 | 73 | 50 | .6640 | .6665 |
| Reverse | 120 | 140 | 77 | 76 | 50 | .6596 | .6703 |

All metrics include rejections. The exact graph comparison includes seam flip and boundary subdivisions. [Scores](../reports/role_amount_scores.csv), [paired differences](../reports/role_amount_moves.csv) and [intervals](../reports/role_amount_intervals.csv).

Early Learned gains 20 verified designs and loses six relative to early Equality, a difference of 3.61 percentage points with a paired bootstrap interval of 1.03 to 6.19. The difference versus early Lookup is 0.26 points with an interval of −0.77 to 1.29. Relative to Lookup, Learned raises mean IoU by .005815 and F1 by .007188. On the 5,529 common seam addresses it repairs 99 violations and introduces 42. The change in initial matching also removes 137 failing matches and adds 156. These effects together reduce violations from 717 to 679.

### Why the T2 ranking reverses

Early Equality wins on aggregate T2 by 62 garments. Holding the subset of inputs fixed where both methods reach complete correspondence, Learned wins by 14. The two statements address different populations. The following decomposition is descriptive because correspondence itself depends on the method. We keep the full denominator and the planned primary endpoint.

| Initial match in Learned and Equality | Inputs | Learned T2 | Equality T2 | Learned gains / losses |
|---|---:|---:|---:|---:|
| Complete in both | 117 | 77 | 63 | 21 / 7 |
| Complete in neither | 263 | 49 | 124 | 5 / 80 |
| Complete only in Learned | 3 | 0 | 1 | 0 / 1 |
| Complete only in Equality | 5 | 0 | 0 | 0 / 0 |

A T2 pass on an incomplete drawing cannot certify that every required joint exists. The checker evaluates transferred requirements where correspondence exists and defaults to equality at uncovered generated seams. Missing target seams impose no extra requirement there. This protocol can favor a drawing that omits or changes a difficult seam. This breakdown alone does not isolate how many wins the fallback causes.

### Recovering the instruction

Across [predicted pairs](../reports/role_amount_plans.csv), the two readers agreed on the donor and exchanged amounts at 964 stitches in 218 designs. This does not establish that those donors were correct. The [independent free-closure audit](../reports/role_amount_roles.csv) finds 664 matched non-1.1 gathers. Learned recovers 471 donor sides and Lookup 254. Both recover the same 217 correctly. Among those 217, Learned exceeds 3 mm on 183 and Lookup on 197. Holding the receiver fixed yields the same totals. Mean errors with donor length fixed are 24.4 and 32.7 mm respectively. Both recover all 90 matched 1.1 gathers within tolerance. The learned reader falsely calls 42 of 5,103 equal seams and 88 of 463 ease seams gathers. The lookup makes 87 and 57 such errors.

For the 238 targets with a non-1.1 gather, early Learned and Reverse verify two and neither is an exact graph recovery. The other three early policies verify zero. All four early policies with gather instructions each verify 18 designs among 30 targets with only 1.1 gathers. Of 76 target graphs unseen in training, just one is recovered exactly and verified. This is weak evidence for extrapolation beyond familiar structures.

The exchange criterion uses exact stored floating-point values. As a precision check, requiring a difference above 0.000001 leaves 868 seams in 177 garments, and above 0.01 leaves 818 in 175. The original swapped group includes negligible changes. All outcome comparisons use the frozen unfiltered decisions.

### Where the change occurs

| Stage | T2 | SPR | Verified |
|---|---:|---:|---:|
| First coordinate readout | 5 | 5 | 4 |
| Free closure | 0 | 0 | 0 |
| Free closure then learned projection | 94 | 92 | 59 |
| Equality closure | 169 | 154 | 58 |
| Equality closure then projection | 188 | 165 | 61 |
| Learned closure | 124 | 121 | 73 |
| Learned closure then projection | 126 | 123 | 75 |

The learned arm gains two verified designs and loses none in the final projection after rule-conditioned closure. Its 16 additional verified garments compared with late projection alone cannot all be attributed to learned constraints. Moving equality earlier also gains 19 verified garments. See the [stage totals](../reports/role_amount_stages.csv) and [transitions](../reports/role_amount_stage_moves.csv).

We drop the proposed ratio swap. The useful signal is the learned donor prediction on matched nonmodal gathers. To test whether it can translate into reliable drawings, the next comparison should intervene on correct amounts at those same addresses and preserve the original correspondence when reporting gains. The incomplete plans and held-out structure failures require their own accounting.

## Replay

From the development session in [order replays](order-replays.md#replay) use an empty private directory Z under the home directory. The helper runs the short pilot first, then reuses its outputs for the remaining ranks. Only the parent process opens the private training and verification caches.

```bash
both scripts/draw_role_amount.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$W/fit" "$Q/full" "$Q/order_draw" "$Z/draw" --workers 3
both scripts/grade_role_amount.py "${args[1]}" "$PAIR" "$REF" "$Z/draw" "$Z/graded" --workers 4
both scripts/score_unprojected_roles.py "$PAIR" "$REF" "$Z/draw" "$Z/before" --workers 2
both scripts/audit_role_amount.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$Z/audit"
both scripts/join_role_stages.py "$Z/before" "$Z/graded" "$Z/stages"
for file in plans scores moves seams; do cmp "$Z/graded/all/$file.csv" "reports/role_amount_$file.csv"; done
for file in roles intervals; do cmp "$Z/audit/all/$file.csv" "reports/role_amount_$file.csv"; done
for file in stages stage_moves; do cmp "$Z/stages/all/$file.csv" "reports/role_amount_$file.csv"; done
python -B -m pytest -q -p no:cacheprovider tests/test_role_amount_tables.py
python -B scripts/plot_role_amount.py
```

The public files contain aggregate counts only. IoU, F1 and paired effects are in millionths, Chamfer and mean amount errors in micrometers. The interval table uses design-level paired percentile resampling with seed 1212 and 10,000 resamples. The p column reports descriptive two-sided sign tests on discordant designs. For binary outcomes this is the exact conditional McNemar calculation. We make no confirmatory inference across these exploratory contrasts.

The following checks reproduce the secondary joint-match breakdown and the floating-point sensitivity from private records. No individual design is printed.

```bash
python -B - "$Z/graded" <<'PY'
import hashlib,json,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1])
manifest=json.loads((p/"all/done.json").read_bytes())
counts=Counter()
for i in range(113,501):
    name=f"case_{i:03d}.json"
    data=(p/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest["files"][name]
    r=json.loads(data)
    assert r["rank"]==i
    s=r["scores"]
    for a,b in (("learned","equal"),("learned","table"),("fixed","post")):
        q=(s[a]["complete"],s[b]["complete"])
        k=(a,b,q)
        counts[k,"n"]+=1
        for v in ("t2","verified"):
            counts[k,v,"gain"]+=int(s[a][v]>s[b][v])
            counts[k,v,"loss"]+=int(s[b][v]>s[a][v])
            counts[k,v,"a"]+=s[a][v]
            counts[k,v,"b"]+=s[b][v]
for k in sorted({item[0] for item in counts}):
    print(k,counts[k,"n"],*[tuple(counts[k,v,t] for t in ("a","b","gain","loss")) for v in ("t2","verified")])
PY
python -B - "$Z/draw" <<'PY'
import hashlib,json,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1])
manifest=json.loads((p/"all/done.json").read_bytes())
counts=Counter()
for i in range(113,501):
    name=f"case_{i:03d}.json"
    data=(p/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest["files"][name]
    r=json.loads(data)["entry"]
    if r["status"]!="ok":
        continue
    u=r["rules"]
    changes=[abs(a[2]-b[2]) for a,b in zip(u["learned"],u["table"],strict=True) if a and b and a[:2]==b[:2]]
    for eps in [0,1e-6,0.01]:
        counts[eps,"designs"]+=int(any(x>eps for x in changes))
        counts[eps,"seams"]+=sum(x>eps for x in changes)
print(counts)
PY
```
