# Can search recover the missing sewing structures?

We froze the projected image features, prefix decoder and [independent coordinate and ratio readouts](receiver.md). We reused 500 development images with one trained seed. Of these, 389 have an exact structural match in the training set and 111 do not. The latter group measures novelty relative to the training sample. Whether these designs exceed a component library is unknown. The 2,000 formal test inputs remain sealed.

## Search and selection

The prefix residual predicts actions using the number of completed panels and stitch openings. Each branch carries these counters with its recurrent state through pruning. Width one reproduced every archived greedy completion and both rejections. Width eight retains the highest cumulative log probabilities under the grammar mask, using original full-vocabulary scores. A completed path keeps its score until displaced. Unfinished paths at the 320-action limit are discarded.

We chose one complete path per image by cumulative score (sum) or by score per action (mean) in the same beam. Neither sees the reference. The last two rows query the reference separately for each metric. They can use different paths for different columns. Each denominator is 500, including failures.

| Choice | Valid | Stitch count | Panel and stitch counts | Oriented sewn order | Collapsed | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Greedy prefix | 498 | 281 | 279 | 263 | 260 | 166 |
| Sum | 498 | 274 | 274 | 260 | 257 | 172 |
| Mean | 498 | 289 | 288 | 271 | 268 | 178 |
| Any in beam | 498 | 387 | 382 | 348 | 346 | 270 |
| Any in beam or greedy | 499 | 388 | 382 | 348 | 346 | 270 |

Oriented order ignores free edges and preserves stitch orientation. Collapsing merges consecutive free edges. Exact comparison preserves their subdivision. There were 3,965 completions. Counting distinct values within each input and summing gave 1,478 panel and stitch count combinations, 1,954 oriented orders and 3,240 exact graphs. The beam retained the greedy sequence for 442 inputs.

| Training support | Inputs | Greedy exact | Sum exact | Mean exact | Any exact | Any oriented | Any correct counts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seen graph | 389 | 165 | 171 | 175 | 265 | 321 | 337 |
| Unseen graph | 111 | 1 | 1 | 3 | 5 | 27 | 45 |

The 111 unseen cases produced 858 completions. Greedy, sum and mean recovered the oriented order 10, 10 and 14 times. Of 62 inputs with a previously unseen oriented sewing order, mean recovered both counts on four, the order on one and the exact graph on one. The corresponding candidate ceilings were 12, three and two. On 14 inputs with new simple panel adjacency no candidate recovered both counts. See [counts](../reports/prefix_beam_500.csv) and [paired differences](../reports/prefix_beam_paired_500.csv).

## Do structural gains lead to verified drawings?

Sum changed 145 greedy outputs and mean changed 143. We checked replay of the archived independent decoder, reused identical actions and evaluated changed drawings with the same 10 mm motion budget, independent assignment, cutting and rematching. Only the two blind choices enter this comparison with greedy. The table uses predicted ratios. Complete refers to initial stitch correspondence. Violations count matched seams outside tolerance after solving. The number of matched seams also varies across rows.

| Choice | Exact | Complete | T2 | Verified | Exact and verified | Violations / matched | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 166 | 167 | 158 | 102 | 70 | 1317 / 8947 | .720220 | .705931 |
| Sum | 172 | 171 | 164 | 106 | 73 | 1206 / 9098 | .712520 | .718217 |
| Mean | 178 | 175 | 165 | 105 | 72 | 1279 / 9300 | .723245 | .726117 |

Mean gained 19 exact graphs and lost seven versus greedy, a 2.4 percentage point increase (95% paired design bootstrap interval 0.4 to 4.4). Of the gains, 12 were complete and four verified. Of the losses, two had been complete and two verified. Across all designs, mean gained 11 complete correspondences and lost three, gained seven T2 successes and lost none, and gained five verified designs and lost two. The verification difference was 0.6 points (−0.4 to 1.6). Stitch F1 changed by +0.02019 (0.01024 to 0.03031) and IoU by +0.00302 (−0.00225 to 0.00810).

Sum gained six verified designs and lost two, a difference of 0.8 points (−0.2 to 2.0). IoU declined by 0.00770 (change interval −0.01336 to −0.00233). All three selections verified four of 111 unseen designs. None of these verified designs had the exact reference topology. Repeated use of this split makes the intervals exploratory. See [drawing scores](../reports/prefix_beam_vertex_500.csv) and [paired differences](../reports/prefix_beam_vertex_paired_500.csv).

### Changing the instruction on a fixed drawing

| Choice | Verified with equality | Fixed 1.10 | Predicted ratio | Complete with nonmodal gather | Verified nonmodal, fixed / predicted |
|---|---:|---:|---:|---:|---:|
| Greedy | 79 | 102 | 102 | 57 | 0 / 0 |
| Sum | 82 | 105 | 106 | 58 | 0 / 1 |
| Mean | 82 | 105 | 105 | 62 | 0 / 0 |

Fixed and predicted ratios use identical predicted roles. In a post hoc review of the single discordant sum case, all six seams matched. The model assigned both nonmodal donors correctly. Their reference residuals were 22.16 and 7.30 mm initially, 12.83 and 27.88 mm under 1.10, and 2.17 and 1.14 mm with predicted ratios. Matched violations fell from three under 1.10 to zero. F1 stayed at 1 and IoU changed from .912719 to .911051. The reference graph occurred in training. The generated graph matched after collapsing free runs and differed in exact subdivision. This illustrates one mechanism for a gain and leaves generalization unresolved.

## Does count diversity fix recall?

At each step we considered the top 32 expansions under the same scores and mask. We preferred up to two per combination of completed panels, total stitch openings and live stitches, filling any remaining slots by score. Both searches retained eight states. This matches beam width but the quota incurs extra filtering work. Disabling the quota reproduced every original candidate on the first eight inputs.

The quota produced 3,964 completions. Distinct count pairs increased from 1,478 to 2,655. Any correct counts increased from 382 to 392 while any exact graph fell from 270 to 235. Mean selection fell from 178 to 175 exact. Pooling the two searches reached 273 exact graphs with reference access.

| Unseen graphs only | Count pairs | Orders | Graphs | Any correct counts | Any oriented | Any exact |
|---|---:|---:|---:|---:|---:|---:|
| Original | 382 | 553 | 781 | 45 | 27 | 5 |
| Quota | 602 | 716 | 816 | 44 | 25 | 4 |

Pooling reached five exact hits on unseen graphs and three oriented and two exact hits on the new-order group. We stopped before drawing the quota candidates. See [quota scores](../reports/prefix_quota_500.csv) and [paired differences](../reports/prefix_quota_paired_500.csv).

We retain mean as a structural comparison alongside greedy. Neither selection establishes a reliable improvement in whole-design verification. Even perfect reranking would miss 106 of the 111 unseen graphs in the pooled search. The next experiment should change how the decoder proposes and closes stitches, measuring order recovery before any geometric projection.

## Reproduction

Start from the projected paths and arrays in [the transfer study](reachable-vertex.md) and the completed [receiver run](receiver.md). Use a fresh private output directory. Only scoring and the final inspection require design references. The first pass uses eight images.

```bash
Rcv="$Q/receiver"
P="$Q/prefix_beam"
base=("${args[@]:0:4}" "$Q/full/counts" "$Q/full/decode/blind")
for flag in --first ""; do
  "${py[@]}" scripts/beam_prefix.py "${base[@]}" "$P/draw" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/score_prefix_beam.py "$PAIR" "$REF" "$P/draw" "$P/topology" $flag
  "${py[@]}" scripts/draw_prefix_beam.py "${args[@]}" "$Rcv/full/fit" "$P/draw" "$Rcv/full/draw" "$P/vertices" $flag
  "${py[@]}" scripts/diverse_prefix.py "${base[@]}" "$P/draw" "$P/quota" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_prefix_beam.py "$PAIR" "$REF" "$P/vertices" "$P/topology" "$Rcv/full/grade" "$P/grade" $flag
  "${py[@]}" scripts/score_diverse_prefix.py "$PAIR" "$REF" "$P/draw" "$P/topology" "$P/quota" "$P/quota_score" $flag
done
```

Inspect the complete correspondence strata and discordant decisions locally on the server.

```bash
PYTHONPATH="scripts:src:${PYTHONPATH:-}" "${py[@]}" - "$Rcv/full/grade" "$P/vertices" "$P/grade" "$P/topology" <<'PY'
from pathlib import Path
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from direct_gather_mode import family
from collections import Counter
import sys
old,pred_dir,grades=map(Path,sys.argv[1:4])
gf,pf,sf=[sealed(f,"all") for f in [old,pred_dir,grades]]
groups=Counter()
for i in range(1,501):
    b=checked(old,gf,i)
    d=checked(pred_dir,pf,i)
    r=checked(grades,sf,i)
    assert b['input']==d['old'] and r['input']==pf[f"case_{i:03d}.json"]
    for m in ("prefix","sum","mean"):
        key=d["use"].get(m,m)
        proof=b["proof"]["independent"] if key=="prefix" else r["proof"][key]
        scores=r["scores"][m]
        if not scores["raw"]["complete"]:continue
        ops=proof["initial"]["ops"]
        label=family(ops)
        groups[m,label,"n"]+=1
        for k in ("equal","program_fixed","independent"):
            groups[m,label,k]+=scores[k]["verified"]
        if scores["independent"]["verified"]!=scores["program_fixed"]["verified"]:
            from compare_visible_repairs import pair
            from sewable.gen.stitch_program import expand,compact
            from score_stitch_program import parse_output
            from free_boundary_lengths import restore
            from solve_local_seam_graph import residual
            t=d["entries"][key]
            obj=t["drawing"]["geometry"]
            p=parse_output(compact(obj),"geometry")[0]
            pred={pair(*o[1:3]):o for o in expand(obj,t["rules"]["independent"])}
            print("collapsed",checked(Path(sys.argv[4]),sealed(Path(sys.argv[4]),"all"),i)[m]["collapsed"],"exact",r['exact'][m],"total",len(ops),"gathers predicted",sum(o[0]=='gather' for o in pred.values()))
            print("metrics",[(k,scores[k]["iou_ppm"],scores[k]["f1_ppm"],scores[k]["over"],scores[k]["verified"]) for k in ("equal","program_fixed","independent")])
            for op in ops:
                if op[0]=="gather":
                    q=pred[pair(*op[1:3])]
                    print("predicted",q[0],tuple(q[1])==tuple(op[1]),"is_nonmode",round(op[3],5)!=1.1,"difference",round(abs(op[3]-q[3]),4) if len(q)>3 else None)
                    print([round(residual(z,op),3) for z in [p]+[restore(p,**t["solutions"][k]["step"]) for k in ("equal","program_fixed","independent")]])
for m in ("prefix","sum","mean"):
    for label in ("ordinary","modal","other"):
        print(m,label,*(groups[m,label,k] for k in ("n","equal","program_fixed","independent")))
PY
```

## Follow-up

The [panel count experiments](panel-counts.md) bound what can be recovered by rewiring existing edges, then generate panel budgets and isolate the effect of supplying positions, opening attributes and closure pointers.
