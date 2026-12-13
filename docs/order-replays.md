# Rereading one sewing graph in different panel orders

Our [contact-order model](contact-proposals.md) trains alternately on the original plan and on a plan starting with two connected panels. A change of serialization can alter its likelihood even when the same edges are sewn in the same direction. We ask whether a candidate that scores well across several orders is a better choice for drawing. The [registration](../reports/daily/2026-12-14.md) fixes the global beam as primary and the images at development ranks 1–112.

## What is held fixed

The two candidate pools, their order, all weights and image features are frozen. [Replay](../scripts/rank_order_replays.py) first checks the original mean event log probability to within 0.0001. It orders distinct inter-panel contacts by panel indices and takes up to four equally spaced positions starting at zero. Each selected pair is moved to the front in both directions, retaining the order of remaining panels. Rewriting all live pointers preserves every directed connection. No-contact plans retain the original. We count repeated orders as sampled in this first test.

Mixed averages the original mean event log probability with the mean of the alternative scores, giving each side half the weight. Alternate uses only those alternatives. Shifted repeats Mixed on the descriptor 56 positions away modulo 112. Lift subtracts that shifted score from Mixed. All retain candidates proposed from the correct image. The shift tests rescoring only. We draw the selected plan in its **original** order.

| Selection | Global exact / 112 | Global gains / losses | Image starts exact / 112 |
|---|---:|---:|---:|
| Mean | 38 | 0 / 0 | 22 |
| Mixed | 29 | 1 / 10 | 23 |
| Alternate | 27 | 1 / 12 | 21 |
| Shifted | 18 | 1 / 21 | 19 |
| Lift | 14 | 3 / 27 | 6 |
| Distinct sequence mass, follow-up | 36 | 0 / 2 | 27 |

[Graph scores](../reports/order_replay_graphs.csv) compare unsigned cyclic sewing graphs. The pools contain an exact candidate for 52 and 41 designs respectively. No alternative reaches the original 38 on the primary pool. We retain Mean.

Averaging log scores penalizes an unlikely serialization. [Order Matters](https://arxiv.org/abs/2106.06189) treats order as latent and its [implementation](https://github.com/tufts-ml/graph-generation-vi/blob/master/train.py) accounts for repeated representations. [Learning-Order](https://arxiv.org/abs/2503.05979) trains a state-dependent ordering policy. Our [follow-up](../scripts/partial_order_mass.py) deduplicates exact action strings within a candidate, sums their sequence probabilities via log-sum-exp, then divides the log mass by action count. This covers only sampled orders and uses no learned order policy. [Counts](../reports/order_replay_mass.csv) show five choices changed on the global pool and two correct graphs lost.

## Does the rule comparison survive selection?

[Drawing](../scripts/draw_order_replays.py) additionally tests the [Backoff lookup](beam-lookups.md) during closure. All three early policies use identical predicted edge vectors. Late policies act only after free closure. The final projection has the same 10 mm L1 limit in each arm. Coordinates can differ before that stage. The [independent scorer](../scripts/verify_order_replays.py) counts seven empty plans and checks correspondence before and after projection.

| Rule | Mean complete | Mean verified | Mixed complete | Mixed verified |
|---|---:|---:|---:|---:|
| Equality late | 43 | 18 | 37 | 16 |
| Learned late | 43 | 23 | 37 | 20 |
| Backoff late | 43 | 23 | 37 | 20 |
| Equality early | 42 | 21 | 37 | 21 |
| Learned early | 42 | 26 | 38 | 25 |
| Backoff early | 43 | 25 | 38 | 26 |

With Mean, early learned rules verify two designs that early Backoff misses and lose one. Both learned-only successes already pass with early equality. Backoff inserts two and five gathers there. On the Backoff-only success both methods predict the same two gather donors with different amounts. All five learned gains over equality are also Backoff successes. With Mixed, the two learned-only cases disappear and the same Backoff-only success remains. These are overlapping samples, with exploratory case analysis. See [drawings](../reports/order_replay_drawings.csv) and [paired changes](../reports/order_replay_moves.csv).

To compare early methods [seam by seam](../reports/order_replay_seams.csv) we require the generated addresses, reference endpoints, reference constraint ID and directed instruction to agree. Under Mean, 1,646 meet this criterion for learned and Backoff. Learned repairs 24 and introduces 10. Another 114 matches drop out and 133 enter. Across all initial matches, the error change from 163 to 145 decomposes into 14 fewer common errors, removal of 27 bad matches and entry of 23 bad matches. With Mixed, 1,629 are shared, with 20 repaired and six introduced. The local advantage holds in both comparisons while the sign of the garment advantage changes.

## Replay

Continue after [the original beam analysis](beam-lookups.md#replay) in a private home folder.

```bash
both scripts/rank_order_replays.py "${args[@]:0:4}" "$W/fit" "$W/blind" "$Q/full" "$Q/orders"
both scripts/grade_order_replays.py "$W/search" "$Q/full" "$Q/rank_grade" "$Q/orders" "$Q/order_grade"
both scripts/draw_order_replays.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Q/full" "$Q/draw" "$Q/orders" "$Q/order_draw"
both scripts/verify_order_replays.py "$PAIR" "$REF" "$Q/order_draw" "$Q/geometry" "$Q/table_grade" "$Q/order_grade" "$Q/order_verify" --workers 4
both scripts/partial_order_mass.py "$Q/full" "$Q/orders" "$W/search" "$Q/order_grade" "$Q/mass"
```

Reproduce the private overlap analysis with only aggregate counts printed.

```bash
PYTHONPATH=scripts python -B - "$Q/order_verify" "$Q/order_draw" <<'PY'
import sys,json,hashlib,collections
from pathlib import Path
from grade_contact_tables import kind,reason
from project_contact_tables import instructions
a,b=map(Path,sys.argv[1:])
def get(d,i):
    manifest=json.loads((d/"all/done.json").read_bytes())
    name=f"case_{i:03d}.json"
    data=(d/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest["files"][name]
    return json.loads(data)
summary=collections.Counter()
for i in range(1,113):
    v=get(a,i)
    r=get(b,i)
    assert v["inputs"][0]==hashlib.sha256((b/f"case_{i:03d}.json").read_bytes()).hexdigest()
    for m,z in v["scores"].items():
        k=r["owners"][m]
        e=r["entries"][k]
        x,y=(z[n]["verified"] for n in ("separate","early"))
        eq=z["equal"]["verified"]
        summary[m,"verified",eq,x,y]+=1
        if not (x or y):
            continue
        trace=v["proofs"][k]
        if x!=y:
            assert reason(z["early" if x else "separate"])=="residual"
            learned,table=[instructions(e["drafts"]["free"]["geometry"],e[c]) for c in ("rules","backoff")]
            same=all(l[:3]==t[:3] for l,t in zip(learned,table,strict=True) if l[0]=="gather" or t[0]=="gather")
            summary[m,"disagree",x,y,same,sum(t[0]=="gather" for t in learned),sum(t[0]=="gather" for t in table),r["owners"]["mixed"]]+=1
        for n in ("separate","early"):
            if z[n]["verified"]:
                ops=trace[n]["correspondence"]["ops"]
                classes={kind(o) for o in ops}
                cat="other" if "other_gather" in classes else "modal" if "modal" in classes else "none"
                summary[m,n,cat,eq]+=1
for k,n in sorted(summary.items()):
    print(*k,n)
PY
```
