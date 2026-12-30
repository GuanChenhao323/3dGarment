# S317–318. Equal scores and different sewing orders

[Score check](ordinal-preference.md) · [Selection rule](ordinal-ties.md) · [Lost matches](../reports/ordinal_preference.csv) · [Selected plans](../reports/ordinal_ties.csv) · [Paired transitions](../reports/ordinal_tie_pairs.csv)

Keep the panel masks and original named sewing pairs from Height. For each bundle, collect every option that maps to the required ranks under these masks, with the original flip and operand order. If the set is nonempty for every bundle, the best possible score for that exact named structure is the sum of the per-key maxima. Each compatible choice consumes the same ports. This argument leaves the predicted commands free to change. We recomputed the candidate costs from the frozen image model and reconstructed both the compressed and expanded outputs.

Of 500 original layouts, 496 had such a representative. On 490 the original source choices themselves were available. All lost signed or exact matches had representatives. At tolerance 1e-5, the differences broke down as follows.

| Metric lost relative to Height | Lost | Tied, same picks | Tied, other picks | Strict preference for alternative | Strict, same panel set and pair multiplicities |
|---|---:|---:|---:|---:|---:|
| Rank signed |50|14|15|21|13|
| Rank exact |52|11|7|34|30|
| Split signed |19|0|0|19|11|
| Split exact |40|0|0|40|36|

In 42 of the 50 Rank signed losses the panel set and link multiplicities remained unchanged. The lost information frequently concerns the order and orientation of links on the panels. The score check concerns one named representative and does not prove that every correct match scores worse.

## A selection rule with no grade input

S318 chooses between two actual image predictions. Rank repeats the source logits, so both decoders use the same sum of local maxima to define their regret. The Tied policy keeps Height's complete original plan for equal regrets and Rank otherwise. Best also retains Height if it has strictly lower regret. Split uses a different scale and is excluded. Choices were sealed before loading grades. This was designed after inspecting the losses.

Tied used Height on 230 designs and Best on 232. Both gave 287 signed orders, 157 exact contours and 109 complete programs under signed matching. Relative to Rank, Tied recovered 14 signed and 11 exact matches without a loss. Relative to Height, Tied lost 36 signed orders and gained three exact contours while losing 41. Neither policy changed the three signed successes on the 42 compared with Rank. The 25-recovery threshold was missed. The original absolute baseline remains stronger.

## Reproduction

Use [S315](ordinal-cover-results.md#reproduction) and [S316](boundary-program-order-results.md#reproduction). The score replay and the two-output choices are independent. Only the final stage joins the choices to grades. Run the first three commands within each iteration on a fresh archive. The fourth verifies existing results.

```bash
for stage in replay choose grade; do
  case $stage in
    replay) cmd=(experiments.structure.ordinal_preference "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features") ;;
    choose) cmd=(experiments.structure.ordinal_ties "$star") ;;
    grade) cmd=(experiments.structure.ordinal_ties "$star" --archive "$(sha256sum "$star/ordinal_ties/all/done.json" |cut -d' ' -f1)") ;;
  esac
  "${cpu[@]}" -m "${cmd[@]}"
  "${cpu[@]}" -m "${cmd[@]}" --published
  "${cpu[@]}" -m "${cmd[@]}" --full
  "${cpu[@]}" -m "${cmd[@]}" --full --published
done
"${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_ordinal_preference*.py tests/test_ordinal_ties*.py
```

## Checking which ties were recovered

The following comparison checks the record digests, case numbers and source links across the independently generated S317 and S318 results. The same-source ties account for all 14 recoveries. For the other 15 ties, the original choices could express the original drawing, but a different source choice was needed to reach the winning score for it. Directly comparing the two outputs misses this distinction. The 21 strict preferences also kept Rank.

```bash
taskset -c 27 "${cpu[@]}" - "$star" <<'PY'
from pathlib import Path
import sys
from collections import Counter
from experiments.structure import ordinal_ties as a
from predict_stitch_program import digest
root=Path(sys.argv[1])
studies={"ordinal_preference_v3":"7d6fde097a85d479f342b9f21f8a17ad936a33102d410eb854386bbcb431575b",a.STUDY:"35771bdcf868497b3a034cb2d1ca9c7b3708f8619a85875de9dc863e1c355a41"}
old=a.store.old
arc={k:old.bind(root/k,v) for k,v in studies.items()}
z=Counter()
for i in range(1,501):
 r,t=[old.checked(root/k,v,i) for k,v in arc.items()]
 assert all(r["input"][k]==t["input"][k] for k in a.SOURCES)
 q=r["policies"]["rank"]
 if q["oriented"]:z[q["reason"],t["choice"]["tied"],r["own_source"]]+=1
print(z)
PY
```

Use the score audit at 0a051dde or later with the same script hash. Earlier working copies used a reserved field for the policy or a Boolean flag. The corrected audit has pilot `8b35bc6ea7d3` and full receipt `7d6fde097a85`. The independent choices and grades have full receipts `35771bdcf868` and `c7c9370b1006`. All public counts were reproduced after the metadata correction.
