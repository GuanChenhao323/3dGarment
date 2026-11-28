"""Small validation pilot. All arms use the same geometry and GT non-seam constraints."""
import json
import sys
from itertools import islice
from pathlib import Path
from collections import Counter
from sewable.check import check_pattern
from sewable.gen.schema import text_to_pattern, schema_violations
from sewable.solver import SolverConfig, solve, accepted

SEAM = {"seam_equal", "ease", "gather"}
root = Path.home()/"sim_outputs"
dest = Path(sys.argv[1])
names = ["reference", "oracle", "rule", "model"]
inputs = {}
for arm, path in [("model",root/"gen_v1_val/pert/raw.jsonl"),("rule",root/"gen_v2_val/v1_intent_diagnostic/rule_pert.jsonl")]:
    with path.open() as stream:
        inputs[arm] = {row["id"]: row["text"] for row in map(json.loads,stream)}
config = SolverConfig(max_move_mm=5.0, move_budget="fail")
with (root/"sft/freeze_pert/sft.val.jsonl").open() as stream, (dest/"attempts.jsonl").open("x",buffering=1) as output:
    for record in map(json.loads,islice(stream,12)):
        target = json.loads(record["messages"][-1]["content"][0]["text"])
        geo = record["geometry_text"]
        rid = record["id"]
        pattern, oracle, probs = text_to_pattern(json.dumps(target),geometry_text=geo)
        assert not schema_violations(probs), (rid,probs)
        for arm in names:
            result = {"id":rid,"arm":arm}
            try:
                candidate = pattern.copy()
                if arm != "reference":
                    graph = oracle
                    if arm in inputs:
                        prediction = json.loads(inputs[arm][rid])
                        text = dict(target)
                        text["constraints"] = [c for c in target["constraints"] if c[0] not in SEAM] + [c for c in prediction["constraints"] if c[0] in SEAM]
                        _,graph,problems = text_to_pattern(json.dumps(text),geometry_text=geo)
                        if schema_violations(problems):
                            raise ValueError(str(schema_violations(problems)))
                    attempt = solve(candidate,graph,config)
                    result.update(solver_accepted=bool(accepted(attempt)),reason=attempt.reason,max_move_mm=max(attempt.moved_mm.values(),default=0))
                    candidate = attempt.pattern
                chk = check_pattern(candidate,oracle).to_json()
                result["t1"] = chk["summary"]["T1"]
                result["t2"] = chk["summary"]["T2"]
                result["seams"] = [{k:item[k] for k in ("check","status","ids","value","threshold","unit")} for item in chk["items"] if item["level"]=="T2" and item["check"] in ("gather_ratio","ease_ratio","seam_length")]
            except Exception as exc:
                result["error"] = type(exc).__name__+": "+str(exc)
            print(json.dumps(result,default=str),file=output)
        print(rid,flush=True)
