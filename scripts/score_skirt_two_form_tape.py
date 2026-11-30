"""Compare one tape reading with a paired change or two absolute readings on the same cut."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_selective_skirt_measurement import choose_lower
from test_skirt_form_references import clean


def run(a):
    registered = read(a.form_refs/"protocol.json")
    if (registered["targets"] != digest(a.targets/"protocol.json") or
            registered["library"] != digest(a.library/"protocol.json")):
        raise ValueError("Different target or candidate arms across forms")
    rows = []
    for row in read(a.form_refs/"summary.json")["rows"]:
        sid = row["id"].split("__")[-1]
        truth, repeat = row["truth"], str(row["repeat"])
        trace = read(a.targets/sid/"trace.json")
        obs = next(r for r in trace["observations"] if r["truth"]==truth and str(r["repeat"])==repeat)
        full = read(a.library/sid/"scores.json")["candidates"]
        arm_names = ("keep","undo")
        choices = {"original":None,"diagnostic":None,"change":None,"two_absolute":None}
        if obs.get("hem_mm") is not None and row["observed_mm"] is not None and all(full.values()) and None not in row["refs_mm"].values():
            x,y = (10*round(v/10) for v in (obs["hem_mm"],row["observed_mm"]))
            residuals = {arm:(x-full[arm]["length_mm"],y-row["refs_mm"][arm]) for arm in arm_names}
            for method, error in (("original",lambda x,y:abs(x)), ("diagnostic",lambda x,y:abs(y)),
                                  ("change",lambda x,y:abs(y-x)), ("two_absolute",lambda x,y:abs(x)+abs(y))):
                choices[method] = choose_lower({arm:error(*r) for arm,r in residuals.items()})
        if choices["diagnostic"] != row["choices"]["0"]:
            raise ValueError("Diagnostic reading disagrees with its original score")
        single_ok = {k:v==truth and obs["supplied_joint"] for k,v in choices.items()}
        original_clean = clean(read(a.targets/sid/truth/repeat/"result.json").get("drape",{})) and all(
            clean(read(a.library/sid/arm/"result.json").get("drape",{})) for arm in arm_names)
        on_form = read(a.form_study/str(registered["percent"])/sid/truth/repeat/"result.json")
        new_clean = clean(on_form.get("drape",{})) and all(row["clean_refs"].values())
        strict = {k:single_ok[k] and (new_clean if k=="diagnostic" else original_clean if k=="original" else new_clean and original_clean)
                  for k in choices}
        rows.append({"id":row["id"],"truth":truth,"repeat":repeat,"choices":choices,"joint":single_ok,"strict":strict})
    save(a.out,{"source":digest(Path(__file__)),"form_refs":digest(a.form_refs/"summary.json"),"rows":rows,
                "counts":{grade:{k:sum(r[grade][k] for r in rows) for k in rows[0][grade]} for grade in ("joint","strict")}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("targets","library","form-refs","form-study","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
