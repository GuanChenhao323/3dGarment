"""Leave-one-fabric-out fullness retrieval from physical projected-area measurements.

Tsuji, Itoh and Katoh (1981), Table 1 and Figure 4, DOI 10.11428/jhej1951.32.463.
The data are the measurements of the five fabrics plotted in Figure 4.
"""

import json
from fractions import Fraction
from math import log
from statistics import mean


# Fabric, areal mass (g/100 cm²), rigidity (g cm²/cm), footprint as % of the
# circle having the flat hem perimeter at 2x, 3x and 4x waist gathering.
MEASUREMENTS = (
    ("A1", 1.02, .01045, (66.0, 33.2, 19.3)),
    ("A2", 1.76, .02755, (58.5, 30.2, 16.1)),
    ("A5", 1.37, .04350, (73.1, 51.6, 32.6)),
    ("A6", 2.17, .06250, (78.0, 39.5, 21.4)),
    ("A8", 1.74, .11800, (91.0, 50.6, 32.9)),
)
# Printed footprint divided by its measured value at 2x. These ratios and the
# percentage-of-circle figures above were rounded separately in the publication.
ANCHORS = {"A1":(1.13,1.17), "A2":(1.16,1.10), "A5":(1.59,1.78),
           "A6":(1.14,1.10), "A8":(1.25,1.44)}


def evaluate():
    area = {}
    fabric = {}
    for name, mass, rigidity, percent in MEASUREMENTS:
        # Remove the common positive factor 62²/(400 pi) from areas in cm².
        area[name] = {g: g*g*Fraction(str(p)) for g,p in zip((2,3,4),percent)}
        fabric[name] = log((rigidity/mass)**(1/3))
    rows = []
    for name, measured in area.items():
        others = [n for n in area if n!=name]
        neighbor = min(others,key=lambda n:abs(fabric[n]-fabric[name]))
        for g in (3,4):
            choices, certain = {}, {}
            for rule, donors, calibrated in (("pooled",others,False), ("anchor",others,True),
                                            ("material",[neighbor],False), ("material_anchor",[neighbor],True)):
                observed = Fraction(str(ANCHORS[name][g-3])) if calibrated else measured[g]
                center = {k:mean(Fraction(str(ANCHORS[n][k-3])) if calibrated else area[n][k] for n in donors)
                          for k in (3,4)}
                cost = {k:abs(observed-center[k]) for k in (3,4)}
                choices[rule] = min(cost,key=cost.get) if cost[3]!=cost[4] else None
                radius = {k:Fraction(1,200) if calibrated else Fraction(k*k,20) for k in (3,4)}
                order_stable = abs(center[3]-center[4]) > radius[3]+radius[4]
                midpoint_stable = abs(2*observed-center[3]-center[4]) > 2*radius[g]+radius[3]+radius[4]
                certain[rule] = choices[rule]==g and order_stable and midpoint_stable
            compatible = {}
            for mode in ("area", "anchor"):
                def reading(n, k):
                    return area[n][k] if mode == "area" else Fraction(str(ANCHORS[n][k-3]))
                # The query's gather ratio is hidden. Allow the larger of the
                # two possible rounding errors when comparing reported areas.
                query_error = Fraction(16,20) if mode == "area" else Fraction(1,200)
                fits = []
                for k in (3,4):
                    refs = [reading(n,k) for n in others]
                    ref_error = Fraction(k*k,20) if mode == "area" else Fraction(1,200)
                    error = query_error + ref_error
                    if min(refs)-error <= reading(name,g) <= max(refs)+error:
                        fits.append(k)
                compatible[mode] = fits
            rows.append({"fabric":name,"ratio":g,"material_neighbor":neighbor,"choices":choices,"certain":certain,
                         "compatible_ratios":compatible})
    # L_proj^2 >= 4*pi*A for an enclosing curve. The area variable below is
    # scaled by 400*pi/62², so it directly compares to 100*(candidate ratio)².
    bounds = {}
    for small, large in ((2,3),(2,4),(3,4)):
        for strain in (0,5,10):
            hits = errors = 0
            for measured in area.values():
                for truth in (small,large):
                    # The printed percentage could be half a last digit smaller.
                    lower = measured[truth]-Fraction(truth**2,20)
                    allowed = Fraction(100+strain,100)**2*100
                    if small**2*allowed < lower <= large**2*allowed:
                        hits += int(truth==large)
                        errors += int(truth==small)
            bounds[f"{small}-{large}/{strain}pct"] = {"larger_certified":hits,"false_larger":errors}
    return {"source":"https://doi.org/10.11428/jhej1951.32.463", "rows":rows,
            "correct":{k:sum(r["choices"][k]==r["ratio"] for r in rows) for k in rows[0]["choices"]},
            "correct_under_rounding":{k:sum(r["certain"][k] for r in rows) for k in rows[0]["choices"]},
            "larger_footprint_at_4_than_3":{n:a[4]>a[3] for n,a in area.items()},
            "published_relative_to_2":ANCHORS, "projected_area_bounds":bounds}


if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
