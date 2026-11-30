"""Leave one published sewn allowance out; infer it from monotone calibration and a source mark."""
import csv
import sys

from audit_sewn_cap_observability import CAPS


def invert(reading, error, refs, bounds, monotone):
    lo,hi = bounds
    if monotone:
        for length,height in refs:
            if height < reading-error:
                lo = max(lo,length)
            if height > reading+error:
                hi = min(hi,length)
    if lo > hi:
        raise ValueError("incompatible calibration and mark")
    return lo,hi


def evaluate():
    for material,conditions in CAPS.items():
        lower,upper = conditions[0][0],conditions[-1][0]
        split = (lower+upper)/2
        for k,(truth,height) in enumerate(conditions):
            refs = conditions[:k]+conditions[k+1:]
            for error in (0,10,25,50,100):
                endpoints = {height-error,height+error}
                for _,h in refs:
                    endpoints.update(r for r in (h-error,h+error) if abs(r-height)<=error)
                ordered = sorted(endpoints)
                readings = ordered + [(a+b)/2 for a,b in zip(ordered,ordered[1:])]
                for monotone,mark in ((False,False),(True,False),(False,True),(True,True)):
                    bounds = (lower,upper)
                    if mark:
                        bounds = (lower,split) if truth < split else (split,upper)
                    intervals = [invert(r,error,refs,bounds,monotone) for r in readings]
                    covered = all(lo<=truth<=hi for lo,hi in intervals)
                    worst = max(abs((lo+hi)/2-truth) for lo,hi in intervals)
                    yield dict(material=material,held_out_mm=truth,height_error_mm=error/100,
                               monotone=int(monotone),mark=int(mark),covered=int(covered),
                               worst_error_mm=worst,passes_3mm=int(covered and worst<=3))


if __name__ == "__main__":
    rows = list(evaluate())
    w = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
