"""Identifiability of original sleeve-cap ease from published, sewn cap-rise measurements."""
import csv
from itertools import combinations, product
import sys


# Ishige, Narumi & Matsuda (1976), Fig. 1 and Table 3, doi:10.11428/jhej1951.27.539.
# Each tuple is extra cut length in mm and mean reported cap rise in hundredths of a mm.
CAPS = {
    "cotton_knit": [(10,130),(15,130),(20,130),(26,150),(31,170)],
    "wool_knit": [(25,240),(30,260),(35,260),(40,320),(45,380)],
}


def bound_for_codes(conditions, codes, error):
    return max((abs(a-b)/2 for ((a,x),ca),((b,y),cb) in combinations(zip(conditions,codes),2)
                if ca == cb and abs(x-y) <= 2*error), default=0.)


def measured_decoder_error(conditions, codes, error):
    endpoints = sorted({h+offset for _,h in conditions for offset in (-error,error)})
    probes = endpoints + [(a+b)/2 for a,b in zip(endpoints,endpoints[1:])]
    worst = 0.
    for reading,code in product(probes,set(codes)):
        compatible = [a for (a,h),c in zip(conditions,codes) if c==code and abs(h-reading)<=error]
        if compatible:
            estimate = (min(compatible)+max(compatible))/2
            worst = max(worst,max(abs(a-estimate) for a in compatible))
    return worst


def minimum_states(conditions, error):
    for count in range(1,len(conditions)+1):
        for suffix in product(range(count), repeat=len(conditions)-1):
            if bound_for_codes(conditions,(0,*suffix),error) <= 3.:
                return count


def evaluate():
    for fabric, conditions in CAPS.items():
        for error in (0,10,25,50,100):
            ambiguous = [(abs(a-b),a,b) for (a,x),(b,y) in combinations(conditions,2)
                         if abs(x-y) <= 2*error]
            width,lo,hi = max(ambiguous, default=(0,None,None))
            # Two cut allowances differing by over 6 mm cannot share a +/-3 mm answer.
            incompatible = sum(abs(a-b)>6 for (a,_),(b,_) in combinations(conditions,2))
            low,high = conditions[0][0],conditions[-1][0]
            def uniform(count):
                codes = [min(count-1,(a-low)*count//(high-low)) for a,_ in conditions]
                achieved = measured_decoder_error(conditions,codes,error)
                assert achieved == bound_for_codes(conditions,codes,error)
                return achieved
            assert uniform(1) == width/2
            yield dict(fabric=fabric, height_error_mm=error/100, pairs=10, separable=10-len(ambiguous),
                       incompatible_3mm=incompatible, unresolved_incompatible=sum(d>6 for d,_,_ in ambiguous),
                       worst_ease_error_bound_mm=width/2, witness_low_mm=lo, witness_high_mm=hi,
                       one_bit_mm=uniform(2),two_bits_mm=uniform(4),oracle_states=minimum_states(conditions,error))


if __name__ == "__main__":
    rows = list(evaluate())
    w = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
