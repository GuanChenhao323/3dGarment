# S1 export precision diagnostic

Five cases excluded by the independent R1 <0.1 mm eligibility check. Re-solve original C1 inputs using the unchanged S1 solver configuration; compare memory, default four-decimal JSON, and a diagnostic full-float coordinate/control-point JSON round-trip. No production serializer changes or replacement of original experiments.

| id | memory mm | default JSON mm | full precision JSON mm |
|---|---|---|---|
| garments_5000_0__default_body__rand_5LNA3DD267 | 0.00104726379 | 0.118567236 | 0.00104726379 |
| garments_5000_0__default_body__rand_C2XSY1SKHV | 0.0149829192 | 0.186647556 | 0.0149829192 |
| garments_5000_0__default_body__rand_LLX5FNZK9M | 8.21625802e-05 | 0.140079354 | 8.21625802e-05 |
| garments_5000_0__default_body__rand_OOU0PY537C | 0.00101492648 | 0.118567236 | 0.00101492648 |
| garments_5000_0__default_body__rand_X88B8AAQLW | 0.00211667236 | 0.101061984 | 0.00211667236 |
