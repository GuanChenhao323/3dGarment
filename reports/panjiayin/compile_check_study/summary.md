# A1 synthetic compile/check study

Garments: 200; execution errors: 0.

| metric | pass / total |
|---|---|
| T0_pass | 200/200 |
| T1_pass | 200/200 |
| T2_pass | 200/200 |
| T2g_pass | 200/200 |
| T3_pass | 200/200 |
| audit_pass | 200/200 |
| chord_ok | 189/200 |
| spacing_ok | 200/200 |
| profile_ok | 200/200 |

audit_sew_max_mm: max=0.11148406116781187

audit_notch_max_mm: max=0.0069199471954290576

grain_max_mm: max=0.006914829433741403

cut_roundtrip_max_mm: max=0.006937413587965701

chord_sample_max_mm: max=0.11562106190269712

allowance_profile_max_mm: max=0.0

allowance_distance_max_mm: max=0.09962633244936114

plain_notch_arc_max_mm: max=0.00010139874699177653

ratio_notch_fraction_max: max=0.0

| defect | n | T0 fail | T1 fail | T1 warn | T2 fail |
|---|---|---|---|---|---|
| drop_relation | 200 | 200 | 0 | 0 | 50 |
| micro_segment | 200 | 0 | 0 | 200 | 0 |
| seam_error | 200 | 0 | 0 | 0 | 200 |
| spike | 200 | 0 | 0 | 111 | 50 |

## Follow-up interpretation
11/200 garments exceeded the 0.1 mm sampled chord criterion although all passed T3 at 0.5 mm. Dense 10001-point sampling confirmed 18 edges; maximum 0.115627418 mm. 14 edges already exceed tolerance after flatten; later simplification affects the remaining cases. See ../compile_check_diagnostics/.
The spike injection produced zero angles below the 20 degree fail threshold (111/200 at or below 45 degrees); absence of T1 fail is not evidence of missed true spikes. Micro-segments trigger warnings, not rejection. No shared code was modified.
