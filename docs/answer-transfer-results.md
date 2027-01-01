# S469–470. A seam can cross the threshold during sampling

[Drawing experiment](gather-drawings-results.md) · [Export protocol](answer-transfer.md) · [Sampling protocol](answer-sampling.md) · [Transfer counts](../reports/tied_answer_transfer.csv) · [Mesh audit](../reports/tied_mesh_diagnosis.csv)

## The original transfers

We followed the secondary Tied comparison through DXF and an independently triangulated rest mesh. A Joint parent must retain every independent and predicted length requirement within 3 mm on both branches. Each operation uses its own directed operand order. A non-Joint parent fails the combined endpoint. All arms retain all 500 inputs. The 154 simulated responses supplied extra information unavailable to an image-only generator.

| Timing | Joint | DXF | Mesh at 25 mm | Both | Gains over HH | Losses | Gains preserving IoU and F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HH, no response | 96 | 96 | 95 | 95 | 0 | 0 | 0 |
| HA, response at projection | 97 | 97 | 96 | 96 | 1 | 0 | 0 |
| AA, response at drawing and projection | 100 | 100 | 98 | 98 | 3 | 0 | 1 |

Every successful parent passed DXF readback. All rest meshes were structurally valid. One additional AA success lost the length check at 25 mm. Among 111 unfamiliar contours the retained totals were four, four and five. Among 42 unfamiliar graphs they were all zero.

## Locating the difference

Two distinct designs accounted for the four failed design and arm combinations. We counted the same design again when it failed in another arm. Seven seam occurrences crossed the threshold under the independent test. All were equalities. The edge lengths read from the actual rest meshes agreed with the boundary chord sums to within 0.000001 mm. Sampling curved edges at equal arc fractions shortened their two sides by different amounts.

In the one newly successful AA design lost on the mesh, a single equality had an analytic residual of 2.990 mm. The 22 chords on each side lost 0.218 and 0.236 mm of length, with values reported to the nearest micrometre. The resulting residual was 3.007 mm. This is a threshold crossing of seven micrometres. It supplies no evidence of a visible defect.

| Boundary rule | Added boundary vertices across four failures | Independent failures | Predicted failures | Passes / 4 | Residual on the new AA case |
|---|---:|---:|---:|---:|---:|
| Standard 25 mm | 0 | 7 | 7 | 0 | 3.007 mm |
| Curvature | 40 | 7 | 7 | 0 | 3.007 mm |
| Issued instruction | 40 | 0 | 0 | 4 | 2.999 mm |
| Uniform 10 mm | 3,383 | 0 | 0 | 4 | 2.993 mm |

The [existing sampler](seam-sampling.md) tests higher chord counts only when the issued instruction passes analytically and fails on the chords. It increased the affected pair from 22 to 30 segments per side. Curvature spent the same 16 additional boundary vertices elsewhere on this garment. Uniform refinement spent 1,151. The two selective schedules control boundary vertex count. They do not equalize interior vertex counts. Neither reads the target instructions. Neither uses simulation to select vertices.

These are selected failures. The standard mesh remains the original endpoint. No effect on garment fit can be inferred from the magnitude of the correction. The [paired assembly follow-up](answer-assembly.md) keeps both standard and refined versions for this reason.

## Reproduction

Use the [S463 private drawing and grade archives](gather-drawings-results.md#reproduction) and [S450 replay function](repeated-presence-results.md#reproduction) on one CPU thread. Bind ROOT, PAIRED and REFS to the same study, paired input and reference paths as the drawing experiment. The transfer checks the first eight and all 500 twice. The diagnostic checks the first affected occurrence and all four twice. The two independent branches start from the reconstructed projected pattern. DXF files use temporary directories in the private study and are removed after readback.

```bash
run_stage experiments.structure.tied_answer_transfer "$ROOT" "$PAIRED" "$REFS"
run_stage experiments.structure.tied_mesh_diagnosis "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_tied_answer_transfer.py tests/test_tied_transfer_tables.py tests/test_tied_mesh_diagnosis.py tests/test_tied_mesh_tables.py
```

Transfer protocol 8e65a8a2, implementation a2024778, tables 3bbe3600. Pilot `26119af5dd1ef61d977235f8d9f7dace79b5930f4e576c7d921147e7b4863a5f`, full `811315a270318bc05ba497bb9c2badc9c9e36338d73250fa7bf3953ce613d2c1`. Sampling protocol f97d46d4, implementation ad75f62a, tables d9acddf3. Pilot `888e8ab4434aee821a33c1e1f9fddca970b780cb99aa1230417d93f7a3b16670`, full `4324688f7667d911d709d984f720c9f6f53a5c550e898081fa09469f2e706d41`.
