# S308. End-of-substep contact zones during sewing

[Protocol](terminal-zones.md) · [Intervention](../experiments/assembly/terminal_zones.py) · [Checks](../experiments/assembly/check_terminal_zones.py) · [Counts](../reports/terminal_zones.csv) · [Paired changes](../reports/terminal_changes.csv)

Five of six source garments passed the local rigid correction criterion. Three passed with local restoration. Both methods kept all 2,400 inspected substep endpoints clear without reverting a whole update. This rules out a global stop as the explanation for the observed endpoint counts. Some displacement is still suppressed locally.

## Timing and geometry

The [previous intervention](edge-prefix-results.md) only acted after integration. Terminal crossings appeared later in the same substep. Here we inspect cloth positions after the XPBD projections and before velocity reconstruction, using the original CPU solver, procedural body, 25 mm spacing and 40 frames without gravity. Of seven original source designs, one already intersected and the experiment requires a clear start. These are the source patterns behind a selected comparison on seven generated drawings.

At each nonlocal intersection, join the six triangle vertices in a connected set. Restore returns the affected vertices to their positions at the start of the substep. Rigid approximates the proposed positions by a translation and proper rotation of each set's initial positions, minimizing the mass-weighted squared error. Both methods check the full mesh after each correction. Newly affected triangles enlarge or merge the sets. Persistent internal conflicts in a set trigger local restoration. The solver then uses the accepted positions to compute velocities. This adaptation of [rigid impact zones](https://www.uni-weimar.de/~caw/papers/p594-bridson.pdf) checks discrete positions. It cannot exclude crossings between observations. It does not implement continuous collision detection.

| Measure across six source patterns | Original | Restore | Rigid |
|---|---:|---:|---:|
| Intersecting substep ends / 2,400 | 1,666 | 0 | 0 |
| Substeps with corrections | 0 | 1,532 | 723 |
| Vertex updates | 0 | 36,301 | 16,144 |
| Intersecting frame ends / 240 | 167 | 0 | 0 |
| Nonlocal face pairs at frame 39 | 409 | 0 | 0 |
| Average of final mean seam gaps (mm) | 25.645 | 27.769 | 24.464 |
| Average of final maximum seam gaps (mm) | 139.149 | 144.061 | 136.295 |
| Mean final 95th percentile absolute edge strain | .0756 | .0787 | .0708 |
| Designs meeting every limit | 0 | 3 | 5 |

## What still failed?

The paired median change in mean gap was −0.175 mm under Rigid. One design exceeded the +0.1 mm allowance with a +0.550 mm change. Restore exceeded it on three, with a worst increase of 7.979 mm. All six met the individual strain and body-depth requirements for both methods. No measured vertex penetrated the procedural body at the final frame. A large remaining seam gap can still make a clear state unusable. The criterion limits deterioration relative to the original. It does not certify closure, static equilibrium or drape.

The recorded trajectory checks selected Rigid for the [generated comparison](generated-zones.md). The seven original designs, six initially clear sources and later paired generated drawings must remain separate.

## Reproduction

Use the [source study environment](assembly-forces-results.md#reproduction) and the completed [prefix archive](edge-prefix-results.md). The wrapper checks hashes of its solver, source trials and prior trajectory inputs. The CPU run reuses the standard Warp implementation and changes no production defaults. All records stay under the private study directory. For a fresh trial run

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=264
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cpu=(taskset -c 27 nice -n19 "$HOME/venvs/sewable/bin/python" -B)
sim=(experiments.assembly.terminal_zones "$val" "$addr" "$refs" "$star")
verify=(experiments.assembly.check_terminal_zones "$star")
"${cpu[@]}" -m "${sim[@]}" --first
"${cpu[@]}" -m "${verify[@]}" --first
"${cpu[@]}" -m "${sim[@]}"
"${cpu[@]}" -m "${verify[@]}" --published
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_terminal_zones*.py tests/test_edge_prefix*.py tests/test_edge_substep*.py tests/test_swept_pair*.py
```

For the slower replay against the complete archive, use `"${cpu[@]}" -m "${sim[@]}" --published`. This recomputes the trajectories. The shorter verifier checks each recorded step, the baseline hashes, paired limits and the bytes of both published tables. Frame 39 changes use the individual garment as the unit. The sum columns in the main table have six terms. Strain is dimensionless, multiplied by one million. Length columns use micrometres. A value of −1 under over for peak gap means no cutoff was registered for that metric.

Pilot receipt `bb41efa11c268ffbecad48ecf755bd46754800c62977391951222880f0328946`. Full receipt `31e743f4477bfbfc1d82e6db5462715ac50b184b0a2d3d769881b31b570b68cb`.
