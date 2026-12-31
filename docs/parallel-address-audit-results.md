# S424 · What can a better address match recover?

[Protocol](parallel-address-audit.md) · [Endpoint audit](../reports/parallel_identity.csv) · [Rule ceilings](../reports/parallel_options.csv) · [Missing commands](../reports/parallel_gaps.csv) · [Code](../experiments/structure/parallel_address_audit.py)

We traced the two independently generated drafts on each image through two separate, frozen assignments to the reference. Each generated edge was followed to its own reference endpoint. Swapping the serialization order of a stitch leaves this test unchanged. Ambiguity in the reference assignment, including panel symmetry, can affect the diagnosis.

| Where the two generated addresses landed | Shared addresses | Lookup correct on Geometry | Transfer correct on Geometry | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Same reference endpoints | 5,433 | 4,878 | 4,858 | 107 | 127 |
| Same reference stitch with endpoints reversed | 181 | 177 | 169 | 0 | 8 |
| Different reference stitches | 156 | 149 | 140 | 0 | 9 |
| Only Geometry matched | 276 | 131 | 150 | 33 | 14 |
| Only Program matched | 228 | — | — | — | — |
| Neither matched | 1,772 | — | — | — | — |

Of 8,046 shared addresses, both assignments identified a reference stitch at 5,770. Of those, 94.2% agreed at both endpoints. Even in that group, transplanting the command cost 20 correct requests on net. The 337 conflicts cost a further 17, while 276 recipient-only matches gained 19. The remaining 2,000 lack a recipient match and cannot contribute correct commands. Across all 12,452 generated Geometry stitches the change was −18. No inference-time method receives either reference assignment.

## Available instructions before solving

Of 500 Geometry attempts, 141 had complete initial correspondence. The independent verifier checks the instruction type, the directed side and the request within the original 3 mm tolerance. Each entry below counts designs with all requests recovered. A candidate set is evaluated by allowing the reference to choose separately for every stitch.

| Source or candidate set | Full programs out of 500 | Missing commands on 141 complete inputs | Also recovered by continuation |
|---|---:|---:|---:|
| Geometry lookup | 70 | 357 | 65 |
| Independent transfer with lookup fallback | 71 | 353 | 69 |
| Reader conditioned on Geometry | 72 | 338 | 72 |
| Reference choice between lookup and transfer | 75 | 321 | 69 |
| Also allow the donor instruction aligned anywhere through the reference | 77 | 310 | 71 |
| Also allow the conditioned reader | 78 | 289 | 72 |

Both additional recoveries from broader matching were already available to continuation. One continuation success still required a different command type even after perfect routing through the frozen maps. For the other 63 complete drafts beyond the aligned choices, 65 commands lacked a mapped donor stitch, 73 had the wrong type, 29 the wrong side and 142 the wrong value. These counts describe the missing alternative after lookup and direct transfer both failed. Adding continuation still leaves 289 unfilled requests.

The two extra programs are an upper increment for enlarging this particular per-stitch candidate set under perfect selection. A trained selector could also improve how it chooses among existing options. The result gives little reason to prioritize a larger matcher before addressing candidate quality and coverage. These reference-assisted counts do not imply feasibility after projection.

## Replay

Use the private archives and variables in the [two-draft protocol](parallel-commands.md). After generating the proposals, run the following with the repository and scripts directory on the Python path.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.parallel_address_audit "$ROOT" "$VAL" "$ADR" "$REFS" $f
done
```

The SHA-256 of the private completion record is `0cfe654a1b81505770c9476e5cdb647eadca91f02d24c80f329b4e93ebb43255`.
