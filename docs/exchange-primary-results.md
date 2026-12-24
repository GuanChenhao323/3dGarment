# Exchanging the two sources of sewing instructions

[Protocol](exchange-primary.md) · [Counts](../reports/exchange_roles.csv) · [Paired changes](../reports/exchange_pairs.csv) · [Decision](../reports/exchange_gate.csv)

On exactly the same 500 generated Program drawings, both methods received the emitted sequence and the training declaration lookup Procedure. Only the primary source supplied the operations to solve and the instructions evaluated for Joint. The auxiliary source identified requests put at risk by a correction. Each method used the [same connected correction](connected-correction-results.md) on its own projection. The 32 rejections remain in every denominator. Independent length measurements cover 7,632 fixed original matches. Neither method receives the original correspondence at inference.

| Primary and intervention | T2 | Verified | Joint | Own | Cut failures | Directed repairs | Directed harms | Net | Saved mm | IoU | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Emitted full | 108 | 76 | 64 | 156 | 38 | 328 | 136 | 192 | 6,136 | .671157 | .610480 |
| Procedure full | 104 | 73 | 58 | 154 | 30 | 294 | 52 | 242 | 2,559 | .671923 | .609740 |
| Emitted primary | 109 | 76 | 64 | 156 | 12 | 311 | 45 | 266 | 5,554 | .672122 | .613792 |
| Procedure primary | 104 | 73 | 58 | 154 | 12 | 285 | 30 | 255 | 3,681 | .672347 | .610397 |

Saved mm measures the total reduction of directed excess beyond 3 mm relative to raw. The selector changed coordinates on 107 and 86 drawings respectively. Neither primary source gained or lost a Verified or Joint outcome by applying the selector. On Procedure, it avoided 22 new violations while sacrificing nine repairs. The associated change in excess reduction was +2.24 mm per image [.48, 4.24].

## What depends on the primary instruction?

With the model as primary, six additional drawings passed Joint and none lost it. All six net gains were already present in the original full-projection comparison. The Verified contrast was five gains and two losses, +0.6 percentage points [−0.4, 1.6]. The two pipelines had the same number of cutting failures with one discordant case each way.

Emitted primary achieved 26 more directed repairs and 15 more new directed failures. The resulting net difference was +.022 per image [−.068, .106]. The difference in saved excess was +3.75 mm per image [.94, 6.77]. The F1 difference was +.003395 [−.001159, .008228]. These are descriptive paired intervals on the development inputs. Repeated sewing structures can concentrate gains, as in the [original group analysis](grouped-generation-results.md).

**Decision.** Neither direction passed the registered comparison. Emitted primary missed the requirement on new violations. Procedure primary missed the Joint requirement, among others. Correction makes the trade-off smaller but does not resolve it. The two hybrid methods share drawing errors and both see learned output. Their comparison cannot establish an end-to-end advantage over an independent geometry generator.

## Reproduction

Use the [private development inputs](partial-projection-results.md). The first command reconstructs both roles, requires every Emitted decision and final vertex choice to reproduce the original, and seals the choices before grading. The second reuses original projected grades and rechecks and rematches all changed Procedure drawings. Both stages run the first eight and then all 500. On a fresh archive omit `--published`.

```bash
"${cpu[@]}" -m experiments.structure.exchange_primary "$val" "$addr" "$star" --published
"${cpu[@]}" -m experiments.structure.grade_exchange_primary "$val" "$addr" "$refs" "$star" --published
```

Full receipts for cfdebe10 and ff31e856 respectively

```text
e4f5e47c4ff9724cab158ee98d4da0b3aa2999b651344070c55ff1d8f957de13
6502565800705983ccf5beb2ca58e82984e65689d46b1f53fbec39b6b2b3218b
```
