// Run with Node from an environment containing @freesewing/sandy 4.10.2.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const envRequire = createRequire(resolve('package.json'))
const { Sandy, about } = await import(pathToFileURL(envRequire.resolve('@freesewing/sandy')))
assert.equal(about.version, '4.10.2')

function contour(path) {
  return path.ops.map(({ type, to, cp1, cp2 }) => [
    type, ...[to, cp1, cp2].filter(Boolean).map(({ x, y }) => [x, y]),
  ])
}

export function draft(waist, gathering, hemExtension=0) {
  const design = new Sandy({
    measurements: { waist, hips: waist + 210, waistToHips: 200, waistToFloor: 1050 },
    options: { gathering, panels: 1, waistbandPosition: 0, waistbandShape: 'straight',
      circleRatio: 0.5, waistbandOverlap: 0, seamlessFullCircle: false,
      lengthBonus:0.5+hemExtension/1050 },
    sa: 0, expand: true,
  })
  design.draft()
  const skirt = design.parts[0]['sandy.skirt']
  const band = design.parts[0]['sandy.waistband']
  const p = skirt.points
  const waistPath = new skirt.paths.seam.constructor()
    .move(p.in2).curve(p.in2c, p.in1c, p.in1)
    .curve(p.in1cFlipped, p.in2cFlipped, p.in2Flipped)
  // One skirt panel cut on the fold, straight band with no overlap.
  const skirtMm = 2 * waistPath.length()
  const bandMm = band.points.bottomLeft.dist(band.points.bottomRight)
  assert.ok(Math.abs(bandMm - waist) < 0.01)
  assert.ok(Math.abs(skirtMm - waist * (1 + gathering)) < 0.1)
  return { geometry: { skirt: contour(skirt.paths.seam), band: contour(band.paths.seam) },
    skirtMm, bandMm, radialMm:p.in2.dist(p.ex2) }
}

function digest(geometry) {
  return createHash('sha256').update(JSON.stringify(geometry)).digest('hex')
}

function ambiguityPairs() {
  const pairs = []
  for (const waist of [640, 760, 880]) {
    const plain = draft(waist, 0)
    const plainEdit = draft(waist + 5, 0)
    for (const gathering of [0.005, 0.01, 0.02, 0.1, 0.5]) {
      const gathered = draft(waist, gathering)
      const gatheredEdit = draft(waist + 5, gathering)
      const wrongPanel = { skirt: gathered.geometry.skirt, band: plain.geometry.band }
      assert.deepEqual(plain.geometry.band, gathered.geometry.band)
      assert.equal(digest(wrongPanel), digest(gathered.geometry))
      const gap = gathered.skirtMm - plain.skirtMm
      assert.ok(gap > 0)
      pairs.push({
        waist_mm: waist, gathering, observed_contours_sha256: digest(wrongPanel),
        observed_skirt_mm: gathered.skirtMm, observed_band_mm: gathered.bandMm,
        intended_skirt_mm: { gathered: gathered.skirtMm, substituted_plain: plain.skirtMm },
        minimum_mean_absolute_skirt_error_mm_for_one_output: gap / 2,
        intended_skirt_after_5mm_edit: { gathered: gatheredEdit.skirtMm, substituted_plain: plainEdit.skirtMm },
      })
    }
  }
  return pairs
}
if(import.meta.url===pathToFileURL(process.argv[1]).href)
  console.log(JSON.stringify({ version: about.version, pairs:ambiguityPairs() }, null, 2))
