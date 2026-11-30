// Run from a Node environment with @freesewing/diana and @freesewing/plugin-transform 4.10.2.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const packages = createRequire(resolve('package.json'))
const { Diana, about } = await import(pathToFileURL(packages.resolve('@freesewing/diana')))
assert.equal(about.version, '4.10.2')

const base = {
  chest: 900, biceps: 300, hpsToWaistBack: 410, hips: 960, waist: 750,
  waistToHips: 200, neck: 360, shoulderToShoulder: 390, shoulderToWrist: 590,
  wrist: 160, waistToArmpit: 200,
}

export const heldOutShapes = {
  wideArm: { biceps: 1.08, shoulderToShoulder: 0.96 },
  narrowArm: { biceps: 0.92, shoulderToShoulder: 1.04 },
  deepChest: { chest: 1.06, waistToArmpit: 0.94 },
}

function armscye(part) {
  const p = part.points
  const path = new part.paths.seam.constructor().move(p.armhole)
    .curve(p.armholeCp2, p.armholeHollowCp1, p.armholeHollow)
    .curve(p.armholeHollowCp2, p.armholePitchCp1, p.armholePitch)
    .curve(p.armholePitchCp2, p.shoulderCp1, p.shoulder)
  const lower = path.measureAlong(part.snippets.armholePitchNotch.anchor)
  assert.ok(Number.isFinite(lower) && lower > 0 && lower < path.length())
  return { total: path.length(), lower }
}

export function nativeSleeve(scale, ease, proportions = {}) {
  for (const [k, v] of Object.entries(proportions)) assert.ok(k in base && Number.isFinite(v) && v > 0)
  const measurements = Object.fromEntries(Object.entries(base).map(([k, v]) => [k, v * scale * (proportions[k] ?? 1)]))
  measurements.shoulderSlope = 13
  const design = new Diana({ measurements, options: { sleevecapEase: ease }, expand: true, sa: 0 })
  design.draft()
  const pieces = design.parts[0]
  const sleeve = pieces['diana.sleeve']
  const cap = sleeve.paths.sleevecap
  const capMm = cap.length()
  const front = armscye(pieces['diana.front'])
  const back = armscye(pieces['diana.back'])
  const armholeMm = front.total + back.total
  const reg = {}
  for (const [side, arm, path] of [['front', front, cap], ['back', back, cap.reverse()]]) {
    const onSleeve = path.measureAlong(sleeve.snippets[side + 'Notch'].anchor)
    assert.ok(Number.isFinite(onSleeve) && onSleeve > 0 && onSleeve < capMm)
    reg[side] = {
      bodiceUnderarmToNotchMm: arm.lower, sleeveUnderarmToNotchMm: onSleeve,
      markedMismatchMm: onSleeve - arm.lower,
      uniformMinusMarkedSleeveMm: arm.lower * capMm / armholeMm - onSleeve,
    }
  }
  return { design, cap, pieces, measurements: { scale, ease, capMm, armholeMm, excessMm: capMm - armholeMm, notches: reg } }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const rows = []
  for (const scale of [0.9, 1, 1.1]) {
    for (const ease of [0, 0.02, 0.05, 0.1]) rows.push(nativeSleeve(scale, ease).measurements)
  }
  console.log(JSON.stringify({ design: about.name, version: about.version, rows }, null, 2))
}
