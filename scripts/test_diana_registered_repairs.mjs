// Test whether printed notches expose a drafting fault hidden by total sleeve length.
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { nativeSleeve } from './probe_diana_notch_ease.mjs'

function distance(a, b) { return Math.hypot(a.x - b.x, a.y - b.y) }
function length(points) {
  return points.slice(1).reduce((sum, p, i) => sum + distance(points[i], p), 0)
}

function bodiceSignature(pieces) {
  const xy = p => [p.x, p.y]
  return ['diana.front', 'diana.back'].map(name => {
    const part = pieces[name]
    return { contour: part.paths.seam.ops.map(op =>
      [op.type, ...[op.to, op.cp1, op.cp2].filter(Boolean).map(xy)]),
    notch: xy(part.snippets.armholePitchNotch.anchor) }
  })
}

export function sample(scale, ease, proportions = {}) {
  const { cap, pieces, measurements: m } = nativeSleeve(scale, ease, proportions)
  const breaks = [0, m.notches.front.sleeveUnderarmToNotchMm,
    m.capMm - m.notches.back.sleeveUnderarmToNotchMm, m.capMm]
  const segments = breaks.slice(1).map((end, i) => Array.from({ length: 65 }, (_, j) => {
    const p = cap.shiftAlong(breaks[i] + (end - breaks[i]) * j / 64)
    return { x: p.x, y: p.y }
  }))
  const lengths = segments.map(length)
  assert.ok(Math.abs(lengths.reduce((a, b) => a + b) - m.capMm) < 0.25)
  return { segments, lengths, cuts: [m.notches.front.bodiceUnderarmToNotchMm,
    m.notches.back.bodiceUnderarmToNotchMm], armholeMm: m.armholeMm,
    bodice: bodiceSignature(pieces),
    wrists: ['wristRight', 'wristLeft'].map(k => {
      const p = pieces['diana.sleeve'].points[k]
      return { x: p.x, y: p.y }
    }) }
}

// Preserve the endpoints and chordwise coordinates. Corruptions change curvature
// locally, while the repair scales all normal offsets using one common factor.
export function changeLength(points, target, local) {
  const a = points[0], b = points.at(-1), chord = distance(a, b)
  const nx = (b.y - a.y) / chord, ny = (a.x - b.x) / chord
  const deform = scale => points.map((p, i) => {
    if (i === 0 || i === points.length - 1) return p
    const offset = (p.x - a.x) * nx + (p.y - a.y) * ny
    const weight = local ? Math.sin(Math.PI * i / (points.length - 1)) ** 2 : 1
    return { x: p.x + scale * weight * offset * nx, y: p.y + scale * weight * offset * ny }
  })
  let lo = -1, hi = 1
  if (length(deform(lo)) > target + 1e-7) return null
  while (length(deform(hi)) < target && hi < 1024) hi *= 2
  if (length(deform(hi)) < target) return null
  for (let i = 0; i < 45; i++) {
    const mid = (lo + hi) / 2
    if (length(deform(mid)) < target) lo = mid
    else hi = mid
  }
  const result = deform((lo + hi) / 2)
  assert.ok(Math.abs(length(result) - target) < 1e-5)
  return result
}

export function registeredRepair(segments, cuts, preserveTotal = true) {
  const lengths = segments.map(length)
  const output = [...segments]
  for (const [i, target] of [[0, cuts[0]], [2, cuts[1]]]) {
    if (Math.abs(lengths[i] - target) <= 3) continue
    output[i] = changeLength(segments[i], target, false)
    if (!output[i]) return null
  }
  if (!preserveTotal || (output[0] === segments[0] && output[2] === segments[2])) return output
  const corrected = lengths.reduce((a, b) => a + b) - length(output[0]) - length(output[2])
  output[1] = changeLength(segments[1], corrected, false)
  return output[1] ? output : null
}

export function editCrown(segments, delta) {
  if (!segments) return null
  const crown = changeLength(segments[1], length(segments[1]) + delta, false)
  return crown ? [segments[0], crown, segments[2]] : null
}

function score(output, reference) {
  if (!output) return { pass: false, feasible: false }
  const diff = output.map((part, i) => Math.abs(length(part) - reference.lengths[i]))
  const errors = output.flatMap((part, i) => part.map((p, j) => distance(p, reference.segments[i][j])))
  return { pass: Math.max(...diff) <= 3, feasible: true, segmentErrorsMm: diff,
    meanBoundaryErrorMm: errors.reduce((a, b) => a + b) / errors.length,
    maxBoundaryErrorMm: Math.max(...errors) }
}

function run() {
  const rows = [], capSubstitutions = []
  for (const scale of [0.9, 1, 1.1]) {
    for (const ease of [0, 0.02, 0.05, 0.1]) {
      const native = sample(scale, ease)
      const editAmount = ease === 0.1 ? -0.02 : 0.02
      const edited = sample(scale, ease + editAmount)
      // The complete incoming sleeve, including its notches, is identical across
      // histories. Only the bodice comes from a different underlying program.
      assert.deepEqual(edited.bodice, native.bodice)
      const restored = registeredRepair(edited.segments, native.cuts)
      capSubstitutions.push({ scale, ease, donorEase: ease + editAmount,
        crownGapMm: Math.abs(edited.lengths[1] - native.lengths[1]),
        genuine: score(restored, edited), substituted: score(restored, native) })
      for (const side of [0, 2]) {
        for (const mm of [6, 12]) {
          const row = { scale, ease, editAmount, side: side === 0 ? 'front' : 'back', mm }
          const damaged = [...native.segments]
          damaged[side] = changeLength(damaged[side], native.lengths[side] + mm, true)
          damaged[1] = changeLength(damaged[1], native.lengths[1] - mm, true)
          if (!damaged[side] || !damaged[1]) {
            rows.push({ ...row, admissible: false })
            continue
          }
          const delta = native.armholeMm * editAmount
          const methods = {}
          for (const [name, incoming] of [['clean', native.segments], ['damaged', damaged]]) {
            const total = incoming.map(length).reduce((a,b) => a+b)
            assert.ok(Math.abs(total - native.lengths.reduce((a,b) => a+b)) < 1e-4)
            const ratio = total / native.armholeMm
            const uniform = registeredRepair(incoming, native.cuts.map(x => x * ratio))
            const lowerOnly = registeredRepair(incoming, native.cuts, false)
            const registered = registeredRepair(incoming, native.cuts)
            for (const [method, repair] of [['total_only', incoming], ['uniform', uniform],
              ['lower_only', lowerOnly], ['registered', registered]]) {
              methods[name + '/' + method] = {
                repair: score(repair, native), edit: score(editCrown(repair, delta), edited),
              }
            }
          }
          rows.push({ ...row, admissible: true, methods })
        }
      }
    }
  }
  console.log(JSON.stringify({ design: 'Diana', version: '4.10.2', rows, capSubstitutions }, null, 2))
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) run()
