// Transfer a notch-registered sleeve edit from independent sizes of Diana 4.10.2.
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { heldOutShapes as shapes } from './probe_diana_notch_ease.mjs'
import { changeLength, editCrown, registeredRepair, sample } from './test_diana_registered_repairs.mjs'

const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)
const length = points => points.slice(1).reduce((sum, p, i) => sum + distance(p, points[i]), 0)
const sum = values => values.reduce((a, b) => a + b, 0)
const levels = [0, 0.02, 0.05, 0.10]

export function uniform(points) {
  const arc = [0]
  for (let i = 1; i < points.length; i++) arc.push(arc.at(-1) + distance(points[i-1], points[i]))
  let j = 1
  return Array.from({ length: 65 }, (_, i) => {
    const t = arc.at(-1) * i / 64
    while (j < arc.length - 1 && arc[j] < t) j++
    const f = (t - arc[j-1]) / (arc[j] - arc[j-1])
    return { x: points[j-1].x + f * (points[j].x - points[j-1].x),
      y: points[j-1].y + f * (points[j].y - points[j-1].y) }
  })
}

function draft(scale, ease, proportions) {
  const raw = sample(scale, ease, proportions)
  const center = { x: sum(raw.wrists.map(p => p.x))/2, y: sum(raw.wrists.map(p => p.y))/2 }
  const relative = p => ({ x: p.x - center.x, y: p.y - center.y })
  assert.ok(Math.abs(raw.wrists[0].y - raw.wrists[1].y) < 1e-6)
  return { cap: raw.segments.map(segment => segment.map(relative)), wrists: raw.wrists.map(relative),
    cuts: raw.cuts, armhole: raw.armholeMm, bodice: raw.bodice }
}

function features(sleeve) {
  const cap = sleeve.cap
  // Only the incoming total, printed bodice intervals and unchanged underarm endpoints enter matching.
  return [sum(cap.map(length)), ...sleeve.cuts, distance(cap[0][0], cap[2].at(-1))]
    .map(v => v / sleeve.armhole)
}

function selectDonor(sleeve, library) {
  const x = features(sleeve)
  const cost = donor => sum(donor.features.map((v, i) => (v - x[i]) ** 2))
  return library.reduce((best, d) => cost(d) < cost(best) ? d : best)
}

function alignChord(points, left, right) {
  const a = points[0], b = points.at(-1)
  const dx = b.x-a.x, dy = b.y-a.y, squared = dx*dx+dy*dy
  const tx = right.x-left.x, ty = right.y-left.y
  return points.map(p => {
    const u = ((p.x-a.x)*dx + (p.y-a.y)*dy)/squared
    const v = ((p.y-a.y)*dx - (p.x-a.x)*dy)/squared
    return {x: left.x + tx*u - ty*v, y: left.y + ty*u + tx*v}
  })
}

function repairFromDonor(sleeve, donor, repaired) {
  if (!repaired) return null
  const result = []
  for (let i = 0; i < 3; i++) {
    const input = sleeve.cap[i]
    if (repaired[i] === input) result.push(input)
    else {
      const proposal = alignChord(donor.before.cap[i], input[0], input.at(-1))
      const fitted = changeLength(proposal, length(repaired[i]), false)
      if (!fitted) return null
      result.push(fitted)
    }
  }
  return result
}

function transferred(sleeve, cap, donor) {
  if (!cap) return null
  const ratio = sleeve.armhole / donor.before.armhole
  const move = (p, before, after) => ({ x: p.x + ratio * (after.x - before.x),
    y: p.y + ratio * (after.y - before.y) })
  return { cap: cap.map((segment, i) => {
    const before = uniform(donor.before.cap[i]), after = uniform(donor.after.cap[i])
    return uniform(segment).map((p, j) => move(p, before[j], after[j]))
  }), wrists: sleeve.wrists.map((p, i) => move(p, donor.before.wrists[i], donor.after.wrists[i])) }
}

export function grade(proposal, truth) {
  if (!proposal?.cap) return { pass: false }
  const segmentError = Math.max(...proposal.cap.map((s, i) => Math.abs(length(s) - length(truth.cap[i]))))
  const errors = proposal.wrists.map((p, i) => distance(p, truth.wrists[i]))
  for (let i = 0; i < 3; i++) {
    const target = uniform(truth.cap[i])
    errors.push(...uniform(proposal.cap[i]).map((p, j) => distance(p, target[j])))
  }
  // The remaining three edges are straight and their endpoints appear in errors.
  const outlineError = Math.max(...errors)
  return { pass: segmentError <= 3 && outlineError <= 3, segmentError, outlineError }
}

function run() {
  const library = []
  for (const scale of [0.9, 1, 1.1]) {
    for (const ease of levels) {
      const before = draft(scale, ease)
      for (const delta of [-0.02, 0.02]) {
        if (ease + delta < 0 || ease + delta > 0.1) continue
        const after = draft(scale, ease + delta)
        library.push({ scale, ease, delta, before, after, features: features(before) })
      }
    }
  }
  const rows = []
  for (const scale of [0.95, 1.05]) {
    for (const [shape, proportions] of Object.entries(shapes)) {
      for (const ease of levels) {
        const source = draft(scale, ease, proportions)
        const delta = ease === 0.1 ? -0.02 : 0.02
        const target = draft(scale, ease + delta, proportions)
        assert.deepEqual(source.bodice, target.bodice)
        for (const side of [0, 2]) {
          for (const mm of [6, 12]) {
            const damaged = [...source.cap]
            damaged[side] = changeLength(damaged[side], length(damaged[side]) + mm, true)
            damaged[1] = changeLength(damaged[1], length(damaged[1]) - mm, true)
            const row = { scale, shape, ease, side, mm, delta, admissible: damaged.every(Boolean) }
            if (row.admissible) {
              assert.ok(Math.abs(sum(damaged.map(length)) - sum(source.cap.map(length))) < 1e-4)
              row.results = {}
              for (const [state, cap] of [['clean', source.cap], ['damaged', damaged]]) {
                const observed = { ...source, cap }
                const donor = selectDonor(observed, library.filter(d => d.delta === delta))
                const registered = registeredRepair(cap, observed.cuts)
                const projected = repairFromDonor(observed, donor, registered)
                const methods = {}
                for (const [repair, recovered] of [['registered', registered], ['projected', projected]]) {
                  const fixed = grade({cap: recovered, wrists: observed.wrists}, source)
                  const crown = editCrown(recovered, observed.armhole * delta)
                  methods[repair] = { repair: fixed, crown: grade({cap: crown, wrists: observed.wrists}, target),
                    transfer: grade(transferred(observed, recovered, donor), target) }
                }
                row.results[state] = { donorSize: donor.scale, donorEase: donor.ease, methods }
              }
            }
            rows.push(row)
          }
        }
      }
    }
  }
  console.log(JSON.stringify({ design: 'Diana', version: '4.10.2', shapes, rows }))
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) run()
