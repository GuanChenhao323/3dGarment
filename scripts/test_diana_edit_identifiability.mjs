// Enumerate distinct design settings yielding identical visible cut curves and sewing notches.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { pathToFileURL } from 'node:url'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'

function xy(p) {
  assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y))
  return [p.x, p.y]
}

export function cutSignature(pieces) {
  const visible = Object.entries(pieces).filter(([, part]) => !part.hidden)
  assert.deepEqual(visible.map(([k]) => k).sort(), ['diana.back', 'diana.front', 'diana.sleeve'])
  const cut = visible.map(([k, part]) => ({
    part: k, seam: part.paths.seam.ops.map(op => [op.type, ...[op.to, op.cp1, op.cp2].filter(Boolean).map(xy)]),
    notches: Object.entries(part.snippets).filter(([, s]) => s.def.includes('notch')).map(([key, s]) =>
      [key, s.def, xy(s.anchor), s.attributes.list]),
  }))
  return JSON.stringify(cut)
}

export function output(scale, settings, step) {
  const { cap, pieces, measurements: m } = nativeSleeve(scale, step / 1000, settings)
  const signature = cutSignature(pieces)
  const fore = m.notches.front.sleeveUnderarmToNotchMm
  const aft = m.notches.back.sleeveUnderarmToNotchMm
  const intervals = [fore, m.capMm - fore - aft, aft]
  const p = pieces['diana.sleeve'].points
  const center = [(p.wristLeft.x + p.wristRight.x)/2, (p.wristLeft.y + p.wristRight.y)/2]
  assert.ok(Math.abs(p.wristLeft.y - p.wristRight.y) < 1e-6)
  const points = [xy(p.wristLeft), xy(p.wristRight)]
  let start = 0
  for (const [i,v] of intervals.entries()) {
    for (let j = 0; j <= 64; j++) {
      const arc = start + v*j/64
      // The default native cubic walk can miss the last fractional sampling step.
      const p = i === 0 && j === 0 ? cap.start() : i === 2 && j === 64 ? cap.end()
        : (cap.shiftAlong(arc) ?? cap.shiftAlong(arc,100) ?? cap.reverse().shiftAlong(m.capMm-arc,100))
      assert.ok(p, `Missing cap sample at setting ${step}, interval ${i}, sample ${j}, arc ${start + v*j/64} of ${m.capMm}`)
      points.push(xy(p))
    }
    start += v
  }
  return { signature, intervals, nominalFromLength: 1000 * (m.capMm/m.armholeMm - 1),
    points: points.map(([x, y]) => [x - center[0], y - center[1]]) }
}

export function errors(a, b) {
  const interval = Math.max(...a.intervals.map((v, i) => Math.abs(v-b.intervals[i])))
  const outline = Math.max(...a.points.map(([x,y],i) => Math.hypot(x-b.points[i][0], y-b.points[i][1])))
  return { interval, outline, maximum: Math.max(interval, outline) }
}

export function classify(steps, drafts) {
  const futures = new Map()
  for (const step of steps) {
    const future = drafts[step + 20]
    if (!futures.has(future.signature)) futures.set(future.signature, step)
  }
  const reps = [...futures.values()]
  let diameter = 0, radius = Infinity, witness = null, center = null
  for (const a of reps) {
    let worst = 0
    for (const b of reps) {
      const e = errors(drafts[a+20], drafts[b+20])
      worst = Math.max(worst, e.maximum)
      if (e.maximum > diameter) {
        diameter = e.maximum
        witness = { sourceSteps: [a,b], ...e }
      }
    }
    if (worst < radius) { radius = worst; center = a }
  }
  return { signature: createHash('sha256').update(drafts[steps[0]].signature).digest('hex'),
    steps, distinctFutures: reps.length, diameter, radius, center, witness }
}

function run() {
  const rows = []
  for (const scale of [0.95, 1.05]) {
    for (const [shape, settings] of Object.entries(heldOutShapes)) {
      const drafts = Array.from({length: 101}, (_, i) => output(scale, settings, i))
      const classes = new Map()
      for (let step=0; step<=80; step++) {
        const signature = drafts[step].signature
        if (!classes.has(signature)) classes.set(signature, [])
        classes.get(signature).push(step)
      }
      for (const steps of classes.values()) rows.push({scale, shape, ...classify(steps, drafts)})
    }
  }
  console.log(JSON.stringify({ design: 'Diana', version: '4.10.2', shapes: heldOutShapes, rows,
    stepUnits: '0.1 percentage point', editSteps: 20, toleranceMm: 3 }))
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) run()
