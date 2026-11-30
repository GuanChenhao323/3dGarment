// Replay published cut geometry without the fitter's iteration recorder.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { errors, output } from './test_diana_edit_identifiability.mjs'

const archive = JSON.parse(readFileSync(process.argv[2], 'utf8'))
const { scale, shape, rules, cells, tested } = archive
const cache = new Map(), cuts = new Map()
function at(step) {
  if (!cache.has(step)) {
    const draft = output(scale, heldOutShapes[shape], step)
    const id = createHash('sha256').update(draft.signature).digest('hex')
    cache.set(step, id)
    if (!cuts.has(id)) cuts.set(id, draft)
  }
  return cache.get(step)
}
for (const cell of cells) {
  const step = (cell.lo + cell.hi)/2
  assert.equal(at(step), cell.source)
  assert.equal(at(step+20), cell.future)
}
function verify(step, cell) {
  const {common,split} = rules[cell.source]
  const ask = Boolean(split && split.radius <= 3)
  const left = ask && (step < split.threshold || (step === split.threshold && split.equalityLeft))
  const id = ask ? (left ? split.left : split.right) : common.id
  const error = errors(cuts.get(cell.future), cuts.get(id)).maximum
  const limit = ask ? split.radius : common.radius
  assert.ok(error <= limit + 1e-9, 'Returned edit outside its fitted error radius')
  return {ask, error}
}
for (const cell of cells) verify((cell.lo+cell.hi)/2, cell)
for (const row of tested) {
  const {step} = row
  const cell = cells.find(c => c.lo === step && c.hi === step) ?? cells.find(c => c.lo < step && step < c.hi)
  assert.equal(at(step), cell.source)
  assert.equal(at(step+20), cell.future)
  const replay = verify(step, cell)
  assert.equal(replay.ask, row.ask)
  assert.ok(Math.abs(row.error-replay.error)<1e-6)
}
console.log(JSON.stringify({scale, shape, cells:cells.length, tested:tested.length,
  asked:tested.filter(r => r.ask).length, passed:tested.filter(r => r.error<=3).length}))
