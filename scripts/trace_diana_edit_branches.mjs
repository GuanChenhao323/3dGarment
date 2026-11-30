// Locate program decisions in nominal ease, including the boundaries moved by the requested edit.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { registerHooks } from 'node:module'

const libraryHash = '8e0f75f0102fdb102fd0e93fdad6ddda1fb19d8bb0d824db71f427cabb986ca8'
const trace = []
globalThis.dianaEaseIteration = (length, armhole, target) => trace.push({ length, armhole, target })
registerHooks({ load(url, context, nextLoad) {
  const mod = nextLoad(url, context)
  if (!url.endsWith('/library/src/sleeve/index.mjs')) return mod
  const source = Buffer.from(mod.source).toString()
  assert.equal(createHash('sha256').update(source).digest('hex'), libraryHash)
  const needle = '\n      delta = sleevecapDelta(store)\n'
  assert.equal(source.split(needle).length, 2)
  const log = "globalThis.dianaEaseIteration(store.pget('sleevecapLength'), store.pget('frontArmholeLength', 250) + store.pget('backArmholeLength', 250), store.pget('sleevecapTarget'))"
  return { ...mod, source: source.replace(needle, needle + '      ' + log + '\n') }
} })

const { heldOutShapes } = await import('./probe_diana_notch_ease.mjs')
const { output, errors } = await import('./test_diana_edit_identifiability.mjs')
const scale = Number(process.argv[2] ?? 1.05)
const shape = process.argv[3] ?? 'narrowArm'
assert.ok(scale > 0 && shape in heldOutShapes)
const hash = s => createHash('sha256').update(s).digest('hex')
const nativeCache = new Map(), futureCuts = new Map()

function native(step) {
  if (nativeCache.has(step)) return nativeCache.get(step)
  trace.length = 0
  const draft = output(scale, heldOutShapes[shape], step)
  assert.ok(trace.length > 0)
  const boundaries = []
  for (const {length, armhole, target} of trace) {
    assert.ok(Math.abs(target - armhole * (1 + step/1000)) < 1e-8)
    const lengths = [length-2, length+2, ...[-0.1,-0.02,0,0.02,0.1].map(z => length*(1-z))]
    for (const v of lengths) boundaries.push(1000 * (v/armhole - 1))
  }
  const id = hash(draft.signature)
  if (!futureCuts.has(id)) futureCuts.set(id, draft)
  const result = { id, boundaries }
  nativeCache.set(step, result)
  return result
}

function association(step) {
  return { source: native(step).id, future: native(step+20).id }
}

// A boundary from a later pass is relevant only along a trace reaching that pass.
// Partition both sides recursively, treating boundaries within 1e-9 grid units as coincident.
const edges = new Set([0, 80]), stack = [[0,80]]
const eps = 1e-9
while (stack.length) {
  const [a,b] = stack.pop(), m = (a+b)/2
  const boundaries = [...native(m).boundaries, ...native(m+20).boundaries.map(v => v-20)]
    .filter(v => v>a+eps && v<b-eps).sort((x,y) => x-y)
  const interior = []
  for (const t of boundaries) if (!interior.length || t - interior.at(-1) > eps) interior.push(t)
  if (!interior.length) continue
  const points = [a,...interior,b]
  for (const t of interior) edges.add(t)
  for (let j=1; j<points.length; j++) stack.push([points[j-1],points[j]])
}
const ordered = [...edges].sort((a,b) => a-b)
const cells = []
for (let i=0; i<ordered.length; i++) {
  const lo=ordered[i], hi=ordered[i+1]
  cells.push({lo, hi:lo, ...association(lo)})
  if (hi === undefined) break
  const own = association((lo+hi)/2)
  for (const f of [0.25,0.75]) assert.deepEqual(association(lo+(hi-lo)*f),own)
  cells.push({lo,hi,...own})
}

const bySource = new Map()
for (const cell of cells) {
  if (!bySource.has(cell.source)) bySource.set(cell.source, [])
  bySource.get(cell.source).push(cell)
}
function center(cells) {
  const ids = [...new Set(cells.map(c => c.future))]
  let id = null, radius = Infinity
  for (const a of ids) {
    const r = Math.max(...ids.map(b => errors(futureCuts.get(a), futureCuts.get(b)).maximum))
    if (r < radius) { radius = r; id = a }
  }
  return { id, radius }
}

const rules = {}
for (const [id, choices] of bySource) {
  const common = center(choices)
  let split = null
  if (common.radius > 3) {
    for (let i=1; i<choices.length; i++) {
      if (choices[i-1].future === choices[i].future) continue
      const l = center(choices.slice(0,i)), r = center(choices.slice(i))
      const radius = Math.max(l.radius,r.radius)
      if (!split || radius < split.radius) {
        const a = choices[i-1], b = choices[i]
        split = { threshold:(a.hi+b.lo)/2, equalityLeft:a.lo===a.hi, left:l.id, right:r.id, radius }
      }
    }
  }
  rules[id] = { common, split }
}

const tested = []
for (let step=0.25; step<80; step+=0.5) {
  const {source,future} = association(step)
  const cell = cells.find(c => c.lo===step && c.hi===step) ?? cells.find(c => c.lo<step && step<c.hi)
  assert.ok(cell && cell.source === source && cell.future === future)
  const {common,split} = rules[source]
  const ask = Boolean(split && split.radius <= 3)
  const left = ask && (step < split.threshold || (step === split.threshold && split.equalityLeft))
  const action = ask ? (left ? split.left : split.right) : common.id
  tested.push({step, ask, declared: ask || common.radius <= 3,
    commonError: errors(futureCuts.get(common.id),futureCuts.get(future)).maximum,
    error: errors(futureCuts.get(action),futureCuts.get(future)).maximum})
}
console.log(JSON.stringify({ libraryHash, scale, shape, units:'0.1 percentage point', boundaryMergeTolerance:eps,
  edges:ordered, cells, rules, tested }))
