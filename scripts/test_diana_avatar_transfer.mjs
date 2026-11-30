// Can the complete source-body edit menu identify a later edit on another body?
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { output, errors } from './test_diana_edit_identifiability.mjs'

const [archiveDirectory, destination] = process.argv.slice(2)
const registered = [
  ['0.96-narrowArm','666f64e0ab562c3496133338ac91feb12baa89df858a3c494cb75c74c8b5a83c'],
  ['1.015-wideArm','570ea728813fa014b0176e7fa301f25d3f2ba68e07856f84bbb681f851ad6e01'],
  ['1.04-deepChest','e367fada50efc32094f40191f022dbe7c85411ac17e1747e36cf480b7a2e0850'],
  ['1.055-deepChest','dcfed059da7d4d406db75dcb57b0b2a9aa600a736b454813ea0c13223e85625d'],
]
const sha = text => createHash('sha256').update(text).digest('hex')
const requests = [-20,-10,10,20]
const steps = Array.from({length:241}, (_,i)=>20+i/4)

function openBody([name, digest]) {
  const bytes = readFileSync(join(archiveDirectory,'reference-cells-'+name+'.json'))
  assert.equal(sha(bytes),digest)
  const chart = JSON.parse(bytes)
  assert.deepEqual(chart.menu,requests)
  const states = new Map()
  const drafts = new Map()
  for (const step of steps) {
    const cell = chart.cells.find(c=>c.lo===step && c.hi===step)
      ?? chart.cells.find(c=>c.lo<step && step<c.hi)
    assert.ok(cell)
    states.set(step,cell)
  }
  function draft(step, expected) {
    if (!drafts.has(expected)) {
      const native = output(chart.scale, heldOutShapes[chart.shape], step)
      assert.equal(sha(native.signature),expected)
      drafts.set(expected,native)
    }
    return drafts.get(expected)
  }
  function verify(step) {
    const s = states.get(step)
    for (const [index,u] of [0,...requests].entries()) {
      const native = output(chart.scale, heldOutShapes[chart.shape], step+u)
      assert.equal(sha(native.signature),index===0 ? s.source : s.futures[index-1])
    }
  }
  return {states, draft, verify, name}
}

function analyze(source, target, withMenu) {
  const groups = new Map()
  for (const step of steps) {
    const a=source.states.get(step), b=target.states.get(step)
    const key=[a.source,b.source,...(withMenu?a.futures:[])].join('.')
    if (!groups.has(key)) groups.set(key,new Map())
    groups.get(key).set(b.futures.join('.'),step)
  }
  let worst=0, witness=null, ambiguous=0, separated=0
  for (const g of groups.values()) {
    if (g.size<2) continue
    ambiguous++
    const members=[...g.values()]
    let diameter=0
    for (let i=0;i<members.length;i++) for (let j=0;j<i;j++) {
      const a=members[i], b=members[j]
      for (const [k,u] of requests.entries()) {
        const x=target.states.get(a).futures[k], y=target.states.get(b).futures[k]
        if (x===y) continue
        const d=errors(target.draft(a+u,x),target.draft(b+u,y))
        diameter=Math.max(diameter,d.maximum)
        if (d.maximum>worst) {
          worst=d.maximum
          witness={a,b,request:u,interval_mm:d.interval,outline_mm:d.outline}
        }
      }
    }
    if (diameter>6+1e-7) separated++
  }
  // Recompute both full observation histories for each reported strong witness.
  if (withMenu && worst>6+1e-7) {
    for (const b of [source,target]) for (const h of [witness.a,witness.b]) b.verify(h)
    const sa=source.states.get(witness.a),sb=source.states.get(witness.b)
    assert.equal(sa.source,sb.source)
    assert.deepEqual(sa.futures,sb.futures)
    assert.equal(target.states.get(witness.a).source,target.states.get(witness.b).source)
  }
  return {source:source.name,target:target.name,source_menu:withMenu,grid_settings:steps.length,
    observation_groups:groups.size,multiple_target_menus:ambiguous,groups_above_6mm:separated,
    worst_target_separation_mm:worst,lower_bound_mm:worst/2,witness}
}

const bodies=registered.map(openBody), rows=[]
for (const a of bodies) for (const b of bodies) if (a!==b) {
  for (const withMenu of [false,true]) rows.push(analyze(a,b,withMenu))
}
writeFileSync(destination,JSON.stringify(rows,null,2),{flag:'wx'})
