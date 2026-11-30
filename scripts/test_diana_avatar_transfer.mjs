// Can the complete source-body edit menu identify a later edit on another body?
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { output, errors } from './test_diana_edit_identifiability.mjs'

const [archiveDirectory, destination, mode] = process.argv.slice(2)
assert.ok(mode === undefined || mode === "--probe-study")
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
  const verified = new Set()
  function verify(step) {
    if (verified.has(step)) return
    const s = states.get(step)
    for (const [index,u] of [0,...requests].entries()) {
      const native = output(chart.scale, heldOutShapes[chart.shape], step+u)
      assert.equal(sha(native.signature),index===0 ? s.source : s.futures[index-1])
    }
  }
  function replay(step) {
    verify(step)
    verified.add(step)
  }
  return {states, draft, verify: replay, name}
}

function analyze(source, target, probes) {
  const groups = new Map()
  for (const step of steps) {
    const a=source.states.get(step), b=target.states.get(step)
    const key=[a.source,b.source,...probes.map(i=>a.futures[i])].join('.')
    if (!groups.has(key)) groups.set(key,new Map())
    groups.get(key).set(b.futures.join('.'),step)
  }
  let worst=0, witness=null, ambiguous=0, separated=0
  let largestRadius=0, failingCells=0, radiusWitness=null
  for (const g of groups.values()) {
    if (g.size<2) continue
    ambiguous++
    const members=[...g.values()]
    let diameter=0
    const costs=members.map(()=>0)
    const farthest=members.map(()=>null)
    for (let i=0;i<members.length;i++) for (let j=0;j<i;j++) {
      const a=members[i], b=members[j]
      for (const [k,u] of requests.entries()) {
        const x=target.states.get(a).futures[k], y=target.states.get(b).futures[k]
        if (x===y) continue
        const d=errors(target.draft(a+u,x),target.draft(b+u,y))
        diameter=Math.max(diameter,d.maximum)
        if (d.maximum>costs[i]) { costs[i]=d.maximum; farthest[i]=[b,u] }
        if (d.maximum>costs[j]) { costs[j]=d.maximum; farthest[j]=[a,u] }
        if (d.maximum>worst) {
          worst=d.maximum
          witness={a,b,request:u,interval_mm:d.interval,outline_mm:d.outline}
        }
      }
    }
    if (diameter>6+1e-7) separated++
    const radius=Math.min(...costs)
    if (radius>3+1e-7) failingCells++
    if (radius>largestRadius) {
      largestRadius=radius
      const i=costs.indexOf(radius)
      radiusWitness={a:members[i],b:farthest[i][0],request:farthest[i][1]}
    }
  }
  // Redraft both extremes on both systems of measurements, including actual probe responses.
  for (const w of [witness,radiusWitness].filter(Boolean)) {
    for (const body of [source,target]) for (const h of [w.a,w.b]) body.verify(h)
    const sa=source.states.get(w.a), sb=source.states.get(w.b)
    assert.equal(sa.source,sb.source)
    for (const i of probes) assert.equal(sa.futures[i],sb.futures[i])
    assert.equal(target.states.get(w.a).source,target.states.get(w.b).source)
  }
  return {source:source.name,target:target.name,source_menu:probes.length===requests.length,
    probes:probes.map(i=>requests[i]),worst_native_radius_mm:largestRadius,
    cells_without_3mm_native_representative:failingCells,radius_witness:radiusWitness,grid_settings:steps.length,
    observation_groups:groups.size,multiple_target_menus:ambiguous,groups_above_6mm:separated,
    worst_target_separation_mm:worst,lower_bound_mm:worst/2,witness}
}

const bodies=registered.map(openBody), rows=[]
for (const a of bodies) for (const b of bodies) if (a!==b) {
  const menus=mode==='--probe-study' ? [[],[0],[1],[2],[3],[0,1,2,3]] : [[],[0,1,2,3]]
  for (const probes of menus) rows.push(analyze(a,b,probes))
}
writeFileSync(destination,JSON.stringify(rows,null,2),{flag:'wx'})
