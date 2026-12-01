// Can the complete source-body edit menu identify a later edit on another body?
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { output, errors } from './test_diana_edit_identifiability.mjs'

const [archiveDirectory, destination, mode] = process.argv.slice(2)
assert.ok(mode === undefined || ["--probe-study","--held-out","--branch-transfer","--transfer-locations","--trace-audit","--paired-trace-ceiling"].includes(mode))
const registered = [
  ['0.96-narrowArm','666f64e0ab562c3496133338ac91feb12baa89df858a3c494cb75c74c8b5a83c'],
  ['1.015-wideArm','570ea728813fa014b0176e7fa301f25d3f2ba68e07856f84bbb681f851ad6e01'],
  ['1.04-deepChest','e367fada50efc32094f40191f022dbe7c85411ac17e1747e36cf480b7a2e0850'],
  ['1.055-deepChest','dcfed059da7d4d406db75dcb57b0b2a9aa600a736b454813ea0c13223e85625d'],
]
const sha = text => createHash('sha256').update(text).digest('hex')
const requests = [-20,-10,10,20]
const steps = Array.from({length:241}, (_,i)=>20+i/4)

const heldOutSteps=steps.slice(1).map(s=>s-0.125)

function openBody([name, digest]) {
  const bytes = readFileSync(join(archiveDirectory,'reference-cells-'+name+'.json'))
  assert.equal(sha(bytes),digest)
  const chart = JSON.parse(bytes)
  assert.deepEqual(chart.menu,requests)
  const states = new Map()
  const drafts = new Map()
  function register(step) {
    if (states.has(step)) return
    const cell = chart.cells.find(c=>c.lo===step && c.hi===step)
      ?? chart.cells.find(c=>c.lo<step && step<c.hi)
    assert.ok(cell)
    states.set(step,cell)
  }
  for (const step of [...steps,...heldOutSteps]) register(step)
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
  return {states, draft, verify: replay, name, register, boundaries:chart.cells.filter(c=>c.lo===c.hi).map(c=>c.lo)}
}

function observation(source,target,step,probes) {
  const a=source.states.get(step), b=target.states.get(step)
  return [a.source,b.source,...probes.map(i=>a.futures[i])].join('.')
}

const distances=new WeakMap()
function distance(target,a,b) {
  if (!distances.has(target)) distances.set(target,new Map())
  const cache=distances.get(target)
  const key=[a,b].map(s=>target.states.get(s).futures.join('.')).sort().join(':')
  if (cache.has(key)) return cache.get(key)
  let maximum=0
  for (const [i,q] of requests.entries()) {
    const x=target.states.get(a).futures[i], y=target.states.get(b).futures[i]
    if (x!==y) maximum=Math.max(maximum, errors(target.draft(a+q,x),target.draft(b+q,y)).maximum)
  }
  cache.set(key,maximum)
  return maximum
}

function analyze(source, target, probes, plans=null, training=steps) {
  const groups = new Map()
  for (const step of training) {
    const b=target.states.get(step)
    const key=observation(source,target,step,probes)
    if (!groups.has(key)) groups.set(key,new Map())
    groups.get(key).set(b.futures.join('.'),step)
  }
  let worst=0, witness=null, ambiguous=0, separated=0
  let largestRadius=0, failingCells=0, radiusWitness=null
  let twoSymbolsFailed=0, worstAfterBit=0
  for (const [observationKey,g] of groups) {
    if (g.size<2) {
      if (plans) plans.set(observationKey,[...g.values()])
      continue
    }
    ambiguous++
    const members=[...g.values()]
    let diameter=0
    const pairCosts=members.map(()=>members.map(()=>0))
    const costs=members.map(()=>0)
    const farthest=members.map(()=>null)
    for (let i=0;i<members.length;i++) for (let j=0;j<i;j++) {
      const a=members[i], b=members[j]
      for (const [k,u] of requests.entries()) {
        const x=target.states.get(a).futures[k], y=target.states.get(b).futures[k]
        if (x===y) continue
        const d=errors(target.draft(a+u,x),target.draft(b+u,y))
        diameter=Math.max(diameter,d.maximum)
        pairCosts[i][j]=pairCosts[j][i]=Math.max(pairCosts[i][j],d.maximum)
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
    if (radius>3+1e-7) {
      failingCells++
      let bestRadius=Infinity, centers=null
      for (let i=0;i<members.length;i++) for (let j=0;j<i;j++) {
        const r=Math.max(...members.map((_,k)=>Math.min(pairCosts[i][k],pairCosts[j][k])))
        if (r<bestRadius) { bestRadius=r; centers=[i,j] }
      }
      // The extra author bit selects either executable state once for the whole menu.
      for (const i of centers) target.verify(members[i])
      if (plans) plans.set(observationKey,centers.map(i=>members[i]))
      worstAfterBit=Math.max(worstAfterBit,bestRadius)
      if (bestRadius>3+1e-7) twoSymbolsFailed++
    } else {
      if (plans) plans.set(observationKey,[members[costs.indexOf(radius)]])
      worstAfterBit=Math.max(worstAfterBit,radius)
    }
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
    optional_bit_worst_mm:worstAfterBit,cells_failing_with_optional_bit:twoSymbolsFailed,
    cells_without_3mm_native_representative:failingCells,radius_witness:radiusWitness,grid_settings:training.length,
    observation_groups:groups.size,multiple_target_menus:ambiguous,groups_above_6mm:separated,
    worst_target_separation_mm:worst,lower_bound_mm:worst/2,witness}
}

function replay(source,target,probes,training=steps,test=heldOutSteps,lookup=null) {
  const plans=new Map(), histories=new Map()
  analyze(source,target,probes,plans,training)
  for (const s of training) {
    const k=observation(source,target,s,probes)
    const centers=plans.get(k)
    if (!histories.has(k)) histories.set(k,[])
    const costs=centers.map(center=>distance(target,s,center))
    histories.get(k).push([s,costs.indexOf(Math.min(...costs))])
  }
  let span=null
  if (mode==='--trace-audit') {
    // Native outputs change at body-chart boundaries. A nearest-source bit changes at a
    // midpoint of adjacent, differently labelled settings within its observation group.
    const breaks=new Set([...source.boundaries,...target.boundaries])
    for (const examples of histories.values()) {
      for (let i=1;i<examples.length;i++) {
        if (examples[i-1][1]!==examples[i][1]) breaks.add((examples[i-1][0]+examples[i][0])/2)
      }
    }
    const edges=[...breaks].sort((x,y)=>x-y)
    span=new Map(edges.map(s=>[s,0]))
    for (let i=1;i<edges.length;i++) {
      const l=edges[i-1],r=edges[i],mid=(l+r)/2
      if (mid!==l && mid!==r) span.set(mid,r-l)
    }
    test=[...span.keys()]
    for (const s of test) { source.register(s); target.register(s) }
  }
  let missingSpan=0,errorSpan=0,firstMissing=null
  let missing=0,passed=0,requestedBit=0,worst=0,worstStep=null
  let oraclePassed=0,oracleWorst=0,choiceErrors=0
  for (const s of test) {
    const k=observation(source,target,s,probes), centers=plans.get(k)
    if (!centers) { missing++; missingSpan+=span?.get(s)??0; firstMissing??=s; continue }
    // The writer knows nominal ease and chooses the closest observed setting; ties go lower.
    const examples=histories.get(k)
    const exact=lookup ? examples.find(([x])=>x===lookup(s)) : null
    if (lookup) assert.ok(exact, "Branch representative has a different observation")
    const [,symbol]=exact ?? examples.reduce((a,b)=>Math.abs(a[0]-s)<=Math.abs(b[0]-s)?a:b)
    const actual=distance(target,s,centers[symbol])
    if (actual>3+1e-7) {
      errorSpan+=span?.get(s)??0
      if (!span) for (const body of [source,target]) for (const step of [s,centers[symbol]]) body.verify(step)
    }
    const oracle=Math.min(...centers.map(c=>distance(target,s,c)))
    if (centers.length===2) requestedBit++
    if (actual<=3+1e-7) passed++
    if (oracle<=3+1e-7) oraclePassed++
    if (actual>3+1e-7 && oracle<=3+1e-7) choiceErrors++
    oracleWorst=Math.max(oracleWorst,oracle)
    if (actual>worst) { worst=actual; worstStep=[s,centers[symbol]] }
  }
  if (firstMissing!==null) for (const body of [source,target]) body.verify(firstMissing)
  if (worstStep) for (const body of [source,target]) for (const s of worstStep) body.verify(s)
  return {source:source.name,target:target.name,source_menu:probes.length===4,test:test.length,
    unseen_observation:missing,extra_bit_queries:requestedBit,passed,worst_mm:worst,oracle_passed:oraclePassed,
    oracle_worst_mm:oracleWorst,wrong_symbol_failures:choiceErrors,
    ...(span?{missing_fraction:missingSpan/60,error_fraction:errorSpan/60}: {})}
}

const bodies=registered.map(openBody), rows=[]
for (const a of bodies) for (const b of bodies) if (a!==b) {
  if (mode==='--transfer-locations' || mode==='--trace-audit') {
    // Neither donor participates in the receiving pair. Freeze the query budget on the donors.
    const donors=bodies.filter(body=>body!==a && body!==b)
    const edges=[...new Set(donors.flatMap(body=>body.boundaries))].sort((x,y)=>x-y)
    const donor=[...new Set([...edges,...edges.slice(1).map((x,i)=>(x+edges[i])/2)])].sort((x,y)=>x-y)
    const budget=donor.length
    const uniform=Array.from({length:budget},(_,i)=>20+60*i/(budget-1))
    const adaptive=Array.from({length:Math.ceil(budget/4)},(_,i)=>20+60*i/(Math.ceil(budget/4)-1))
    const signatures=new Map()
    function query(step) {
      for (const body of [a,b]) body.register(step)
      const key=[a,b].flatMap(body=>{
        const state=body.states.get(step)
        return [state.source,...state.futures]
      }).join('.')
      signatures.set(step,key)
    }
    adaptive.forEach(query)
    while (adaptive.length<budget) {
      let best=-1, index=-1
      for (let i=1;i<adaptive.length;i++) {
        const l=adaptive[i-1], r=adaptive[i]
        const priority=(r-l)*(signatures.get(l)===signatures.get(r)?1:4)
        if (priority>best) { best=priority; index=i }
      }
      const s=(adaptive[index-1]+adaptive[index])/2
      query(s)
      adaptive.splice(index,0,s)
    }
    assert.equal(signatures.size,budget)
    const test=steps.slice(1).map(x=>x-0.25*0.61803398875)
    for (const s of [...uniform,...donor,...test]) { a.register(s); b.register(s) }
    for (const [arm,train] of [['disjoint',donor],['uniform',uniform],['adaptive',adaptive]]) {
      for (const probes of [[],[0,1,2,3]]) {
        rows.push({...replay(a,b,probes,train,test),arm,training:budget,donors:donors.map(x=>x.name).join('+')})
      }
    }
    continue
  }
  if (mode==='--branch-transfer' || mode==='--paired-trace-ceiling') {
    const boundaries=[...new Set([...a.boundaries,...b.boundaries])].sort((x,y)=>x-y)
    const mid=(x,y)=>x+(y-x)/2
    const chart=[...new Set([...boundaries,...boundaries.slice(1).map((x,i)=>mid(boundaries[i],x))])].sort((x,y)=>x-y)
    const uniform=chart.map((_,i)=>20+60*i/(chart.length-1))
    const test=steps.slice(1).map(x=>x-0.25*0.38196601125)
    const lookup=s=>{
      const i=boundaries.findIndex(x=>x>=s)
      return boundaries[i]===s ? s : mid(boundaries[i-1],boundaries[i])
    }
    for (const x of [...uniform,...chart,...test]) { a.register(x); b.register(x) }
    for (const probes of [[],[0,1,2,3]]) {
      if (mode==='--paired-trace-ceiling') {
        rows.push(analyze(a,b,probes,null,chart))
        continue
      }
      for (const [arm,train,choose] of [['uniform',uniform,null],['branch_nearest',chart,null],['branch',chart,lookup]]) {
        rows.push({...replay(a,b,probes,train,test,choose),arm,training:train.length})
      }
    }
    continue
  }
  const menus=mode==='--probe-study' ? [[],[0],[1],[2],[3],[0,1,2,3]] : [[],[0,1,2,3]]
  for (const probes of menus) rows.push(mode==="--held-out" ? replay(a,b,probes) : analyze(a,b,probes))
}
writeFileSync(destination,JSON.stringify(rows,null,2),{flag:'wx'})
