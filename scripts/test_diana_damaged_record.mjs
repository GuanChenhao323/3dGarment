// Edit damaged incoming sleeves using one author-side bit, without the original geometry hash.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'
import { output } from './test_diana_edit_identifiability.mjs'
import { grade, uniform } from './test_diana_outline_transfer.mjs'
import { changeLength, editCrown, registeredRepair } from './test_diana_registered_repairs.mjs'

const bytes=readFileSync(process.argv[2]), archive=JSON.parse(bytes)
const {scale,shape,menu,policies}=archive
const useSourceMeasure = process.argv[3] === '--source-measure'
const hash=s=>createHash('sha256').update(s).digest('hex')
const cache=new Map()
function at(step) {
  if (!cache.has(step)) {
    const r=output(scale,heldOutShapes[shape],step), points=r.points.map(([x,y])=>({x,y}))
    const cap=[0,1,2].map(i=>points.slice(2+65*i,2+65*(i+1)))
    cache.set(step,{id:hash(r.signature),cap,wrists:points.slice(0,2)})
  }
  return cache.get(step)
}
const m=nativeSleeve(scale,0.02,heldOutShapes[shape]).measurements
const lower=[m.notches.front.bodiceUnderarmToNotchMm,m.notches.back.bodiceUnderarmToNotchMm]
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
const length=s=>s.slice(1).reduce((total,p,i)=>total+dist(p,s[i]),0)
const observed=(s,cap)=>({cap,wrists:s.wrists.map(p=>({...p,x:p.x+10*Math.sign(p.x)}))})
const anchors=cap=>[cap[0][0],cap[0].at(-1),cap[2][0],cap[2].at(-1)]
function witness(cap,method) {
  if (method==='surface') return cap.flatMap(uniform)
  return anchors(cap)
}
function dimensions(cap) {
  return {chord:dist(cap[0][0],cap[2].at(-1)),tape:cap.reduce((s,c)=>s+length(c),0)}
}
const bank=Object.entries(policies).map(([id,rule])=>{
  const sleeve=at(rule.common)
  assert.equal(sleeve.id,id)
  return {rule,anchors:anchors(sleeve.cap),surface:witness(sleeve.cap,'surface'),dimensions:dimensions(sleeve.cap)}
})
function match(incoming,method,candidates=bank) {
  const original=witness(incoming.cap,method)
  const points=method==='rounded'?original.map(p=>({x:Math.round(p.x),y:Math.round(p.y)})):original
  let best=Infinity, selected=null
  for (const donor of candidates) {
    const q=method==='surface'?donor.surface:donor.anchors
    const loss=points.reduce((s,p,i)=>s+(p.x-q[i].x)**2+(p.y-q[i].y)**2,0)/q.length
    if (loss < best-1e-10) { best=loss; selected=donor.rule }
    else if (Math.abs(loss-best)<=1e-10) selected=null
  }
  return selected
}

function evaluateMeasure(incoming,bit,sourceReading,truth,targets) {
  const lowerMismatch=[0,2].some((s,i)=>Math.abs(length(incoming.cap[s])-lower[i])>3)
  const measured=dimensions(incoming.cap), scores=new Map(), out={}
  for (const field of ['chord','tape']) for (const grid of [10,1]) {
    const results=[]
    for (const bias of [-1,0,1]) {
      const reading=grid*Math.round((sourceReading[field]+bias)/grid)
      const limit=grid/2+1
      const candidates=bank.filter(c=>Math.abs(c.dimensions[field]-reading)<=limit)
      const rule=match(incoming,'rounded',candidates)
      const flagged=lowerMismatch || Math.abs(measured[field]-reading)>limit
      if (!rule) {
        results.push({bias,reading,flagged,unresolved:true,all:false})
        continue
      }
      const selected=rule.bins[rule.bins.length===1?0:bit].center, key=[selected,flagged].join('/')
      if (!scores.has(key)) {
        const s=at(selected), repair={cap:flagged?s.cap:incoming.cap,wrists:incoming.wrists}
        const fixed=grade(repair,truth).pass
        const edits=menu.map((u,i)=>grade(transfer(repair,s,at(selected+u)),targets[i]).pass)
        scores.set(key,{repair:fixed,all:fixed && edits.every(Boolean)})
      }
      results.push({bias,reading,flagged,candidateCount:candidates.length,...scores.get(key)})
    }
    out[field+grid]=results
  }
  return out
}
const move=(p,a,b)=>({x:p.x+b.x-a.x,y:p.y+b.y-a.y})
function transfer(current,from,to) {
  return {cap:current.cap.map((s,i)=>{
    const a=uniform(from.cap[i]), b=uniform(to.cap[i])
    return uniform(s).map((p,j)=>move(p,a[j],b[j]))
  }),wrists:current.wrists.map((p,i)=>move(p,from.wrists[i],to.wrists[i]))}
}

function evaluate(incoming,bit,truth,targets) {
  // Only incoming coordinates, the printed bodice intervals and the bit enter matching and editing.
  const flagged=[0,2].some((s,i)=>Math.abs(length(incoming.cap[s])-lower[i])>3)
  const gradeAll=(repair,edited)=>{
    if (!repair?.cap) return {repair:false,all:false}
    const fixed=grade(repair,truth)
    const grades=edited.map((next,i)=>grade(next,targets[i]))
    return {repair:fixed.pass,all:fixed.pass && grades.every(g=>g.pass),
      edit:grades.map(g=>g.pass),worstMm:Math.max(fixed.outlineError,...grades.map(g=>g.outlineError??Infinity))}
  }
  const local=registeredRepair(incoming.cap,lower)
  const results={length:gradeAll({cap:local,wrists:incoming.wrists},menu.map(u=>({
    cap:editCrown(local,m.armholeMm*u/1000),wrists:incoming.wrists})))}
  for (const method of ['surface','anchors','rounded']) {
    const rule=match(incoming,method)
    for (const tagged of [false,true]) {
      const k=method+(tagged?'_bit':'_common')
      if (!rule) {results[k]={unresolved:true,repair:false,all:false};continue}
      const index=rule.bins.length===1?0:bit
      const step=tagged?rule.bins[index].center:rule.common
      const source=at(step)
      const repair={cap:flagged?source.cap:incoming.cap,wrists:incoming.wrists}
      results[k]=gradeAll(repair,menu.map(u=>transfer(repair,source,at(step+u))))
    }
  }
  return {flagged,results}
}

const rows=[]
for (let step=20.5;step<80;step++) {
  const source=at(step), rule=policies[source.id]
  assert.ok(rule && rule.bins.length<=2)
  const bit=rule.bins.findIndex(b=>b.threshold===null || step<b.threshold || (step===b.threshold && b.equalityLeft))
  assert.ok(bit===0 || bit===1)
  const truth=observed(source,source.cap)
  const targets=menu.map(u=>{const t=at(step+u);return observed(t,t.cap)})
  const cases=[{kind:'intact',cap:source.cap}]
  for (const side of [0,2]) for (const mm of [6,12,-6]) {
    const cap=[...source.cap]
    cap[side]=changeLength(source.cap[side],length(source.cap[side])+mm,true)
    cap[1]=changeLength(source.cap[1],length(source.cap[1])-mm,true)
    if (cap.every(Boolean)) {
      assert.ok(Math.abs(cap.reduce((v,c)=>v+length(c),0)-source.cap.reduce((v,c)=>v+length(c),0))<1e-4)
    }
    cases.push({kind:'redistribution',side,mm,cap:cap.every(Boolean)?cap:null})
  }
  const substitution=at(step<=60?step+20:step-20)
  cases.push({kind:'substitution',cap:substitution.id!==source.id?substitution.cap:null})
  for (const {cap,...meta} of cases) {
    const row={step,...meta,admissible:Boolean(cap)}
    if (cap) {
      const incoming=observed(source,cap)
      if (useSourceMeasure) {
        row.observedGeometry=hash(JSON.stringify(incoming))
        row.state=bit
        row.measure=evaluateMeasure(incoming,bit,dimensions(source.cap),truth,targets)
      }
      else Object.assign(row,evaluate(incoming,bit,truth,targets))
    }
    rows.push(row)
  }
}
console.log(JSON.stringify({scale,shape,archive:hash(bytes),menu,useSourceMeasure,rows}))
