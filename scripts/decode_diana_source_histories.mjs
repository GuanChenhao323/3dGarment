// Infer an executable source history from a received cap, a state mark and a rounded source measurement.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { output } from './test_diana_edit_identifiability.mjs'
import { grade } from './test_diana_outline_transfer.mjs'

const bytes=readFileSync(process.argv[2])
const {scale,shape,policies,cells,menu}=JSON.parse(bytes)
assert.deepEqual(menu,[-20,-10,10,20])
const hash=s=>createHash('sha256').update(s).digest('hex')
const steps=new Map(), drafts=new Map()
function at(step,expected) {
  if (expected && drafts.has(expected)) return drafts.get(expected)
  if (!steps.has(step)) {
    const raw=output(scale,heldOutShapes[shape],step), id=hash(raw.signature)
    const points=raw.points.map(([x,y])=>({x,y}))
    const cap=[0,1,2].map(i=>points.slice(2+65*i,2+65*(i+1)))
    const tape=cap.reduce((sum,s)=>sum+s.slice(1).reduce((v,p,i)=>v+Math.hypot(p.x-s[i].x,p.y-s[i].y),0),0)
    drafts.set(id,{id,cap,wrists:points.slice(0,2),tape,visible:hash(JSON.stringify(cap))})
    steps.set(step,id)
  }
  const id=steps.get(step)
  if (expected) assert.equal(id,expected)
  return drafts.get(id)
}
function bitFor(id,step) {
  const bit=policies[id].bins.findIndex(b=>b.threshold===null || step<b.threshold ||
    (step===b.threshold && b.equalityLeft))
  assert.ok(bit===0 || bit===1)
  return bit
}
const histories=new Map()
function history(ids) {
  const key=ids.join('|')
  if (!histories.has(key)) histories.set(key,{key,ids})
  return histories.get(key)
}
// Calibrate before constructing any test query. Donor and edited cap functions share the same branch trace.
const bank=cells.map(c=>{
  const source=at(c.step,c.source)
  c.futures.forEach((id,i)=>at(c.step+menu[i],id))
  const donors=new Set([source.visible])
  for (const i of [0,3]) {
    const u=menu[i]
    const inside=c.lo===c.hi ? c.step+u>=20 && c.step+u<=80 : c.hi+u>20 && c.lo+u<80
    if (inside) donors.add(drafts.get(c.futures[i]).visible)
  }
  return {source,donors,bit:bitFor(c.source,c.step),h:history([c.source,...c.futures])}
})
// Both proposals keep the received wrist positions; for later edits only the native wrist displacement matters.
// Translating both wrists by the same independently chosen widening leaves every discrepancy invariant.
const zero=[{x:0,y:0},{x:0,y:0}]
const shapeCosts=new Map(), costs=new Map()
function capError(a,b) {
  if (a===b) return 0
  const k=[a,b].sort().join('/')
  if (!shapeCosts.has(k)) {
    const g=grade({cap:drafts.get(a).cap,wrists:zero},{cap:drafts.get(b).cap,wrists:zero})
    shapeCosts.set(k,Math.max(g.segmentError,g.outlineError))
  }
  return shapeCosts.get(k)
}
function loss(a,b) {
  if (a.key===b.key) return 0
  const k=[a.key,b.key].sort().join('/')
  if (!costs.has(k)) {
    const sa=drafts.get(a.ids[0]), sb=drafts.get(b.ids[0])
    let error=0
    for (let i=0;i<a.ids.length;i++) {
      error=Math.max(error,capError(a.ids[i],b.ids[i]))
      const wa=drafts.get(a.ids[i]).wrists, wb=drafts.get(b.ids[i]).wrists
      for (let j=0;j<2;j++) error=Math.max(error,Math.hypot(
        wa[j].x-sa.wrists[j].x-(wb[j].x-sb.wrists[j].x),wa[j].y-sa.wrists[j].y-(wb[j].y-sb.wrists[j].y)))
    }
    costs.set(k,error)
  }
  return costs.get(k)
}
if (['--coding-table','--coding-geometry'].includes(process.argv[3])) {
  const entries=[...histories.values()], index=new Map(entries.map((h,i)=>[h.key,i]))
  const candidates=bank.map(c=>({id:index.get(c.h.key),bit:c.bit,tape:c.source.tape}))
  const losses=entries.map(a=>entries.map(b=>loss(a,b)))
  // The author can select a code by looking up the drafting cell, before any later edit or damage.
  const midpoints=[]
  for (let step=20.5;step<80;step++) {
    const c=cells.findIndex(c=>c.lo===step && c.hi===step)
    const row=c>=0?c:cells.findIndex(c=>c.lo<step && step<c.hi)
    assert.ok(row>=0)
    const src=at(step), h=history([src.id,...menu.map(u=>at(step+u).id)])
    assert.equal(index.get(h.key),candidates[row].id)
    const points=candidates[row]
    assert.equal(points.bit,bitFor(src.id,step))
    midpoints.push({step,id:points.id,bit:points.bit,tape:src.tape})
  }
  const extra={}
  if(process.argv[3]==='--coding-geometry') {
    extra.geometries=Object.fromEntries([...drafts].map(([id,p])=>[id,{cap:p.cap,wrists:p.wrists}]))
    extra.sequences=entries.map(h=>h.ids)
  }
  console.log(JSON.stringify({scale,shape,menu,archive:hash(bytes),cells:candidates,losses,midpoints,...extra}))
  process.exitCode=0
} else {
const decisions=new Map()
function decode(visible,bit,reading,mode) {
  const key=[mode,mode==='two'?visible:'',bit,reading].join('/')
  if (!decisions.has(key)) {
    const feasible=new Set()
    for (const c of bank) if (c.bit===bit && Math.abs(c.source.tape-reading)<=1.5 &&
        (mode==='any' || c.donors.has(visible))) feasible.add(c.h)
    let center=null, radius=Infinity
    for (const h of feasible) {
      const r=Math.max(...Array.from(feasible,t=>loss(h,t)))
      if (r<radius) {center=h;radius=r}
    }
    decisions.set(key,{center,radius,feasible})
  }
  return decisions.get(key)
}
const rows=[]
for (let step=20.5;step<80;step++) {
  const source=at(step), truth=history([source.id,...menu.map(u=>at(step+u).id)])
  const bit=bitFor(source.id,step)
  for (const [kind,donorStep] of [['intact',step],['swap2',step<=60?step+20:step-20],['swap1',step<=70?step+10:step-10]]) {
    const donor=at(donorStep)
    for (const bias of [-1,0,1]) for (const mode of ['any','two']) {
      const reading=Math.round(source.tape+bias), d=decode(donor.visible,bit,reading,mode)
      const covered=d.feasible.has(truth), error=d.center?loss(d.center,truth):null
      if (kind!=='swap1' || mode==='any') assert.ok(covered)
      if (covered) assert.ok(error<=d.radius+1e-8)
      rows.push({step,kind,bias,mode,reading,count:d.feasible.size,covered,
        radius:d.center?d.radius:null,error,accepted:d.radius<=3,pass:error!==null && error<=3})
    }
  }
}
console.log(JSON.stringify({scale,shape,menu,archive:hash(bytes),rows}))
}
