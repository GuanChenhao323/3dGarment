// Count indistinguishable source histories and whether one legal source state serves the entire group.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { output } from './test_diana_edit_identifiability.mjs'
import { grade } from './test_diana_outline_transfer.mjs'

const {scale,shape,rows,menu,useSourceMeasure}=JSON.parse(readFileSync(process.argv[2],'utf8'))
assert.ok(useSourceMeasure)
const shapes=new Map(), distances=new Map()
function paper(step) {
  if (!shapes.has(step)) {
    const r=output(scale,heldOutShapes[shape],step), points=r.points.map(([x,y])=>({x,y}))
    shapes.set(step,{wrists:points.slice(0,2).map(p=>({...p,x:p.x+10*Math.sign(p.x)})),
      cap:[0,1,2].map(i=>points.slice(2+i*65,2+(i+1)*65))})
  }
  return shapes.get(step)
}
function discrepancy(a,b) {
  const key=[Math.min(a,b),Math.max(a,b)].join('/')
  if (!distances.has(key)) {
    let largest={mm:0,request:0}
    for (const u of [0,...menu]) {
      const g=grade(paper(a+u),paper(b+u)), mm=Math.max(g.outlineError,g.segmentError)
      if (mm>largest.mm) largest={mm,request:u}
    }
    distances.set(key,largest)
  }
  return distances.get(key)
}
const tested=rows.filter(r=>r.admissible && r.kind!=='redistribution')
const results=[]
for (const measure of ['chord10','chord1','tape10','tape1']) for (const uncertainty of [false,true]) {
  const groups=new Map()
  for (const r of tested) {
    assert.ok(r.observedGeometry && Number.isInteger(r.state))
    for (const q of r.measure[measure]) {
      if (!uncertainty && q.bias!==0) continue
      const key=[r.observedGeometry,r.state,q.reading].join('/')
      if (!groups.has(key)) groups.set(key,[])
      groups.get(key).push({kind:r.kind,step:r.step,bias:q.bias,pass:q.all})
    }
  }
  const diagnoses=[]
  for (const [key,histories] of groups) {
    const settings=[...new Set(histories.map(h=>h.step))]
    let pair=null, diameter=0, center=settings[0], radius=Infinity
    for (const a of settings) {
      let worst=0
      for (const b of settings) {
        const d=discrepancy(a,b)
        worst=Math.max(worst,d.mm)
        if (d.mm>diameter) { diameter=d.mm; pair={a,b,...d} }
      }
      if (worst<radius) { center=a;radius=worst }
    }
    diagnoses.push({key,histories,diameter,pair,center,radius})
  }
  const wrong=diagnoses.flatMap(g=>g.histories.filter(h=>h.kind==='substitution'&&!h.pass)
    .map(h=>({step:h.step,bias:h.bias,covered:g.radius<=3,conflict:g.diameter>6})))
  results.push({measure,uncertainty,groups:diagnoses.length,indistinguishable:diagnoses.filter(g=>g.diameter>6).length,
    noNativeCenter:diagnoses.filter(g=>g.radius>3).length,worst:diagnoses.reduce((a,b)=>a.diameter>b.diameter?a:b),
    wrongSubstitutions:wrong.length,wrongWithCommonNative:wrong.filter(x=>x.covered).length,
    wrongInConflict:wrong.filter(x=>x.conflict).length})
}
console.log(JSON.stringify({scale,shape,menu,results}))
