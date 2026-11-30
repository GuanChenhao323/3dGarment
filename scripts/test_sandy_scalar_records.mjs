// Check a continuous gathering parameter against independently regenerated skirt and band contours.
import assert from 'node:assert/strict'
import {draft} from './probe_sandy_ambiguity.mjs'

const menu=[0,-40,-20,20,40], range=.2
const contourPoints=g=>Object.values(g).flatMap(ops=>ops.flatMap(op=>op.slice(1)))
const geometryKey=g=>JSON.stringify(Object.values(g).map(ops=>ops.map(op=>[op[0],op.length])))

function run(waist) {
  const declaredSpan=(waist+40)*range
  const k=Math.ceil(declaredSpan/6)
  const gs=new Set([0,1e-8,range,...Array.from({length:161},(_,i)=>i*range/160)])
  for(let i=1;i<k;i++) for(const delta of [-1e-9,0,1e-9]) gs.add(i*range/k+delta)
  const measured=new Map()
  function garment(w,g,extension) {
    const key=[w,g,extension].join('/')
    if(!measured.has(key)) {
      const d=draft(w,g,extension)
      measured.set(key,{skirt:d.skirtMm,band:d.bandMm,radial:d.radialMm,
        points:contourPoints(d.geometry),topology:geometryKey(d.geometry)})
    }
    return measured.get(key)
  }
  const summary=[]
  for(const protect of [false,true]) {
    let maxLength=0,maxOutline=0,maxHemError=0,typeWrong=0,passes=0
    for(const g of gs) {
      const index=Math.min(k-1,Math.floor(g*k/range))
      const center=(protect && g===0)?0:(index+.5)*range/k
      if((g===0)!==(center===0)) typeWrong++
      let err=0
      for(const delta of menu) {
        const w=waist+delta, truth=garment(w,g,25), decoded=garment(w,center,25)
        assert.equal(truth.topology,decoded.topology)
        const length=Math.max(Math.abs(truth.skirt-decoded.skirt),Math.abs(truth.band-decoded.band),
          w*Math.abs(g-center))
        const outline=Math.max(...truth.points.map(([x,y],i)=>Math.hypot(x-decoded.points[i][0],y-decoded.points[i][1])))
        // With fixed body and length option the native radial length is independent of gathering.
        const hemError=Math.abs(decoded.radial-garment(w,0,0).radial-25)
        maxHemError=Math.max(maxHemError,hemError)
        maxOutline=Math.max(maxOutline,outline)
        maxLength=Math.max(maxLength,length)
        err=Math.max(err,length,outline,hemError)
      }
      passes+=Number(err<=3)
    }
    summary.push({waist,rule:protect?'plain_separate':'geometry_only',states:k+Number(protect),
      fixed_bits:Math.ceil(Math.log2(k+Number(protect))),declared_span_mm:declaredSpan,
      settings:gs.size,geometry_pass:passes,wrong_construction:typeWrong,
      max_length_mm:maxLength,max_outline_bound_mm:maxOutline,max_hem_change_error_mm:maxHemError})
  }
  return summary
}
const all=[665,735,815,905].flatMap(run)
console.log(Object.keys(all[0]).join(','))
for(const row of all) console.log(Object.values(row).join(','))
