// Reconstruct an edited half-circle skirt with a short source mark and a measured, possibly changed waist edge.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {draft} from './probe_sandy_ambiguity.mjs'
import {measure} from './measure_sandy_cut.mjs'

const modes=['observed','type','equal_width','residue']
const menu=[0,-40,-20,20,40]
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v))

export function protocol(w,B) {
  const span=.2*w, bins=Math.ceil(.2*(w+40)/6), h=span/bins, E=B+.51
  const period=Math.floor(2*E/h)+2
  assert.ok((period-1)*h>2*E)
  const bits=Math.ceil(Math.log2(period+1))
  return {w,B,span,bins,h,E,period,bits,lowerBits:Math.ceil(Math.log2(Math.ceil(B*(w+40)/(3*w))))}
}

export function encode(p,a,mode) {
  if(mode==='observed') return null
  if(a===0) return 0
  if(mode==='type') return 1
  const n=mode==='residue'?p.bins:2**p.bits-1
  const j=Math.min(n-1,Math.floor(n*a/p.span))
  return 1+(mode==='residue'?j%p.period:j)
}

export function decode(p,r,mark,mode) {
  const lo=Math.max(0,r-p.E), hi=Math.min(p.span,r+p.E)
  if(lo>hi) return null
  if(mark===0) return lo<=0 && hi>=0?[0,0]:null
  if(mode==='observed'||mode==='type') return [lo,hi]
  const n=mode==='residue'?p.bins:2**p.bits-1
  const intervals=[]
  for(let j=0;j<n;j++) {
    if(1+(mode==='residue'?j%p.period:j)!==mark) continue
    const left=Math.max(lo,p.span*j/n),right=Math.min(hi,p.span*(j+1)/n)
    if(left<=right) intervals.push([left,right])
  }
  assert.ok(intervals.length<=1)
  return intervals[0]??null
}

function experiment(w,B) {
  const p=protocol(w,B), cache=new Map(), groups=new Map()
  function cut(waist,a,extension=25) {
    const key=[waist,a,extension].join('/')
    if(!cache.has(key)) {
      const c=draft(waist,a/w,extension)
      cache.set(key,{skirt:c.skirtMm,band:c.bandMm,radial:c.radialMm,
        geometry:c.geometry,pts:Object.values(c.geometry).flatMap(s=>s.flatMap(op=>op.slice(1)))})
    }
    return cache.get(key)
  }
  const radial=new Map(menu.map(u=>[u,draft(w+u,0,0).radialMm+25]))
  const truths=new Set([1e-8*w,...Array.from({length:61},(_,i)=>p.span*i/60)])
  for(const a of truths) {
    const donorSet=new Set([0,-1.5,1.5,-B/2,B/2,-B,B,-B-10,B+10].map(d=>clamp(a+d,0,p.span)))
    for(const donor of donorSet) {
      const delta=donor-a, recv=cut(w,donor), sensed=measure(recv.geometry), r=Math.round(sensed.skirt-sensed.band)
      assert.ok(Math.abs(sensed.skirt-recv.skirt)<.001)
      const extension=Math.round((sensed.radial-(radial.get(0)-25))*1e8)/1e8
      assert.ok(Math.abs(recv.skirt-recv.band-donor)<.01)
      const regime=Math.abs(delta)<1e-10?'intact':Math.abs(delta)<=B+1e-9?'in_range_change':'outside'
      const actualFault=Math.abs(delta)>3
      for(const mode of modes) {
        const key=[mode,regime].join('/')
        if(!groups.has(key)) groups.set(key,{waist:w,bound_mm:B,mode,regime,states:mode==='residue'?p.period+1:
            mode==='equal_width'?2**p.bits:mode==='type'?2:1,lower_bound_bits:p.lowerBits,
          n:0,returned:0,geometry_pass:0,joint_pass:0,decided_damage:0,wrong_damage_decisions:0,
          wrong_plain_or_gather:0,flagged_intact_gathers:0,missed_changed_plain:0,
          intact_gathers:0,changed_plain:0,max_error_mm:0})
        const z=groups.get(key);z.n++
        const intactGather=a>0 && regime==='intact', changedPlain=a===0 && actualFault
        z.intact_gathers+=Number(intactGather);z.changed_plain+=Number(changedPlain)
        const interval=decode(p,r,encode(p,a,mode),mode)
        if(!interval) continue
        const [lo,hi]=interval, est=(lo+hi)/2
        if(regime!=='outside') assert.ok(a>=lo-1e-8 && a<=hi+1e-8)
        const correctType=(a===0)===(est===0)
        z.wrong_plain_or_gather+=Number(!correctType)
        const far=Math.max(Math.abs(r-lo),Math.abs(r-hi))+.51
        const near=Math.max(0,lo-r,r-hi)-.51
        const decision=near>3?'repair':far<=3?'keep':null
        z.decided_damage+=Number(decision!==null)
        z.wrong_damage_decisions+=Number(decision!==null && (decision==='repair')!==actualFault)
        z.flagged_intact_gathers+=Number(intactGather && decision==='repair')
        z.missed_changed_plain+=Number(changedPlain && decision==='keep')
        let err=0
        for(const u of menu) {
          const truth=cut(w+u,a), decoded=cut(w+u,est,extension)
          const outline=Math.max(...truth.pts.map(([x,y],i)=>Math.hypot(x-decoded.pts[i][0],y-decoded.pts[i][1])))
          err=Math.max(err,outline,Math.abs(truth.skirt-decoded.skirt),
            Math.abs(truth.band-decoded.band),Math.abs(decoded.radial-radial.get(u)),Math.abs(est-a)*(w+u)/w)
        }
        z.returned++;z.max_error_mm=Math.max(z.max_error_mm,err)
        z.geometry_pass+=Number(err<=3);z.joint_pass+=Number(err<=3&&correctType)
      }
    }
  }
  return [...groups.values()]
}
function aliasPair(w,B) {
  const p=protocol(w,B)
  assert.ok(p.period<p.bins)
  const small=.5*p.h,large=(p.period+.5)*p.h
  const actual=draft(w,large/w,25)
  const r=Math.round(actual.skirtMm-actual.bandMm)
  const mark=encode(p,large,'residue')
  assert.equal(mark,encode(p,small,'residue'))
  const interval=decode(p,r,mark,'residue')
  assert.ok(interval && large>=interval[0] && large<=interval[1] && small<interval[0])
  const estimate=(interval[0]+interval[1])/2
  const future=x=>draft(w+40,x/w,25).skirtMm
  const a=future(small),b=future(large),pred=future(estimate)
  return {waist:w,bound_mm:B,mark,read_excess_mm:r,actual_substitution_mm:large-small,
    minimum_worst_future_length_error_mm:Math.abs(b-a)/2,
    decoded_intact_error_mm:Math.abs(pred-b),decoded_substituted_error_mm:Math.abs(pred-a)}
}

function main(aliases) {
  let printed=false
  for(const w of [665,735,815,905]) for(const b of [12,30]) {
    const rows=aliases?[aliasPair(w,b)]:experiment(w,b)
    if(!printed){console.log(Object.keys(rows[0]).join(','));printed=true}
    for(const r of rows)console.log(Object.values(r).join(','))
  }
}
if(import.meta.url===pathToFileURL(process.argv[1]).href) main(process.argv[2]==='--aliases')
