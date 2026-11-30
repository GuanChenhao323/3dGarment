// Reproduce an independent cutting-note versus drawn-band discrepancy in FreeSewing 4.10.2.
import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const packages = createRequire(resolve('package.json'))
const load = async name => import(pathToFileURL(packages.resolve(name)))
const { Penelope, about } = await load('@freesewing/penelope')
const { cisFemaleAdult, cisMaleAdult } = await load('@freesewing/models')
assert.equal(about.version, '4.10.2')
const output = process.argv[2]
assert.ok(output, 'Pass an output CSV path')

function draft(measurements, overlap, expand) {
  const p = new Penelope({measurements, expand, sa:0,
    options:{waistband:true, waistEase:0.01, waistbandOverlap:overlap}})
  p.draft()
  assert.equal(p.setStores[0].logs.error.length, 0)
  return p
}

function cuttingWidth(p) {
  const notes = p.setStores[0].plugins['plugin-annotations'].flags.note
  const value = notes['penelope:cutWaistband.t'].replace.width
  const [,number,unit] = /^([\d.]+)\s*(mm|cm)$/.exec(value)
  return parseFloat(number)*(unit==='cm'?10:1)
}

function pathCoords(path) {
  return path.ops.map(o=>[o.type,...[o.to,o.cp1,o.cp2].filter(Boolean).map(p=>[p.x,p.y])])
}

function width(p) {
  const outline = p.parts[0]['penelope.waistband'].paths.outline
  const points = outline.ops.filter(o=>o.to).map(o=>o.to)
  return Math.max(...points.map(q=>q.y))-Math.min(...points.map(q=>q.y))
}

function repairedWidth(p,delta) {
  const band = p.parts[0]['penelope.waistband']
  const neighbors=['penelope.front','penelope.back'].map(k=>p.parts[0][k].paths.seam)
  const before=neighbors.map(pathCoords)
  const old=width(p), depth=band.points.TR.x-band.points.TL.x
  band.points.BL.y+=delta
  band.points.BR.y+=delta
  const updated=width(p)
  assert.ok(Math.abs(updated-old-delta)<1e-8)
  assert.equal(band.points.TR.x-band.points.TL.x,depth)
  assert.deepEqual(neighbors.map(pathCoords),before)
  band.points.BL.y-=delta
  band.points.BR.y-=delta
  return updated
}

const sets=new Map()
function record(stage,overlap,policy,action,error) {
  const key=[stage,overlap,policy,action].join(',')
  if(!sets.has(key)) sets.set(key,[])
  sets.get(key).push(error)
}

for (const body of [...Object.values(cisFemaleAdult),...Object.values(cisMaleAdult)]) {
  for(const overlap of [0,0.01,0.035,0.1]) {
    const source=draft(body,overlap,true)
    const note=cuttingWidth(draft(body,overlap,false)), drawn=width(source)
    const discrepancy=note-drawn
    record('original',overlap,'native','as_drawn',drawn-note)
    record('original',overlap,'native','note_correction',repairedWidth(source,discrepancy)-note)
    const next={...body,waist:body.waist+80}
    for(const policy of ['proportional','fixed_mm']) {
      const targetOverlap=policy==='proportional'?overlap:overlap*body.waist/next.waist
      const revised=draft(next,targetOverlap,true)
      const targetNote=cuttingWidth(draft(next,targetOverlap,false))
      record('waist_plus_80',overlap,policy,'as_drawn',width(revised)-targetNote)
      for(const [name,delta] of [['carry_mm',discrepancy],['scale_with_waist',discrepancy*next.waist/body.waist]]) {
        record('waist_plus_80',overlap,policy,name,repairedWidth(revised,delta)-targetNote)
      }
    }
  }
}
const csv=['stage,overlap,policy,action,measurement_sets,mean_signed_mm,mae_mm,max_abs_mm,within_1mm,within_3mm']
for(const [key,errors] of sets) {
  const absolute=errors.map(Math.abs), n=errors.length
  csv.push([key,n,errors.reduce((a,b)=>a+b)/n,absolute.reduce((a,b)=>a+b)/n,
    Math.max(...absolute),absolute.filter(v=>v<=1+1e-8).length,absolute.filter(v=>v<=3+1e-8).length].join(','))
}
writeFileSync(output,csv.join('\n')+'\n')
