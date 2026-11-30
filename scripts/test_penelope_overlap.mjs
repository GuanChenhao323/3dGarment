import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { bodies, draft, cuttingWidth, width, repairedWidth } from './penelope_cutting_note.mjs'

const output = process.argv[2]
assert.ok(output, 'Pass an output CSV path')

const sets=new Map()
function record(stage,overlap,policy,action,error) {
  const key=[stage,overlap,policy,action].join(',')
  if(!sets.has(key)) sets.set(key,[])
  sets.get(key).push(error)
}

for (const body of bodies) {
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
