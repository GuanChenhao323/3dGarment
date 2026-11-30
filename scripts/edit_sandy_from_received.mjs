// Write a bounded source mark, or apply it to a received complete paper outline.
import {readFileSync} from 'node:fs'
import {draft} from './probe_sandy_ambiguity.mjs'
import {measure} from './measure_sandy_cut.mjs'
import {protocol,encode,decode} from './repair_sandy_with_bounded_record.mjs'

const [mode,wText,bText,valueText]=process.argv.slice(2)
const w=Number(wText), B=Number(bText), value=Number(valueText)
if(!Number.isFinite(w)||w<=40||![12,30].includes(B)) throw Error('Invalid waist or damage bound')
const p=protocol(w,B)
if(mode==='save') {
  if(!(value>=0 && value<=.2)) throw Error('Provide the original gathering fraction between 0 and 0.2')
  console.log(JSON.stringify({format:'sandy-4.10.2-residue-1',waist:w,bound:B,mark:encode(p,w*value,'residue')}))
} else if(mode==='edit') {
  if(![0,-40,-20,20,40].includes(value)) throw Error('The waist edit is outside the registered menu')
  const {record,geometry}=JSON.parse(readFileSync(0,'utf8'))
  if(record.format!=='sandy-4.10.2-residue-1'||record.waist!==w||record.bound!==B||
     !Number.isInteger(record.mark)||record.mark<0||record.mark>p.period) throw Error('Invalid record')
  const observed=measure(geometry)
  if(Math.abs(observed.band-w)>.01) throw Error('Band does not match the registered waist')
  const reading=Math.round(observed.skirt-observed.band)
  const interval=decode(p,reading,record.mark,'residue')
  if(!interval) console.log(JSON.stringify({status:'incompatible',reading}))
  else {
    const [lo,hi]=interval, g=(lo+hi)/(2*w)
    const extension=observed.radial-draft(w,0).radialMm
    const target=draft(w+value,g,extension)
    const nearest=Math.max(0,lo-reading,reading-hi)-.51
    const farthest=Math.max(Math.abs(reading-lo),Math.abs(reading-hi))+.51
    const damage=nearest>3?'repair':farthest<=3?'keep':'undetermined'
    console.log(JSON.stringify({status:'compatible',reading,interval,construction:record.mark===0?'plain':'gather',
      damage,hemExtensionMm:extension,geometry:target.geometry}))
  }
} else throw Error('Use save WAIST BOUND GATHER or edit WAIST BOUND WAIST_CHANGE')
