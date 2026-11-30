// Read a construction mark and a tape measurement to rebuild a sampled sleeve outline.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {heldOutShapes} from './probe_diana_notch_ease.mjs'
import {output} from './test_diana_edit_identifiability.mjs'
import {grade} from './test_diana_outline_transfer.mjs'

const digest=bytes=>createHash('sha256').update(bytes).digest('hex')

export function compile(archiveBytes,bookBytes) {
  const a=JSON.parse(archiveBytes), b=JSON.parse(bookBytes)
  assert.equal(b.archive,digest(archiveBytes))
  const ids=new Map(), representatives=[]
  const cellIndex=a.cells.map(c=>{
    const key=[c.source,...c.futures].join('|')
    if (!ids.has(key)) {
      ids.set(key,representatives.length)
      representatives.push(c.step)
    }
    return ids.get(key)
  })
  assert.equal(representatives.length,b.marks.length)
  const intervals=a.cells.map(({lo,hi},i)=>({
    lo,hi,joint:b.marks[cellIndex[i]],direct:b.direct.marks[cellIndex[i]]}))
  const joint=Object.fromEntries(Object.entries(b.methods.joint.centers).map(([k,i])=>[k,representatives[i]]))
  return {scale:a.scale,shape:a.shape,menu:a.menu,intervals,joint,direct:b.direct.centers.map(i=>representatives[i])}
}

export function editor(a) {
  const version=digest(JSON.stringify(a)), store=new Map()
  function pattern(step) {
    if (!store.has(step)) {
      const raw=output(a.scale,heldOutShapes[a.shape],step), pts=raw.points.map(([x,y])=>({x,y}))
      store.set(step,{cap:[0,1,2].map(i=>pts.slice(2+65*i,2+65*(i+1))),wrists:pts.slice(0,2)})
    }
    return store.get(step)
  }
  function save(step,mode="joint") {
    let c=a.intervals.findIndex(c=>c.lo===step && c.hi===step)
    if (c<0) c=a.intervals.findIndex(c=>c.lo<step && step<c.hi)
    if(c<0) throw Error('Original setting is outside the traced drafting range')
    if(!["joint","direct"].includes(mode)) throw Error('Unknown source record')
    return {version,mode,mark:a.intervals[c][mode]}
  }
  function apply(record,reading,received,request) {
    if(record.version!==version || !["joint","direct"].includes(record.mode) ||
       (record.mode==="joint" && !Number.isInteger(reading)) || ![0,...a.menu].includes(request))
      throw Error('Incorrect codebook, tape reading or edit request')
    if(received.wrists?.length!==2 || !received.wrists.every(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)))
      throw Error('Two valid received wrist endpoints are required')
    if(!Number.isInteger(record.mark) || record.mark<0) throw Error('Invalid construction mark')
    const step=record.mode==="direct"?a.direct[record.mark]:a.joint[[reading,record.mark].join('/')]
    if(step===undefined) throw Error('No compatible history for this mark and reading')
    const source=pattern(step), future=pattern(step+request)
    return {cap:future.cap,wrists:received.wrists.map((p,i)=>({
      x:p.x+(future.wrists[i].x-source.wrists[i].x), y:p.y+(future.wrists[i].y-source.wrists[i].y)}))}
  }
  return {save,apply,pattern,menu:a.menu}
}

function verify(e,mode) {
  const totals={intact:0,swap1:0,swap2:0}, worst={intact:0,swap1:0,swap2:0}
  for(let step=20.5;step<80;step++) {
    const src=e.pattern(step), record=e.save(step,mode)
    const radius=p=>({...p,x:p.x+10*Math.sign(p.x)})
    const tape=src.cap.reduce((sum,s)=>sum+s.slice(1).reduce((v,p,i)=>v+Math.hypot(p.x-s[i].x,p.y-s[i].y),0),0)
    for(const [kind,offset] of [['intact',0],['swap1',10],['swap2',20]]) {
      const donor=e.pattern(step+(step+offset<=80?offset:-offset))
      const incoming={cap:donor.cap,wrists:src.wrists.map(radius)}
      let max=0
      for(const bias of [-1,0,1]) for(const u of [0,...e.menu]) {
        const target=e.pattern(step+u), estimate=e.apply(record,mode==="joint"?Math.round(tape+bias):null,incoming,u)
        const score=grade(estimate,{cap:target.cap,wrists:target.wrists.map(radius)})
        max=Math.max(max,score.segmentError,score.outlineError)
        if (u===0) assert.deepEqual(estimate.wrists,incoming.wrists)
      }
      worst[kind]=Math.max(worst[kind],max)
      totals[kind]+=Number(max<=3)
    }
  }
  return {totals,worst}
}

if(import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [command,file,...args]=process.argv.slice(2)
  const mode=command.replace(/-model$/,'')
  const program=command.endsWith('-model')?JSON.parse(readFileSync(file)):
    compile(readFileSync(file),readFileSync(args.shift()))
  const e=editor(program)
  let result
  if(mode==='pack') result=program
  else if(mode==='save') result=e.save(Number(args[0]),args[1]??"joint")
  else if(mode==='apply') {
    const {record,reading,received,request}=JSON.parse(readFileSync(0,'utf8'))
    result=e.apply(record,reading,received,request)
  } else if(mode==='verify') result={joint:verify(e,"joint"),direct:verify(e,"direct")}
  else throw Error('Expected save, apply or verify')
  console.log(JSON.stringify(result))
}
