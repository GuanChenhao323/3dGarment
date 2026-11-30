// Redraft both sides of every open-cell jump with no common native representative.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {compile,editor} from './apply_diana_history_code.mjs'
import {grade} from './test_diana_outline_transfer.mjs'

const [src,table,book]=process.argv.slice(2).map(p=>readFileSync(p))
const archive=JSON.parse(src), data=JSON.parse(table)
assert.equal(data.archive,createHash('sha256').update(src).digest('hex'))
const e=editor(compile(src,book))
const entries=archive.cells.map((c,i)=>({...c,id:data.cells[i].id})).filter(c=>c.hi>c.lo)
const records=[]
for(let i=1;i<entries.length;i++) {
  const a=entries[i-1], b=entries[i]
  assert.equal(a.hi,b.lo)
  const radius=Math.min(...data.losses[a.id].map((v,j)=>Math.max(v,data.losses[b.id][j])))
  if(radius<=3) continue
  const eps=Math.min(1e-5,(a.hi-a.lo)/4,(b.hi-b.lo)/4), before=b.lo-eps, after=b.lo+eps
  const errorFor=(step,u)=>{
    const s=e.pattern(step), f=e.pattern(step+u)
    return {cap:f.cap,wrists:f.wrists.map((p,i)=>({x:p.x-s.wrists[i].x,y:p.y-s.wrists[i].y}))}
  }
  const errors=[0,...archive.menu].map(request=>{
    const g=grade(errorFor(before,request),errorFor(after,request))
    return {request,...g}
  })
  const largest=Math.max(...errors.map(g=>Math.max(g.segmentError,g.outlineError)))
  assert.ok(Math.abs(largest-data.losses[a.id][b.id])<1e-6)
  const share=Array.from({length:256},(_,k)=>k+1)
    .filter(k=>Math.floor(k*(before-20)/60)===Math.floor(k*(after-20)/60))
  records.push({body:archive.shape,scale:archive.scale,boundary_pct:b.lo/10,epsilon_pct:eps/10,
    same_bins_through_256:share.length,smallest_common_native_radius_mm:radius,errors})
}
console.log(JSON.stringify(records))
