// Export the declared native target and decoded sleeve for the registered two-history exchange.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'
import { output } from './test_diana_edit_identifiability.mjs'

const raw=readFileSync(process.argv[2]), archive=JSON.parse(raw)
const {scale,shape}=archive
const hash=x=>createHash('sha256').update(x).digest('hex')
let settings=[52,61.1], edit=-20
if (process.argv[3]==='--widest') {
  const pairs=Object.values(archive.policies).map(v=>v.pair).filter(Boolean)
  const witness=pairs.reduce((a,b)=>b.distance>a.distance?b:a)
  settings=witness.steps
  edit=witness.request
} else {
  assert.equal(scale,0.96)
  assert.equal(shape,'narrowArm')
}
const draft=step=>output(scale,heldOutShapes[shape],step)
const original=draft(settings[0])
assert.equal(original.signature,draft(settings[1]).signature)
const policy=archive.policies[hash(original.signature)]
const bins=policy.bins
assert.equal(bins.length,2)
const states=settings.map(step=>bins.findIndex(b=>b.threshold===null || step<b.threshold ||
  (step===b.threshold && b.equalityLeft)))
assert.deepEqual(states,[0,1])
const designs={}
const steps={source:settings[0],targetA:settings[0]+edit,targetB:settings[1]+edit,
    decodedA:bins[0].center+edit,decodedB:bins[1].center+edit}
if (process.argv.includes('--bodice')) steps.geometryOnly=policy.common+edit
for (const [name,step] of Object.entries(steps)) {
  const d=draft(step), m=nativeSleeve(scale,step/1000,heldOutShapes[shape]).measurements
  const lengths=[m.notches.front.bodiceUnderarmToNotchMm,m.notches.back.bodiceUnderarmToNotchMm]
  designs[name]={step,cut:hash(d.signature),points:d.points,
    bodyIntervals:[lengths[0],m.armholeMm-lengths[0]-lengths[1],lengths[1]]}
}
for (const d of Object.values(designs)) assert.deepEqual(d.bodyIntervals,designs.source.bodyIntervals)
const extra={}
if (process.argv.includes('--bodice')) {
  const bodice=step=>JSON.parse(draft(step).signature).filter(p=>p.part!=='diana.sleeve')
  extra.bodice=bodice(settings[0])
  for (const d of Object.values(designs)) assert.deepEqual(bodice(d.step),extra.bodice)
}
console.log(JSON.stringify({archive:hash(raw),settings,edit,scale,shape,designs,...extra}))
