// Export the declared native target and decoded sleeve for the registered two-history exchange.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'
import { output } from './test_diana_edit_identifiability.mjs'

const raw=readFileSync(process.argv[2]), archive=JSON.parse(raw)
const {scale,shape}=archive
assert.equal(scale,0.96)
assert.equal(shape,'narrowArm')
const hash=x=>createHash('sha256').update(x).digest('hex')
const settings=[52,61.1], edit=-20
const draft=step=>output(scale,heldOutShapes[shape],step)
const original=draft(settings[0])
assert.equal(original.signature,draft(settings[1]).signature)
const bins=archive.policies[hash(original.signature)].bins
assert.equal(bins.length,2)
const designs={}
for (const [name,step] of Object.entries({source:settings[0],targetA:settings[0]+edit,targetB:settings[1]+edit,
    decodedA:bins[0].center+edit,decodedB:bins[1].center+edit})) {
  const d=draft(step), m=nativeSleeve(scale,step/1000,heldOutShapes[shape]).measurements
  const lengths=[m.notches.front.bodiceUnderarmToNotchMm,m.notches.back.bodiceUnderarmToNotchMm]
  designs[name]={step,cut:hash(d.signature),points:d.points,
    bodyIntervals:[lengths[0],m.armholeMm-lengths[0]-lengths[1],lengths[1]]}
}
for (const d of Object.values(designs)) assert.deepEqual(d.bodyIntervals,designs.source.bodyIntervals)
console.log(JSON.stringify({archive:hash(raw),settings,edit,scale,shape,designs}))
