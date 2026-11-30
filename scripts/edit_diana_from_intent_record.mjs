// Write a geometry-and-state record at design time, then edit it in a fresh process.
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'
import { cutSignature } from './test_diana_edit_identifiability.mjs'
import { renderCut } from './render_diana_cut.mjs'

const [mode, archivePath, text, format = 'json'] = process.argv.slice(2)
if (!['save','edit'].includes(mode) || !archivePath || text === undefined ||
    !['json','svg'].includes(format) || (mode === 'save' && format !== 'json')) {
  throw Error('Use save ARCHIVE ORIGINAL_EASE_PERCENT, or edit ARCHIVE SIGNED_PERCENTAGE_POINTS [json|svg] with the saved JSON on stdin')
}
const bytes = readFileSync(archivePath)
const archive = JSON.parse(bytes)
const hash = s => createHash('sha256').update(s).digest('hex')
const archiveId = hash(bytes)
if (!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(text)) throw Error('Expected a finite percentage')
const value = Number(text) * 10
const native = step => nativeSleeve(archive.scale,step/1000,heldOutShapes[archive.shape])
const signature = step => cutSignature(native(step).pieces)

if (mode === 'save') {
  if (!(value>=20 && value<=80)) throw Error('Original nominal ease must lie between 2 and 8 percent')
  const cut = signature(value)
  const rule = archive.policies[hash(cut)]
  if (!rule) throw Error('Incoming pattern is outside the traced archive')
  const record = {version:1,archive:archiveId,pieces:JSON.parse(cut)}
  if (rule.bins.length>1) {
    record.state = rule.bins.findIndex(b=>b.threshold===null || value<b.threshold ||
      (value===b.threshold && b.equalityLeft))
    if (record.state<0) throw Error('Missing intent interval')
  }
  console.log(JSON.stringify(record))
} else {
  if (!archive.menu.includes(value)) throw Error('Edit is outside the registered menu')
  const record = JSON.parse(readFileSync(0,'utf8'))
  if (record.version!==1 || record.archive!==archiveId) throw Error('Unexpected intent archive or record version')
  if (!Array.isArray(record.pieces) || record.pieces.length!==3) throw Error('Expected three visible pattern pieces')
  const byName = new Map(record.pieces.map(p=>[p.part,p]))
  const sorted = ['diana.front','diana.back','diana.sleeve'].map(part=>{
    const p=byName.get(part)
    if (!p) throw Error('Incomplete cut')
    return {part,seam:p.seam,notches:p.notches}
  })
  const cut = JSON.stringify(sorted)
  const rule = archive.policies[hash(cut)]
  if (!rule) throw Error('Paper geometry does not match a registered cut')
  const state = rule.bins.length===1 && record.state===undefined ? 0 : record.state
  if (!Number.isInteger(state) || state<0 || state>=rule.bins.length) throw Error('Required source state is missing or invalid')
  const center = rule.bins[state].center
  if (signature(center)!==cut) throw Error('Source-state representative has a different paper pattern')
  const edited = native(center+value)
  const vector = cutSignature(edited.pieces)
  console.log(format==='svg' ? renderCut(JSON.parse(vector)) : vector)
}
