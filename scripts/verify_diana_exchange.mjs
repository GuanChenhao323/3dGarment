// Exercise the public save and edit commands in separate processes on one ambiguous source cut.
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { renderCut } from './render_diana_cut.mjs'
import { output, errors } from './test_diana_edit_identifiability.mjs'

const archivePath=resolve(process.argv[2]), dest=process.argv[3]
const bytes=readFileSync(archivePath), archive=JSON.parse(bytes)
assert.equal(archive.scale,0.96)
assert.equal(archive.shape,'narrowArm')
const tool=fileURLToPath(new URL('./edit_diana_from_intent_record.mjs',import.meta.url))
const draft=step=>output(archive.scale,heldOutShapes[archive.shape],step)
const hash=s=>createHash('sha256').update(s).digest('hex')
function invoke(mode,value,input,format='json',expected=true) {
  const proc=spawnSync(process.execPath,[tool,mode,archivePath,String(value),format],{encoding:'utf8',
    input:input?JSON.stringify(input):undefined,maxBuffer:4*1024*1024})
  if (!expected) { assert.notEqual(proc.status,0); return }
  assert.equal(proc.status,0,proc.stderr)
  return format==='svg'?proc.stdout:JSON.parse(proc.stdout)
}
const original=[5.2,6.11]
const records=original.map(v=>invoke('save',v))
assert.deepEqual(records[0].pieces,records[1].pieces)
for (const r of records) assert.deepEqual(Object.keys(r).sort(),['archive','pieces','state','version'])
assert.deepEqual(records.map(r=>r.state),[0,1])
const key=hash(JSON.stringify(records[0].pieces)), rule=archive.policies[key]
const unchanged=structuredClone(records[0])
delete unchanged.state
invoke('edit',-2,unchanged,'json',false)
const changed=structuredClone(records[0])
changed.pieces[0].seam[0][1][0]+=0.1
invoke('edit',-2,changed,'json',false)
invoke('edit',3,records[0],'json',false)
const edits=[]
for (const [i,record] of records.entries()) {
  for (const request of [-2,-1,1,2]) {
    const pieces=invoke('edit',request,record)
    const truth=draft(original[i]*10 + request*10)
    const representative=draft(rule.bins[record.state].center + request*10)
    assert.deepEqual(pieces,JSON.parse(representative.signature))
    const error=errors(truth,representative)
    assert.ok(error.maximum<=3)
    const wrong=draft(rule.bins[1-record.state].center + request*10)
    if (request===-2) assert.ok(errors(truth,wrong).maximum>3)
    edits.push({record:i===0?'A':'B',requestPercentagePoints:request,
      nativeTargetIntervalsMm:truth.intervals, returnedIntervalsMm:representative.intervals,
      errorMm:error, swappedStateErrorMm:errors(truth,wrong)})
  }
}
const trueSeparation=errors(draft(original[0]*10-20),draft(original[1]*10-20))
assert.ok(trueSeparation.maximum>6)
const score={originalEasePercent:original,sourceGeometrySha256:key,archiveSha256:hash(bytes),
  minusTwoTargetSeparationMm:trueSeparation,edits}
if (dest) {
  mkdirSync(dest)
  const write=(name,data)=>writeFileSync(join(dest,name),data,{flag:'wx'})
  write('archive.json',bytes)
  write('original.svg',renderCut(records[0].pieces))
  for (const [i,r] of records.entries()) {
    const tag=i===0?'A':'B'
    write('record-'+tag+'.json',JSON.stringify(r))
    write('edited-'+tag+'.svg',invoke('edit',-2,r,'svg'))
  }
  write('measurements.json',JSON.stringify(score,null,2))
  write('README.txt',[
    'Diana 同纸样编辑示例 · FreeSewing 4.10.2',
    '原始吃势 A 为 5.20%，B 为 6.11%。两份记录的前片、后片、袖片以及剪口完全相同。original.svg 是共同原稿。两份记录只在 state 字段不同。',
    'edited-A.svg 与 edited-B.svg 都执行了减少两个百分点。measurements.json 同时列出四种编辑的独立原生重画对照、解码结果和交换状态后的误差，单位为毫米。',
    '两份 SVG 展示原生程序依据状态代表重画的纸样；对照目标是分别用真实原始吃势重画的纸样。矢量文件以毫米绘制三片的完整缝线和剪口，另排版并附 50 mm 比例尺，缝份设为零。',
    '在安装上述版本的 FreeSewing Diana 的目录中，可通过下列命令重放。SCRIPT 指研究仓库 scripts/edit_diana_from_intent_record.mjs 的完整路径。',
    'node SCRIPT edit archive.json -2 svg < record-A.json > A.svg',
    'node SCRIPT edit archive.json -2 svg < record-B.json > B.svg',
    '本示例使用合成体型。结果验证二维制版与编辑，未进行实物制作。',
  ].join('\n')+'\n')
}
console.log(JSON.stringify(score))
