// Reproduce an independent cutting-note versus drawn-band discrepancy in FreeSewing 4.10.2.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const packages = createRequire(resolve('package.json'))
const load = async name => import(pathToFileURL(packages.resolve(name)))
const { Penelope, about } = await load('@freesewing/penelope')
const { cisFemaleAdult, cisMaleAdult } = await load('@freesewing/models')
assert.equal(about.version, '4.10.2')

export function draft(measurements, overlap, expand) {
  const p = new Penelope({measurements, expand, sa:0,
    options:{waistband:true, waistEase:0.01, waistbandOverlap:overlap}})
  p.draft()
  assert.equal(p.setStores[0].logs.error.length, 0)
  return p
}

export function cuttingWidth(p) {
  const notes = p.setStores[0].plugins['plugin-annotations'].flags.note
  const value = notes['penelope:cutWaistband.t'].replace.width
  const [,number,unit] = /^([\d.]+)\s*(mm|cm)$/.exec(value)
  return parseFloat(number)*(unit==='cm'?10:1)
}

export function pathCoords(path) {
  return path.ops.map(o=>[o.type,...[o.to,o.cp1,o.cp2].filter(Boolean).map(p=>[p.x,p.y])])
}

export function width(p) {
  const outline = p.parts[0]['penelope.waistband'].paths.outline
  const points = outline.ops.filter(o=>o.to).map(o=>o.to)
  return Math.max(...points.map(q=>q.y))-Math.min(...points.map(q=>q.y))
}

export function repairedWidth(p,delta) {
  const band = p.parts[0]['penelope.waistband']
  const neighbors=['penelope.front','penelope.back'].map(k=>p.parts[0][k].paths.seam)
  const before=neighbors.map(pathCoords)
  const old=width(p), depth=band.points.TR.x-band.points.TL.x
  const initialBL=band.points.BL.y, initialBR=band.points.BR.y
  band.points.BL.y+=delta
  band.points.BR.y+=delta
  const updated=width(p)
  assert.ok(Math.abs(updated-old-delta)<1e-8)
  assert.equal(band.points.TR.x-band.points.TL.x,depth)
  assert.deepEqual(neighbors.map(pathCoords),before)
  band.points.BL.y=initialBL
  band.points.BR.y=initialBR
  return updated
}

export const bodies = [...Object.values(cisFemaleAdult), ...Object.values(cisMaleAdult)]
