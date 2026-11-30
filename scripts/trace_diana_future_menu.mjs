// Compose native drafting branches for a menu of edits and measure required source information.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { heldOutShapes, nativeSleeve } from './probe_diana_notch_ease.mjs'
import { cutSignature, errors, output } from './test_diana_edit_identifiability.mjs'

const bytes = readFileSync(process.argv[2])
const archive = JSON.parse(bytes)
const {scale, shape, boundaryMergeTolerance} = archive
const menu = [-20,-10,10,20]
const hash = s => createHash('sha256').update(s).digest('hex')
const cuts = new Map(), steps = new Map()
function at(step) {
  if (!steps.has(step)) {
    const {pieces} = nativeSleeve(scale,step/1000,heldOutShapes[shape])
    const id = hash(cutSignature(pieces))
    if (!cuts.has(id)) {
      const draft = output(scale,heldOutShapes[shape],step)
      assert.equal(hash(draft.signature),id)
      cuts.set(id,draft)
    }
    steps.set(step,id)
  }
  return steps.get(step)
}
function observe(step) {
  return {source:at(step), futures:menu.map(u => at(step+u))}
}

const distances = new Map()
function distance(a,b) {
  if (a === b) return 0
  const key = a < b ? a+b : b+a
  if (!distances.has(key)) distances.set(key,errors(cuts.get(a),cuts.get(b)).maximum)
  return distances.get(key)
}
const maximum = (a,b) => Math.max(...a.map((id,i) => distance(id,b[i])))

function orderedPartition(cells, costs) {
  // For every contiguous interval, choose the best source state inside it.
  const n = cells.length, best = new Array(n+1)
  best[0] = {bins:[],radius:0}
  let common
  for (let first=0; first<n; first++) {
    const worst = Array(n).fill(0)
    for (let last=first; last<n; last++) {
      let center = first
      for (let c=first; c<n; c++) {
        worst[c] = Math.max(worst[c],costs[c][last])
        if (c <= last && worst[c] < worst[center]) center = c
      }
      const bin = {first,last,center,radius:worst[center]}
      if (first===0 && last===n-1) common = bin
      if (bin.radius > 3) continue
      const count = best[first].bins.length+1, radius = Math.max(best[first].radius,bin.radius)
      const incumbent = best[last+1]
      if (!incumbent || count<incumbent.bins.length || (count===incumbent.bins.length && radius<incumbent.radius)) {
        best[last+1] = {bins:[...best[first].bins,bin],radius}
      }
    }
  }
  return {common, ...best[n]}
}

function equalWidth(cells, costs, count, lo, hi) {
  const boundaries = Array.from({length:count-1}, (_,i)=>lo+(hi-lo)*(i+1)/count)
  return Array.from({length:count}, (_,bin)=>{
    const lower=boundaries[bin-1]??-Infinity, upper=boundaries[bin]??Infinity
    const members=[]
    cells.forEach((c,i)=>{
      if (c.lo===c.hi) {
        if (lower<c.step && c.step<=upper) members.push({i,step:c.step})
      } else {
        const a=Math.max(c.lo,lower), b=Math.min(c.hi,upper)
        if (a<b) members.push({i,step:(a+b)/2})
      }
    })
    let radius=Infinity, center=null
    for (const c of members) {
      const r=Math.max(...members.map(m=>costs[c.i][m.i]))
      if (r<radius) { radius=r; center=c.step }
    }
    return {threshold:boundaries[bin]??null,center,radius:center===null?null:radius}
  })
}

function cover(cells,costs) {
  // A stored symbol may refer to an arbitrary subset of settings with the same source cut.
  const distinct = []
  const seen = new Set()
  for (let i=0; i<cells.length; i++) {
    const k = cells[i].futures.join(',')
    if (!seen.has(k)) { distinct.push(i); seen.add(k) }
  }
  const bit = j => 1n<<BigInt(j)
  const sets = distinct.map(i => distinct.reduce((s,j,k) => costs[i][j]<=3 ? s|bit(k) : s,0n))
  const memo = new Map([[0n,[]]])
  function solve(left) {
    if (memo.has(left)) return memo.get(left)
    let options = null
    for (let j=0; j<distinct.length; j++) {
      if (!(left & bit(j))) continue
      const hit = sets.map((_,i) => i).filter(i => sets[i]&bit(j))
      if (!options || hit.length<options.length) options = hit
    }
    let best = null
    for (const i of options) {
      const rest = solve(left & ~sets[i])
      if (!best || rest.length+1<best.length) best = [distinct[i],...rest]
    }
    memo.set(left,best)
    return best
  }
  const reps = solve(bit(distinct.length)-1n)
  let diameter = 0, pair = null
  for (const i of distinct) for (const j of distinct) {
    if (costs[i][j] <= diameter) continue
    diameter = costs[i][j]
    const u = menu.findIndex((_,k)=>distance(cells[i].futures[k],cells[j].futures[k])===diameter)
    pair = {steps:[cells[i].step,cells[j].step],request:menu[u],distance:diameter}
  }
  let triple = null
  for (const i of distinct) for (const j of distinct) {
    if (j<=i || costs[i][j]<=6) continue
    const k = distinct.find(k => k>j && costs[i][k]>6 && costs[j][k]>6)
    if (k!==undefined && !triple) triple = {steps:[i,j,k].map(n => cells[n].step),
      distances:[costs[i][j],costs[i][k],costs[j][k]]}
  }
  return {reps,pair,triple}
}

// The original trace covers [0,80] and also records the edited branches on [20,100].
const possible = [20,80]
for (const edge of archive.edges) for (const offset of [0,20]) for (const u of [0,...menu]) {
  const x = edge+offset-u
  if (x>20+boundaryMergeTolerance && x<80-boundaryMergeTolerance) possible.push(x)
}
possible.sort((a,b) => a-b)
const edges = []
for (const x of possible) if (!edges.length || x-edges.at(-1)>boundaryMergeTolerance) edges.push(x)
const cells = []
for (let i=0; i<edges.length; i++) {
  const lo=edges[i], hi=edges[i+1]
  cells.push({lo,hi:lo,step:lo,...observe(lo)})
  if (hi===undefined) break
  const step=(lo+hi)/2, state=observe(step)
  for (const f of [0.25,0.75]) assert.deepEqual(observe(lo+(hi-lo)*f),state)
  cells.push({lo,hi,step,...state})
}
const groups = new Map()
for (const c of cells) {
  if (!groups.has(c.source)) groups.set(c.source,[])
  groups.get(c.source).push(c)
}
const policies = {}
for (const [key,group] of groups) {
  const costs=group.map(a=>group.map(b=>maximum(a.futures,b.futures)))
  const rule=orderedPartition(group,costs)
  const {reps,pair,triple}=cover(group,costs)
  const bins=rule.bins.map((bin,i)=>{
    const last=group[bin.last], next=group[rule.bins[i+1]?.first]
    return {center:group[bin.center].step, threshold:next ? (last.hi+next.lo)/2 : null,
      equalityLeft:last.lo===last.hi,radius:bin.radius}
  })
  policies[key]={common:group[rule.common.center].step,commonRadius:rule.common.radius,bins,
    local:equalWidth(group,costs,bins.length,group[0].lo,group.at(-1).hi),
    global:equalWidth(group,costs,bins.length,20,80),
    unrestricted:reps.map(i=>group[i].step),pair,triple}
}
function score(step, state) {
  const rule=policies[state.source]
  const bin=rule.bins.find(b=>b.threshold===null || step<b.threshold || (step===b.threshold && b.equalityLeft))
  const scoreAt = original=>{
    assert.equal(at(original),state.source)
    return maximum(menu.map(u=>at(original+u)),state.futures)
  }
  const error=scoreAt(bin.center)
  assert.ok(error<=bin.radius+1e-8)
  assert.ok(rule.unrestricted.some(c=>scoreAt(c)<=3))
  const baselines={}
  for (const k of ['local','global']) {
    const fixed=rule[k].find(b=>b.threshold===null || step<=b.threshold)
    assert.notEqual(fixed.center,null)
    baselines[k]=scoreAt(fixed.center)
    assert.ok(baselines[k]<=fixed.radius+1e-8)
  }
  return {step, states:rule.bins.length, bits:Math.ceil(Math.log2(rule.bins.length)),
    error,commonError:scoreAt(rule.common),baselines}
}
for (const c of cells) score(c.step,c)
const checks=[]
for (let step=20.25; step<80; step+=0.25) {
  if (Number.isInteger(step)) continue
  const state=observe(step)
  const c=cells.find(c=>c.lo===step && c.hi===step) ?? cells.find(c=>c.lo<step && step<c.hi)
  assert.deepEqual(state,{source:c.source,futures:c.futures})
  checks.push(score(step,state))
}
console.log(JSON.stringify({scale,shape,menu,archive:hash(bytes),edgeCount:edges.length,cellCount:cells.length,
  toleranceMm:3,boundaryMergeTolerance,policies,checks,...(process.argv[3]==='--with-cells'?{cells}:{})}))
