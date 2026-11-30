// Choose nominal-ease metadata once, before learning which of four edits will be requested.
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { errors, output } from './test_diana_edit_identifiability.mjs'

const menu = [-20,-10,10,20]
const bodies = [[0.925,'wideArm'], [0.99,'deepChest'], [1.075,'narrowArm']]

function fit(steps, drafts, requests) {
  const cost = steps.map(a => steps.map(b => Math.max(...requests.map(u =>
    errors(drafts[a+u], drafts[b+u]).maximum))))
  function center(first, last) {
    let index = first, radius = Infinity
    for (let c=first; c<=last; c++) {
      const worst = Math.max(...cost[c].slice(first,last+1))
      if (worst < radius) { index = c; radius = worst }
    }
    return {step:steps[index], first:steps[first], last:steps[last], radius}
  }
  const common = center(0,steps.length-1)
  // A representative must itself be an executable member of the original interval.
  const best = [{bins:[], maximum:0}]
  for (let end=0; end<steps.length; end++) {
    let winner = null
    for (let start=0; start<=end; start++) {
      const bin = center(start,end)
      if (bin.radius > 3) continue
      const prefix = best[start], count = prefix.bins.length + 1
      const maximum = Math.max(prefix.maximum,bin.radius)
      if (!winner || count < winner.bins.length || (count === winner.bins.length && maximum < winner.maximum)) {
        winner = {bins:[...prefix.bins,bin], maximum}
      }
    }
    best.push(winner)
  }
  return {common, ...best.at(-1)}
}

function decode(rule, original) {
  for (let j=0; j<rule.bins.length-1; j++) {
    if (original <= (rule.bins[j].last + rule.bins[j+1].first)/2) return rule.bins[j].step
  }
  return rule.bins.at(-1).step
}

const rows = [], protocols = []
for (const [scale, shape] of bodies) {
  const shapeDraft = step => output(scale, heldOutShapes[shape], step)
  const draftCache = new Map()
  function at(step) {
    if (!draftCache.has(step)) draftCache.set(step, shapeDraft(step))
    return draftCache.get(step)
  }
  const drafts = Array.from({length:101}, (_,i) => at(i))
  const groups = new Map()
  for (let i=20; i<=80; i++) {
    if (!groups.has(drafts[i].signature)) groups.set(drafts[i].signature, [])
    groups.get(drafts[i].signature).push(i)
  }
  const archive = new Map()
  for (const [signature, members] of groups) {
    const rules = {plusTwo:fit(members,drafts,[20]), menu:fit(members,drafts,menu)}
    protocols.push({scale,shape,members,...rules})
    archive.set(signature,rules)
  }
  for (let step=20.5; step<80; step++) {
    const rules = archive.get(at(step).signature)
    const row = {scale,shape,step,matched:Boolean(rules)}
    if (rules) {
      row.methods = {}
      for (const [name, selected, states] of [
        ['none',rules.menu.common.step,1],
        ['plusTwo',decode(rules.plusTwo,step),rules.plusTwo.bins.length],
        ['menu',decode(rules.menu,step),rules.menu.bins.length],
      ]) {
        const byRequest = menu.map(u => errors(drafts[selected+u], at(step+u)).maximum)
        row.methods[name] = {selected,states,bits:Math.ceil(Math.log2(states)),byRequest,
          pass: Math.max(...byRequest) <= 3}
      }
    }
    rows.push(row)
  }
}
console.log(JSON.stringify({design:'Diana', version:'4.10.2', menu, units:'0.1 percentage point',
  toleranceMm:3, protocols, rows}))
