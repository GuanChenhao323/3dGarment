// Fit branch choices on one parameter grid and grade on the unseen midpoints.
import { heldOutShapes } from './probe_diana_notch_ease.mjs'
import { classify, errors, output } from './test_diana_edit_identifiability.mjs'

function decision(steps, drafts) {
  const shared = classify(steps, drafts)
  if (shared.radius <= 3) return { shared, split: null }
  let best = null
  for (let i = 1; i < steps.length; i++) {
    const left = classify(steps.slice(0,i), drafts), right = classify(steps.slice(i), drafts)
    const radius = Math.max(left.radius, right.radius)
    if (!best || radius < best.radius) {
      best = { threshold: (steps[i-1] + steps[i])/2, left: left.center, right: right.center, radius }
    }
  }
  return { shared, split: best }
}

const rows = [], protocols = []
for (const scale of [0.95, 1.05]) {
  for (const [shape, proportions] of Object.entries(heldOutShapes)) {
    const drafts = Array.from({length: 101}, (_, step) => output(scale, proportions, step))
    const map = new Map()
    for (let i=0; i<=80; i++) {
      if (!map.has(drafts[i].signature)) map.set(drafts[i].signature, [])
      map.get(drafts[i].signature).push(i)
    }
    const archive = new Map()
    for (const [key, steps] of map) {
      const rule = decision(steps, drafts)
      protocols.push({scale, shape, ...rule})
      archive.set(key, rule)
    }
    for (let i=0; i<80; i++) {
      const step = i+0.5
      const incoming = output(scale, proportions, step)
      const rule = archive.get(incoming.signature)
      const row = { scale, shape, step, matched: Boolean(rule) }
      if (rule) {
        const {shared, split} = rule
        // The comparison bit is the only inference input drawn from the hidden setting.
        const useBit = Boolean(split && split.radius <= 3)
        const selected = useBit ? (step <= split.threshold ? split.left : split.right) : shared.center
        const inferred = shared.steps.reduce((best, k) => Math.abs(k - incoming.nominalFromLength)
          < Math.abs(best - incoming.nominalFromLength) ? k : best)
        const truth = output(scale, proportions, step + 20)
        const errorAt = k => errors(drafts[k+20], truth).maximum
        Object.assign(row, { borrowed: errorAt(inferred), center: errorAt(shared.center),
          asked: useBit, threshold: useBit ? split.threshold : null, conditional: errorAt(selected),
          declared: shared.radius <= 3 || useBit })
      }
      rows.push(row)
    }
  }
}
console.log(JSON.stringify({ design: 'Diana', version: '4.10.2', protocols, rows,
  units: '0.1 percentage point', criterion: '3 mm on all three lengths and cuff-registered contour' }))
