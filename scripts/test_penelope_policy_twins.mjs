// Two workflow constraints share one incoming outline, cutting note and edit.
import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { bodies, draft, cuttingWidth, pathCoords, width, repairedWidth } from './penelope_cutting_note.mjs'

const output = process.argv[2]
assert.ok(output, 'Pass an output CSV path')
const step = 80
const epsilon = 1e-8
const results = new Map()

function skirts(pattern) {
  return ['penelope.front','penelope.back'].map(key => pathCoords(pattern.parts[0][key].paths.seam))
}

function candidates(note, drawn, waist, increment) {
  return [note + drawn * increment / waist, note * (waist + increment) / waist]
}

function chooseByNote(predicted, observed) {
  const errors = predicted.map(value => Math.abs(value - observed))
  if (Math.abs(errors[0]-errors[1]) < epsilon) return null
  return errors[0] < errors[1] ? 0 : 1
}

function measure(overlap, action, source, targets, desired, identified = null) {
  const key = [overlap, action].join(',')
  if (!results.has(key)) results.set(key, [])
  const measured = desired.map(value => repairedWidth(source, value - width(source)))
  const errors = targets.map((target,index) => Math.abs(target-measured[index]))
  results.get(key).push({errors, gap:Math.abs(targets[0]-targets[1]), identified})
}

for (const body of bodies) {
  const withWaist = increment => ({...body, waist:body.waist + increment})
  const destinationSkirts = skirts(draft(withWaist(step), 0, true))
  for (const overlap of [0,0.01,0.035,0.1]) {
    const source = draft(body, overlap, true)
    const note = cuttingWidth(draft(body, overlap, false))
    const drawn = width(source)
    const prediction = candidates(note, drawn, body.waist, step)
    const middle = (prediction[0] + prediction[1]) / 2
    // A fixed physical extension is enacted by the user changing the public
    // overlap control. The second history keeps the native control unchanged.
    function controls(increment) {
      return [overlap * body.waist / (body.waist + increment), overlap]
    }
    function issuedNotes(increment) {
      return controls(increment).map(setting => cuttingWidth(draft(withWaist(increment), setting, false)))
    }
    const targets = issuedNotes(step)
    for (const setting of controls(step)) {
      assert.deepEqual(skirts(draft(withWaist(step), setting, true)), destinationSkirts)
    }
    for (const [action,value] of [
      ['scale_drawn', drawn*(body.waist+step)/body.waist],
      ['fixed', prediction[0]], ['proportional',prediction[1]], ['midpoint',middle]
    ]) measure(overlap, action, source, targets, [value,value])
    measure(overlap, 'declared_constraint', source, targets, prediction)
    for (const increment of [2,5,10,20]) {
      const projected = candidates(note, drawn, body.waist, increment)
      const observed = issuedNotes(increment)
      const choices = observed.map(value => chooseByNote(projected,value))
      const bothCorrect = choices[0] === 0 && choices[1] === 1
      measure(overlap, 'analytic_probe_'+increment, source, targets,
        choices.map(choice => choice === null ? middle : prediction[choice]), bothCorrect)
      // Exact candidate lookup is available only with the two specified
      // program hypotheses. Equal printed notes force an abstention.
      const distinct = Math.abs(observed[0]-observed[1]) > epsilon
      measure(overlap, 'native_probe_'+increment, source, targets,
        distinct ? prediction : [middle,middle], distinct)
    }
  }
}

const csv = ['overlap,action,body_pairs,identified_both,fixed_within_3mm,proportional_within_3mm,both_within_3mm,no_common_action_within_3mm,mean_target_gap_mm,mae_mm,max_error_mm']
const mean = values => values.reduce((a,b)=>a+b,0)/values.length
for (const [key,rows] of results) {
  const errors = rows.flatMap(row => row.errors)
  const passes = value => value <= 3+epsilon
  const identified = rows[0].identified === null ? '' : rows.filter(row => row.identified).length
  csv.push([key, rows.length, identified,
    ...[0,1].map(i => rows.filter(row => passes(row.errors[i])).length),
    rows.filter(row => row.errors.every(passes)).length, rows.filter(row => row.gap>6+epsilon).length,
    mean(rows.map(row => row.gap)), mean(errors), Math.max(...errors)].join(','))
}
writeFileSync(output, csv.join('\n')+'\n')
