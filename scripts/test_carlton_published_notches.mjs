// Run with the pinned FreeSewing release installed in the working directory.
// node /path/to/test_carlton_published_notches.mjs /path/to/score.csv
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'

const require = createRequire(resolve('package.json'))
const moduleAt = name => import(pathToFileURL(require.resolve(name)).href)
const { Carlton, about } = await moduleAt('@freesewing/carlton')
const models = await moduleAt('@freesewing/models')
const { Bezier } = await moduleAt('bezier-js')

// Measure physical proximity to the printable outline independently of the notch guide.
function outlineDistance(path, anchor) {
  let start, current, min = Infinity
  for (const op of path.ops) {
    if (op.type === 'move') start = op.to
    if (op.type === 'curve') {
      const curve = new Bezier([current, op.cp1, op.cp2, op.to].map(p => ({ x: p.x, y: p.y })))
      min = Math.min(min, curve.project(anchor).d)
    } else if (op.type === 'line' || op.type === 'close') {
      const end = op.to ?? start
      const dx = end.x - current.x, dy = end.y - current.y
      const t = Math.min(1, Math.max(0, ((anchor.x-current.x)*dx + (anchor.y-current.y)*dy) / (dx*dx + dy*dy || 1)))
      min = Math.min(min, Math.hypot(anchor.x-current.x-t*dx, anchor.y-current.y-t*dy))
    }
    current = op.to ?? start
  }
  return min
}
const sizes = ['cisMaleAdult32', 'cisMaleAdult38', 'cisMaleAdult44', 'cisMaleAdult50',
  'cisFemaleAdult28', 'cisFemaleAdult34', 'cisFemaleAdult40', 'cisFemaleAdult46']

function draft(size, ease) {
  const pattern = new Carlton({ measurements: models[size], options: { sleevecapEase: ease }, expand: true, sa: 0 })
  pattern.draft()
  const parts = pattern.parts[0]
  const top = parts['carlton.topsleeve']
  const under = parts['carlton.undersleeve']
  const Path = top.paths.seam.constructor
  const p = top.points
  const u = under.points
  const front = new Path().move(p.top)
    .curve(p.topCpLeft, p.frontPitchPointCpTop, p.frontPitchPoint)
    .curve(p.frontPitchPointCpBottom, p.tsLeftEdgeCpRight, p.tsLeftEdge)
  const firstFront = new Path().move(p.top).curve(p.topCpLeft, p.frontPitchPointCpTop, p.frontPitchPoint)
  const secondFront = new Path().move(p.frontPitchPoint).curve(p.frontPitchPointCpBottom, p.tsLeftEdgeCpRight, p.tsLeftEdge)
  const backTop = new Path().move(p.top).curve_(p.topCpRight, p.backPitchPoint)
  // This is the authored notch guide (the cut outline ends at usLeftEdgeRight).
  const backUnder = new Path().move(u.usTip).curve(u.usTipCpBottom, u.usLeftEdgeCpRight, u.usLeftEdge)
  const split = backTop.length()
  function locate(distance) {
    assert.ok(distance >= 0 && distance <= split + backUnder.length())
    return distance <= split ? { panel: 'top', point: backTop.shiftAlong(distance) }
      : { panel: 'under', point: backUnder.shiftAlong(distance - split) }
  }
  const store = pattern.setStores[0]
  const get = key => store.get('library.twoPartSleeve.' + key)
  const frontStation = get('frontArmholePitchToShoulder')
  const backStation = get('backArmholePitchToShoulder')
  const printedFront = top.snippets.frontSleeveNotch
  const frontArc = front.measureAlong(printedFront.anchor)
  assert.ok(Number.isFinite(frontArc))
  const firstMatch = locate(backStation + frontArc - frontStation)
  const secondCloser = outlineDistance(secondFront, printedFront.anchor) < outlineDistance(firstFront, printedFront.anchor)
  const localArc = (secondCloser ? secondFront : firstFront).measureAlong(printedFront.anchor)
  assert.ok(Number.isFinite(localArc))
  const closestArc = localArc + (secondCloser ? firstFront.length() : 0)
  const inferred = backStation + closestArc - frontStation
  const recovered = locate(inferred)
  const referenceEase = about.version === '4.10.0' ? store.get('sleevecapEase') : get('sleevecapEase')
  assert.ok(Number.isFinite(referenceEase))
  const reference = backStation + referenceEase / 2
  const target = locate(reference)
  const equal = locate(backStation)
  const original = top.snippets.backSleeveNotch || under.snippets.backSleeveNotch
  const originalPanel = top.snippets.backSleeveNotch ? 'top' : original ? 'under' : ''
  const originalLocal = original ? (originalPanel === 'top' ? backTop : backUnder).measureAlong(original.anchor) : null
  assert.ok(!original || Number.isFinite(originalLocal))
  const seamFingerprint = () => [top, under].map(part => part.paths.seam.asPathstring()).join('|')
  const before = seamFingerprint()
  const renderedCount = () => (pattern.render().match(/(?:xlink:)?href="#bnotch"/g) || []).length
  const countBefore = renderedCount()
  if (!original) {
    const destination = recovered.panel === 'top' ? top : under
    destination.snippets.backSleeveNotch = new printedFront.constructor('bnotch', recovered.point)
  }
  const added = renderedCount() - countBefore
  assert.equal(added, original ? 0 : 1)
  assert.equal(before, seamFingerprint())
  const dist = (a, b) => a.panel === b.panel ? a.point.dist(b.point) : null
  return {
    version: about.version, size, ease, present: Number(Boolean(original)), original_panel: originalPanel,
    original_station_mm: original ? originalLocal + (originalPanel === 'under' ? split : 0) : null,
    reference_station_mm: reference, guide_length_mm: split + backUnder.length(),
    reference_panel: target.panel, inferred_panel: recovered.panel, full_ease_mm: referenceEase,
    inferred_station_error_mm: Math.abs(inferred - reference), equal_station_error_mm: Math.abs(backStation - reference),
    first_match_station_error_mm: Math.abs(backStation + frontArc - frontStation - reference),
    first_match_point_error_mm: dist(firstMatch, target),
    inferred_point_error_mm: dist(recovered, target), equal_point_error_mm: dist(equal, target),
    to_old_printed_mm: original ? dist(recovered, { panel: originalPanel, point: original.anchor }) : null,
    front_target_overrun_mm: Math.max(0, frontStation + referenceEase/2 - front.length()),
    front_endpoint_gap_mm: printedFront.anchor.dist(p.tsLeftEdge),
    restored_to_outline_mm: outlineDistance((recovered.panel === 'top' ? top : under).paths.seam, recovered.point),
    svg_marks_added: added, sleeve_outlines_identical: Number(before === seamFingerprint())
  }
}

const remaining = process.argv[3] === '--remaining-sizes'
const testSizes = remaining ? Object.keys(models).filter(name => /^cis(Male|Female)Adult[0-9]+$/.test(name) && !sizes.includes(name)).sort() : sizes
assert.equal(testSizes.length, remaining ? 12 : 8)
const rows = testSizes.flatMap(size => [0, .01, .05, .10].map(ease => draft(size, ease)))
const columns = Object.keys(rows[0])
writeFileSync(process.argv[2], [columns.join(','), ...rows.map(row => columns.map(c => row[c] ?? '').join(','))].join('\n') + '\n')
console.log(about.version, rows.length, 'drafts,', rows.reduce((n, row) => n + row.svg_marks_added, 0), 'marks added')