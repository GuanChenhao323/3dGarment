// Recover the missing back double notch in the released FreeSewing Carlton draft.
import { readFileSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

function frontSpan(Path, Bezier, a, b, c, d, anchor) {
  const path = new Path().move(a).curve(b, c, d)
  const curve = new Bezier([a, b, c, d].map(p => ({ x: p.x, y: p.y })))
  return { path, distance: curve.project(anchor).d }
}

export function inferCarltonBackNotch(top, under, frontStation, backStation, Bezier) {
  if (!Number.isFinite(frontStation) || !Number.isFinite(backStation)) {
    throw new Error('The front and back bodice pitch-to-shoulder stations are required')
  }
  const anchor = top.snippets.frontSleeveNotch?.anchor
  if (!anchor) throw new Error('The front sleeve notch is missing')
  const Path = top.paths.seam.constructor
  const p = top.points
  const u = under.points
  const first = frontSpan(Path, Bezier, p.top, p.topCpLeft, p.frontPitchPointCpTop, p.frontPitchPoint, anchor)
  const second = frontSpan(Path, Bezier, p.frontPitchPoint, p.frontPitchPointCpBottom, p.tsLeftEdgeCpRight, p.tsLeftEdge, anchor)
  const onSecond = second.distance < first.distance
  const local = (onSecond ? second : first).path.measureAlong(anchor)
  if (!Number.isFinite(local)) throw new Error('The front notch could not be located on its guide')
  const frontArc = local + (onSecond ? first.path.length() : 0)
  // Carlton allocates equal absolute amounts of additional ease to these two stations.
  const station = backStation + frontArc - frontStation
  const upper = new Path().move(p.top).curve_(p.topCpRight, p.backPitchPoint)
  const lower = new Path().move(u.usTip).curve(u.usTipCpBottom, u.usLeftEdgeCpRight, u.usLeftEdge)
  const split = upper.length()
  if (station < 0 || station > split + lower.length()) throw new Error('Recovered back station is outside the notch guide')
  return station <= split
    ? { panel: 'top', point: upper.shiftAlong(station), station }
    : { panel: 'under', point: lower.shiftAlong(station - split), station }
}

export function restoreCarltonBackNotch(pattern, Bezier, set = 0) {
  const top = pattern.parts[set]?.['carlton.topsleeve']
  const under = pattern.parts[set]?.['carlton.undersleeve']
  if (!top || !under) throw new Error('Both drafted Carlton sleeve panels are required')
  if (top.snippets.backSleeveNotch || under.snippets.backSleeveNotch) return { added: false }
  const store = pattern.setStores[set]
  const { point, panel, station } = inferCarltonBackNotch(top, under,
    store.get('library.twoPartSleeve.frontArmholePitchToShoulder'),
    store.get('library.twoPartSleeve.backArmholePitchToShoulder'), Bezier)
  const part = panel === 'top' ? top : under
  part.snippets.backSleeveNotch = new top.snippets.frontSleeveNotch.constructor('bnotch', point)
  return { added: true, panel, station }
}

async function main() {
  const [input, output] = process.argv.slice(2)
  if (!input || !output) throw new Error('Usage: node repair_carlton_back_notch.mjs SETTINGS.json OUTPUT.svg')
  const req = createRequire(resolve('package.json'))
  const load = name => import(pathToFileURL(req.resolve(name)).href)
  const { Carlton } = await load('@freesewing/carlton')
  const { Bezier } = await load('bezier-js')
  const config = JSON.parse(readFileSync(input, 'utf8'))
  if (config.standardSize) {
    if (config.measurements) throw new Error('Choose either standardSize or measurements')
    const models = await load('@freesewing/models')
    config.measurements = models[config.standardSize]
    if (!config.measurements) throw new Error('Unknown standard size')
    delete config.standardSize
  }
  const pattern = new Carlton(config)
  pattern.draft()
  const repairs = Object.keys(pattern.parts).map(set => restoreCarltonBackNotch(pattern, Bezier, set))
  writeFileSync(output, pattern.render(), { flag: 'wx' })
  console.log(JSON.stringify(repairs))
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await main()
}
