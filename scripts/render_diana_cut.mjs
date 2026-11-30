// Plot the native sewing lines and notch anchors at their original millimetre scale.
export function renderCut(pieces) {
  const labels = {'diana.front':'Front · cut on fold','diana.back':'Back · cut on fold','diana.sleeve':'Sleeve · cut two'}
  let x=9, height=0
  const drawings=[]
  for (const {part,seam,notches} of pieces) {
    if (!(part in labels)) throw Error('Unsupported Diana piece')
    const points=seam.flatMap(([, ...p])=>p)
    const xs=points.map(p=>p[0]), ys=points.map(p=>p[1])
    const xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys)
    const d=seam.map(([op,to,cp1,cp2])=>{
      if (op==='close') return 'Z'
      if (op==='curve') return 'C'+[cp1,cp2,to].map(p=>p.join(' ')).join(' ')
      if (op==='move' || op==='line') return (op==='move'?'M':'L')+to.join(' ')
      throw Error('Unsupported native path command')
    }).join(' ')
    const marks=notches.map(([,type,[px,py],attrs])=>{
      if (!['notch','bnotch'].includes(type) || Object.keys(attrs).length) throw Error('Unrecognized notch')
      const symbol=type==='notch'?'<circle r="1.4" fill="#155860"/>':
        '<path d="M-1.1 -1.1L1.1 1.1 M1.1 -1.1L-1.1 1.1" stroke="#155860" stroke-width=".45"/>'
      return '<g transform="translate('+px+' '+py+')"><circle r="2.8" fill="white" stroke="#155860" stroke-width=".45"/>'+symbol+'</g>'
    }).join('')
    drawings.push('<text x="'+x+'" y="20" font-size="6">'+labels[part]+'</text>'+
      '<g transform="translate('+(x-xmin)+' '+(32-ymin)+')"><path d="'+d+
      '" fill="none" stroke="#182b32" stroke-width=".55"/>'+marks+'</g>')
    x+=xmax-xmin+20
    height=Math.max(height,32+ymax-ymin)
  }
  height+=18
  return '<svg xmlns="http://www.w3.org/2000/svg" width="'+x+'mm" height="'+height+'mm" viewBox="0 0 '+x+' '+height+'">'+
    '<g font-family="sans-serif" fill="#182b32"><text x="9" y="9" font-size="4">Diana 4.10.2 · sewing lines · no seam allowance</text>'+
    drawings.join('')+'<path d="M9 '+(height-7)+'h50m0 -2v4m-50 -4v4" stroke="#182b32" fill="none" stroke-width=".5"/>'+
    '<text x="63" y="'+(height-5.5)+'" font-size="4">50 mm</text></g></svg>'
}
