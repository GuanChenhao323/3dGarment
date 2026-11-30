// Read a complete cut-on-fold Sandy panel and its straight, non-overlapping waistband.
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
const mid=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2]

function length(a,b,c,d,tol) {
  const chord=distance(a,d), polygon=distance(a,b)+distance(b,c)+distance(c,d)
  if(polygon-chord<=tol) return (chord+polygon)/2
  const ab=mid(a,b),bc=mid(b,c),cd=mid(c,d),l=mid(ab,bc),r=mid(bc,cd),m=mid(l,r)
  return length(a,ab,l,m,tol/2)+length(m,r,cd,d,tol/2)
}

export function measure({skirt,band}) {
  if(skirt.map(op=>op[0]).join()!=='move,curve,curve,line,curve,curve,line,close' ||
     band.map(op=>op[0]).join()!=='move,line,line,line,line,close')
    throw Error('Expected one native half-circle panel and a straight band')
  for(const op of [...skirt,...band]) for(const point of op.slice(1))
    if(point.length!==2 || !point.every(Number.isFinite)) throw Error('Invalid paper point')
  const waist=2*[4,5].reduce((s,i)=>{
    const [,to,c1,c2]=skirt[i]
    return s+length(skirt[i-1][1],c1,c2,to,.00025)
  },0)
  return {skirt:waist,band:distance(band[1][1],band[2][1]),radial:distance(skirt[2][1],skirt[3][1])}
}
