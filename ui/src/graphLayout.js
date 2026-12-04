// Place adjacent entities near each other on a hex grid. Each occupied cell owns
// one node, independently of label length or the number of neighbours of a hub.
const ROOT3 = Math.sqrt(3);
const spacing = 52;
const point = (q,r) => ({x:spacing*(q+r/2),y:spacing*ROOT3/2*r});
const directions = [[1,0],[0,1],[-1,1],[-1,0],[0,-1],[1,-1]];
const compare = (a,b) => a < b ? -1 : a > b ? 1 : 0;

function freeCell(occupied, frontiers, q, r) {
  const cq=Math.round(q), cr=Math.round(r);
  const centre=`${cq},${cr}`;
  if (!occupied.has(centre)) return [cq,cr];
  for (let radius=frontiers.get(centre) || 1;;radius++) {
    let a=cq, b=cr-radius, best=null, min=Infinity;
    for (const [da,db] of directions) {
      for (let i=0;i<radius;i++,a+=da,b+=db) {
        if (occupied.has(`${a},${b}`)) continue;
        const x=a-q, y=b-r;
        const distance=x*x+x*y+y*y+.08*(a*a+a*b+b*b);
        if (distance<min) { best=[a,b]; min=distance; }
      }
    }
    if (best) { frontiers.set(centre,radius); return best; }
  }
}

export function layoutGraph(nodes, edges, aspect=1.5) {
  const neighbours=new Map(nodes.map(n=>[n.id,new Set()]));
  for (const {source,target} of edges) {
    if (source===target || !neighbours.has(source) || !neighbours.has(target)) continue;
    neighbours.get(source).add(target);
    neighbours.get(target).add(source);
  }
  const byDegree=(a,b)=>neighbours.get(b).size-neighbours.get(a).size || compare(a,b);
  const visited=new Set(), components=[];
  for (const root of [...neighbours.keys()].sort(byDegree)) {
    if (visited.has(root)) continue;
    const queue=[root], cells=new Map(), occupied=new Set(), frontiers=new Map(), positions=[];
    visited.add(root);
    let left=0, right=0, top=0, bottom=0;
    for (let i=0;i<queue.length;i++) {
      const id=queue[i], adjacent=[...neighbours.get(id)].sort(byDegree);
      let sumQ=0, sumR=0, count=0;
      for (const next of adjacent) {
        if (!visited.has(next)) { visited.add(next); queue.push(next); }
        if (cells.has(next)) { const [q,r]=cells.get(next); sumQ+=q; sumR+=r; count++; }
      }
      const [q,r]=freeCell(occupied,frontiers,sumQ/(count || 1),sumR/(count || 1));
      cells.set(id,[q,r]); occupied.add(`${q},${r}`);
      const p=point(q,r);
      // Small, bounded displacement separates spokes which would otherwise lie
      // exactly on top of each other along a row of cells.
      p.x+=5*Math.sin(i*2.39996); p.y+=5*Math.sin(i*1.713);
      left=Math.min(left,p.x); right=Math.max(right,p.x);
      top=Math.min(top,p.y); bottom=Math.max(bottom,p.y);
      positions.push({id,...p,degree:adjacent.length});
    }
    components.push({positions,left,top,width:right-left+spacing*1.4,height:bottom-top+spacing*1.4});
  }
  components.sort((a,b)=>b.height-a.height || b.width-a.width);
  const targetWidth=Math.sqrt(components.reduce((s,c)=>s+c.width*c.height,0)*Math.max(.5,Math.min(3,aspect)));
  const result=new Map();
  let x=0, y=0, rowHeight=0;
  for (const c of components) {
    if (x && x+c.width>targetWidth) { x=0; y+=rowHeight; rowHeight=0; }
    for (const p of c.positions) result.set(p.id,{...p,x:p.x+x-c.left,y:p.y+y-c.top});
    x+=c.width; rowHeight=Math.max(rowHeight,c.height);
  }
  return result;
}

// All annotation geometry is in screen pixels so text stays readable at any
// zoom. Reserve the circles first, then offer a label only where it fits.
export function graphLabels(points, edges, width, height, scale, measure, selection, obstacles=[]) {
  const grid=new Map(), labels=[];
  const bucket=48;
  function cells(box) {
    const keys=[];
    for (let x=Math.floor(box.x/bucket);x<=Math.floor((box.x+box.w)/bucket);x++)
      for (let y=Math.floor(box.y/bucket);y<=Math.floor((box.y+box.h)/bucket);y++) keys.push(`${x}:${y}`);
    return keys;
  }
  function reserve(box) {
    for (const key of cells(box)) { if (!grid.has(key)) grid.set(key,[]); grid.get(key).push(box); }
  }
  function available(b) {
    if (b.x<3 || b.y<3 || b.x+b.w>width-3 || b.y+b.h>height-3) return false;
    return cells(b).every(key=>!(grid.get(key)||[]).some(a=>
      a.x<b.x+b.w && a.x+a.w>b.x && a.y<b.y+b.h && a.y+a.h>b.y));
  }
  function fitText(text, maxWidth) {
    if (measure(text)<=maxWidth) return text;
    let lo=0, hi=text.length;
    while (lo<hi) {
      const m=Math.ceil((lo+hi)/2);
      if (measure(text.slice(0,m)+'…')<=maxWidth) lo=m; else hi=m-1;
    }
    return text.slice(0,lo).trimEnd()+'…';
  }
  const visible=points.filter(p=>p.x>=-30 && p.y>=-30 && p.x<=width+30 && p.y<=height+30);
  obstacles.forEach(reserve);
  for (const p of visible) reserve({x:p.x-p.r-2,y:p.y-p.r-2,w:p.r*2+4,h:p.r*2+4});
  const maxLabels=Math.max(2,Math.floor(width*height/(scale<.7 ? 9000 : 3200)));
  function place(id,kind,text,locations,maxWidth) {
    if (!text || labels.length>=maxLabels) return;
    const label=fitText(text,maxWidth), w=measure(label)+8, h=18;
    for (const [x,y] of locations(w,h)) {
      const box={x,y,w,h};
      if (!available(box)) continue;
      const item={id,kind,label,...box};
      reserve(box); labels.push(item); return item;
    }
  }
  const byId=new Map(points.map(p=>[p.id,p]));
  function edgeLabel(e) {
    const a=byId.get(e.source), b=byId.get(e.target);
    if (!a || !b || e.parallel || a===b) return;
    const x=(a.x+b.x)/2, y=(a.y+b.y)/2, length=Math.hypot(a.x-b.x,a.y-b.y);
    if (x<0 || y<0 || x>width || y>height || length<58) return;
    place(e.id,'edge',e.text,(w,h)=>[[x-w/2,y-h/2]],Math.min(155,length*.8));
  }
  const selectedEdge=selection?.kind==='edge' ? edges[selection.id] : null;
  if (selectedEdge) edgeLabel(selectedEdge);
  const priority=p=>selection?.kind==='node' && selection.id===p.id ? 2 :
    selectedEdge && (selectedEdge.source===p.id || selectedEdge.target===p.id) ? 1 : 0;
  visible.sort((a,b)=>priority(b)-priority(a) || b.degree-a.degree || compare(a.id,b.id));
  const maxDegree=visible.reduce((d,p)=>Math.max(d,p.degree),0);
  let leaders=0;
  for (const p of visible) {
    if (labels.length>=maxLabels) break;
    const d=p.r+4, maxWidth=scale<.7 ? 135 : 205;
    const near=place(p.id,'node',p.label,(w,h)=>[[p.x+d,p.y-h/2],[p.x-w-d,p.y-h/2],
      [p.x-w/2,p.y+d],[p.x-w/2,p.y-d-h]],maxWidth);
    if (near || leaders>=3 || (!priority(p) && p.degree<Math.max(4,maxDegree*.4))) continue;
    // At overview scale a hub can be surrounded on every side. Put the name
    // in the nearest free space with a single leader back to its own circle.
    const far=place(p.id,'node',p.label,(w,h)=>{
      const options=[];
      for (let distance=28;distance<=220;distance+=24) {
        for (const [dx,dy] of [[1,0],[-1,0],[0,-1],[0,1],[.7,-.7],[-.7,-.7],[.7,.7],[-.7,.7]]) {
          options.push([p.x+dx*distance-(dx<0?w:dx===0?w/2:0),p.y+dy*distance-h/2]);
        }
      }
      return options;
    },Math.min(maxWidth,Math.max(76,width*.18)));
    if (far) { far.anchor={x:p.x,y:p.y}; leaders++; }
  }
  for (const e of edges) {
    if (labels.length>=maxLabels) break;
    if (e!==selectedEdge) edgeLabel(e);
  }
  return labels;
}
