import React, {useEffect, useMemo, useRef, useState} from 'react';
import {Network} from 'vis-network/standalone';
import {graphLabels, layoutGraph} from './graphLayout';

const pair = (edge, names) => names.get(edge.source) + ' — ' + names.get(edge.target);
const pairKey = e => JSON.stringify([e.source,e.target].sort());
function relations(edges) {
  const counts=new Map(), seen=new Map();
  for (const e of edges) counts.set(pairKey(e),(counts.get(pairKey(e)) || 0)+1);
  return edges.map((e,id)=>{
    const key=pairKey(e), n=counts.get(key), index=seen.get(key) || 0;
    seen.set(key,index+1);
    const text=(e.label || e.facts?.[0]?.text || '').split(/<SEP>|&lt;SEP&gt;|\n/)[0].trim();
    const offset=index-(n-1)/2;
    const direction=e.source<e.target ? offset : -offset;
    const smooth=offset ? {enabled:true,type:direction>0?'curvedCW':'curvedCCW',roundness:.9*(1-Math.exp(-.42*Math.abs(offset)))} : false;
    return {...e,id,text,parallel:n>1,smooth,loop:{size:20+8*index,angle:Math.PI/4+index*.8}};
  });
}

export default function KnowledgeGraph({graph, onSource}) {
  const canvas=useRef(null), toolbar=useRef(null), network=useRef(null), selection=useRef(null);
  const [selected,setSelected]=useState(null), [listOpen,setListOpen]=useState(false);
  const names=useMemo(()=>new Map(graph.nodes.map(n=>[n.id,n.label || String(n.id)])),[graph.nodes]);
  const links=useMemo(()=>relations(graph.edges),[graph.edges]);
  const isolated=useMemo(()=>{
    const connected=new Set(links.flatMap(e=>[e.source,e.target]));
    return graph.nodes.filter(n=>!connected.has(n.id));
  },[graph.nodes,links]);
  function choose(kind,id) {
    const next=kind ? {kind,id} : null;
    selection.current=next; setSelected(next); setListOpen(false);
    if (kind==='edge') network.current?.selectEdges([id]);
    else if (kind==='node') network.current?.selectNodes([id],true);
    else network.current?.unselectAll();
    network.current?.redraw();
  }
  useEffect(()=>{
    const el=canvas.current;
    const positions=layoutGraph(graph.nodes,links,el.clientWidth/Math.max(1,el.clientHeight));
    const nodes=[...positions.values()].map(n=>({...n,label:names.get(n.id),size:6+Math.min(4,Math.log2(1+n.degree))}));
    const net=new Network(el,{
      nodes:nodes.map(({id,x,y,size})=>({id,x,y,size})),
      edges:links.map(e=>({id:e.id,from:e.source,to:e.target,smooth:e.smooth,selfReference:e.loop}))
    },{
      layout:{improvedLayout:false},physics:false,
      nodes:{shape:'dot',fixed:true,borderWidth:1,color:{background:'#d9bfa5',border:'#8e725b',
        highlight:{background:'#ce8261',border:'#913a21'}}},
      edges:{width:1.15,selectionWidth:2.5,smooth:false,color:{color:'#b8a797',highlight:'#a24d30',inherit:false}},
      interaction:{dragNodes:false,selectConnectedEdges:false,hover:false}
    });
    network.current=net; selection.current=null; setSelected(null); setListOpen(false);
    let labels=[];
    const widths=new Map();
    net.on('afterDrawing',ctx=>{
      const width=el.clientWidth, height=el.clientHeight;
      if (!width || !height) return;
      const scale=net.getScale(), ratio=ctx.canvas.width/width;
      const projected=nodes.map(n=>({...n,...net.canvasToDOM(n),r:n.size*scale}));
      ctx.save(); ctx.setTransform(ratio,0,0,ratio,0,0); ctx.font='12px system-ui'; ctx.textBaseline='middle';
      const measure=text=>{
        if (!widths.has(text)) widths.set(text,ctx.measureText(text).width);
        return widths.get(text);
      };
      const tools=toolbar.current;
      const obstacles=tools ? [{x:tools.offsetLeft-3,y:tools.offsetTop-3,w:tools.offsetWidth+6,h:tools.offsetHeight+6}] : [];
      labels=graphLabels(projected,links,width,height,scale,measure,selection.current,obstacles);
      ctx.strokeStyle='#896953'; ctx.lineWidth=.85;
      for (const {x,y,w,h,anchor} of labels) {
        if (!anchor) continue;
        const endX=Math.max(x,Math.min(x+w,anchor.x)), endY=Math.max(y,Math.min(y+h,anchor.y));
        ctx.beginPath(); ctx.moveTo(anchor.x,anchor.y); ctx.lineTo(endX,endY); ctx.stroke();
      }
      for (const item of labels) {
        ctx.fillStyle='#fffdf9'; ctx.fillRect(item.x+1,item.y+1,item.w-2,item.h-2);
        ctx.fillStyle=item.kind==='edge'?'#846851':'#45382e';
        ctx.fillText(item.label,item.x+4,item.y+item.h/2);
      }
      ctx.restore();
    });
    net.on('click',({pointer,nodes:ids,edges})=>{
      const p=pointer.DOM, label=labels.find(b=>p.x>=b.x && p.x<=b.x+b.w && p.y>=b.y && p.y<=b.y+b.h);
      if (label) choose(label.kind,label.id);
      else if (ids.length) choose('node',ids[0]);
      else if (edges.length) choose('edge',edges[0]);
      else choose(null);
    });
    net.fit({animation:false});
    return ()=>{net.destroy();network.current=null;};
  },[graph.nodes,links,names]);
  function zoom(factor) {
    const net=network.current;
    if (net) net.moveTo({scale:Math.max(.03,Math.min(8,net.getScale()*factor)),animation:false});
  }
  const edge=selected?.kind==='edge' ? links[selected.id] : null;
  const node=selected?.kind==='node' ? selected.id : null;
  const adjacent=node!=null ? links.filter(e=>e.source===node || e.target===node) : [];
  function edgeList(edges) {
    return <ul className="relation-list">{edges.map(e=><li key={e.id}>
      <button onClick={()=>choose('edge',e.id)}>{pair(e,names)}
        {e.parallel && e.text && <small className="parallel-relation">{e.text}</small>}</button></li>)}</ul>;
  }
  return <div className="knowledge-layout">
    <div className="knowledge-map">
      <div className="knowledge-canvas" ref={canvas} role="group" aria-label="Полный граф сущностей и связей"/>
      <div className="graph-viewport-tools" ref={toolbar}>
        <button className="quiet" aria-label="Уменьшить граф" onClick={()=>zoom(1/1.5)}>−</button>
        <button className="quiet" aria-label="Увеличить граф" onClick={()=>zoom(1.5)}>+</button>
        <button className="quiet" onClick={()=>network.current?.fit({animation:false})}>Весь граф</button>
      </div>
    </div>
    <aside className="knowledge-inspector" aria-label="Факты и источники">
      <button className="quiet graph-list-toggle" aria-expanded={listOpen} onClick={()=>setListOpen(!listOpen)}>
        {listOpen?'Скрыть список':'Список связей'} · {links.length}</button>
      {listOpen && <>{edgeList(links)}{isolated.length>0 && <details><summary>Без связей · {isolated.length}</summary>
        <ul className="relation-list">{isolated.map(n=><li key={n.id}><button onClick={()=>choose('node',n.id)}>{names.get(n.id)}</button></li>)}</ul>
      </details>}</>}
      {!listOpen && (edge ? <section className="relation-facts"><h3>{pair(edge,names)}</h3>
        {edge.label && <p className="relation-caption">{edge.label.replace(/<SEP>|&lt;SEP&gt;/g,' · ')}</p>}
        {(edge.facts || []).map((fact,i)=><div className="relation-fact" key={i}><p>{fact.text}</p>
          {(fact.sources || []).map((s,j)=><button key={j} className="source-link graph-citation" onClick={()=>onSource(s)}>
            {s.name}{s.page?' · стр. '+s.page:''}{s.anchors?.[0] && <q>{s.anchors[0]}</q>}</button>)}
          {!fact.sources?.length && <small>Точная цитата не установлена.</small>}
        </div>)}
        {(!edge.facts?.length || edge.facts.some(f=>!f.sources?.length)) && edge.chunks?.length>0 &&
          <details><summary>Источники извлечения</summary>
            {edge.chunks.flatMap(k=>graph.origins?.[k] || []).map((s,i)=>
              <button className="source-link graph-citation" key={i} onClick={()=>onSource(s)}>{s.name}{s.page?' · стр. '+s.page:''}</button>)}</details>}
      </section> : node!=null ? <section className="relation-facts"><h3>{names.get(node)}</h3>
        {adjacent.length ? edgeList(adjacent) : <p className="graph-hint">У этой сущности нет связей.</p>}
      </section> : <p className="graph-hint">Нажмите на связь, чтобы увидеть факт и источник. Приблизьте граф, чтобы увидеть больше подписей.</p>)}
    </aside>
  </div>;
}
