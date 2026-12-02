import React, {useEffect, useRef, useState} from 'react';
import {Network} from 'vis-network/standalone';

const pair = (edge, names) => names.get(edge.source) + ' — ' + names.get(edge.target);

export default function KnowledgeGraph({graph, onSource}) {
  const canvas = useRef(null);
  const network = useRef(null);
  const [selected,setSelected] = useState(null);
  const [listOpen,setListOpen] = useState(false);
  const names = new Map(graph.nodes.map(n=>[n.id,n.label || n.id]));
  const edge = graph.edges[selected];
  useEffect(() => {
    const nodes = graph.nodes.map(n=>({id:n.id,label:n.label || n.id}));
    const edges = graph.edges.map((e,id)=>{
      const label=(e.label || e.facts[0]?.text || '').split(/<SEP>|[,;\n]/)[0];
      return {id,from:e.source,to:e.target,label:label.length>36 ? label.slice(0,35)+'…' : label};
    });
    const net = new Network(canvas.current,{nodes,edges},{
      layout:{randomSeed:171, improvedLayout:nodes.length < 200},
      nodes:{shape:'dot',size:9,borderWidth:1,color:{background:'#dac5af',border:'#a58a70',
        highlight:{background:'#d18d68',border:'#964829'}},font:{face:'Georgia',color:'#45382e',size:15}},
      edges:{width:1.2,selectionWidth:2.5,color:{color:'#b6a797',highlight:'#a24d30',inherit:false},
        smooth:{type:'continuous'},font:{size:11,face:'system-ui',color:'#705d4d',background:'#fffdf9',strokeWidth:0,align:'middle'}},
      interaction:{hover:true,hoverConnectedEdges:false,selectConnectedEdges:false,tooltipDelay:250},
      physics:{solver:'barnesHut',barnesHut:{gravitationalConstant:-4500,springLength:170,avoidOverlap:.65},
        stabilization:{iterations:200,fit:true}},
    });
    network.current=net;
    net.on('click',({edges:ids,nodes:chosen})=>{
      if (!chosen.length && ids.length) {setSelected(ids[0]); setListOpen(false);}
    });
    net.once('stabilizationIterationsDone',()=>{net.stopSimulation();net.fit({animation:false});});
    return ()=>{net.destroy();network.current=null;};
  },[graph]);
  function choose(index) {
    setSelected(index);
    network.current?.selectEdges([index]);
    setListOpen(false);
  }
  return <div className="knowledge-layout">
    <div className="knowledge-map">
      <div className="knowledge-canvas" ref={canvas} role="group" aria-label="Полный граф сущностей и связей"/>
      <button className="quiet graph-fit" onClick={()=>network.current?.fit({animation:false})}>Весь граф</button>
    </div>
    <aside className="knowledge-inspector" aria-label="Факты и источники">
      <button className="quiet graph-list-toggle" aria-expanded={listOpen} onClick={()=>setListOpen(!listOpen)}>
        {listOpen?'Скрыть список':'Список связей'} · {graph.edges.length}</button>
      {listOpen && <ul className="relation-list">{graph.edges.map((e,i)=><li key={i}>
        <button onClick={()=>choose(i)}>{pair(e,names)}</button></li>)}</ul>}
      {edge ? <section className="relation-facts"><h3>{pair(edge,names)}</h3>
        {edge.facts.map((fact,i)=><div className="relation-fact" key={i}><p>{fact.text}</p>
          {fact.sources.map((s,j)=><button key={j} className="source-link graph-citation" onClick={()=>onSource(s)}>
            {s.name}{s.page?' · стр. '+s.page:''}<q>{s.anchors[0]}</q></button>)}
          {!fact.sources.length && <small>Точная цитата не установлена.</small>}
        </div>)}
        {edge.facts.some(f=>!f.sources.length) && edge.chunks?.length>0 &&
          <details><summary>Источники извлечения</summary>
            {edge.chunks.flatMap(k=>graph.origins[k] || []).map((s,i)=>
              <button className="source-link graph-citation" key={i} onClick={()=>onSource(s)}>{s.name}{s.page?' · стр. '+s.page:''}</button>)}</details>}
      </section> : <p className="graph-hint">Нажмите на линию, чтобы прочитать факт и открыть источник.</p>}
    </aside>
  </div>;
}
