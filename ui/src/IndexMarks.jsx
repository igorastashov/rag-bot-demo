import React from 'react';
import './index-marks.css';

const tones = ['#f3d6bc','#cce4de','#ded8f0','#d5e2f2','#ece1bc'];
const semantic = '#c4deed', lexical = '#ffd38c';
export function paint(chunks, layer) {
  if (layer === 'vector') return {background:semantic};
  if (layer === 'bm25') return {background:lexical};
  const first = tones[chunks[0] % tones.length];
  if (chunks.length === 1) return {background:first};
  const second = tones[chunks[1] % tones.length];
  return {background:`repeating-linear-gradient(130deg,${first} 0 4px,${second} 4px 8px)`};
}

export function legend(source) {
  return <span className="layer-legend" aria-label="Методы поиска">
    {source.search?.channels?.includes('vector') && <span><i style={paint([], 'vector')}/>По смыслу · фрагмент</span>}
    {source.search?.channels?.includes('bm25') && <span><i style={paint([], 'bm25')}/>По словам · совпадения</span>}
    {!source.search?.channels?.length && 'Метод поиска не сохранён.'}
  </span>;
}

export function IndexKey({chunks, overlap}) {
  if (!chunks.length) return null;
  return <span className="layer-legend" aria-label="Фрагменты индекса">
    {chunks.length<=6 ? chunks.map(seq=><span key={seq}><i style={paint([seq],'index')}/>Фр. {seq+1}</span>) :
      <span>Фрагменты {chunks[0]+1}–{chunks[chunks.length-1]+1}</span>}
    {overlap && <span><i style={paint([0,1],'index')}/>Перекрытие</span>}
  </span>;
}

export function IndexText({ data, page, source, search, target }) {
  const chars = /[\u{10000}-\u{10ffff}]/u.test(data.text) ? Array.from(data.text) : data.text;
  const slice = (a,b) => typeof chars === 'string' ? chars.slice(a,b) : chars.slice(a,b).join('');
  const rows = data.chunks.filter(c => !page || c.page === page);
  const valid = rows.filter(c => c.start >= 0 && c.stop > c.start && c.stop <= chars.length);
  const chosen = valid.filter(c => !search || c.seq === source.chunk_index);
  const unknown = rows.filter(c => c.unplaced && (!search || c.seq === source.chunk_index));
  const intervals = [];
  if (!search) {
    for (const c of chosen) intervals.push({a:c.start,b:c.stop,seq:c.seq,layer:'index'});
  } else if (source.search?.channels?.includes('vector')) {
    const spans = source.search.spans?.length ? source.search.spans : chosen;
    for (const span of spans) {
      const chunk = valid.find(c=>c.start===span.start && c.stop===span.stop) ||
                    valid.find(c=>c.start<=span.start && c.stop>=span.stop);
      if (chunk && span.start<span.stop) intervals.push({a:span.start,b:span.stop,seq:chunk.seq,layer:'vector'});
    }
  }
  if (search && source.search?.channels?.includes('bm25')) {
    for (const {start,stop} of source.search.matches || []) {
      const chunk = valid.find(c=>c.start<=start && c.stop>=stop);
      if (chunk && start < stop) intervals.push({a:start,b:stop,seq:chunk.seq,layer:'bm25'});
    }
  }
  const left = page && valid.length ? Math.min(...valid.map(c=>c.start)) : 0;
  const right = page ? valid.length ? Math.max(...valid.map(c=>c.stop)) : 0 : chars.length;
  const events = new Map();
  const event = (pos) => { if (!events.has(pos)) events.set(pos,{add:[],drop:[]}); return events.get(pos); };
  event(left); event(right);
  for (const item of intervals) { event(item.a).add.push(item); event(item.b).drop.push(item); }
  const focus = search && intervals.length ? Math.min(...intervals.map(item=>item.a)) : chosen[0]?.start;
  if (focus != null) event(focus);
  const points = [...events.keys()].sort((a,b)=>a-b), active = new Set();
  const overlap = valid.some((c,i)=>i>0 && c.start<valid[i-1].stop);
  return <>{!search && <IndexKey chunks={rows.map(c=>c.seq)} overlap={overlap}/>}
    <div className="reader-body index-text">{points.slice(0,-1).map((pos,i)=>{
    const {add,drop} = events.get(pos);
    drop.forEach(x=>active.delete(x)); add.forEach(x=>active.add(x));
    const items = [...active], seqs = [...new Set(items.map(x=>x.seq))].sort((a,b)=>a-b);
    const layer = items.some(x=>x.layer==='bm25') ? 'bm25' : items[0]?.layer;
    const content = slice(pos,points[i+1]);
    if (!layer) return <span key={pos} ref={search && pos===focus ? target:null}>{content}</span>;
    const starts = add.filter(x=>x.layer==='index').map(x=>x.seq+1);
    return <mark key={pos} className={'indexed-range layer-'+layer} data-chunks={seqs.join(',')} data-layer={layer}
      title={'Фрагмент '+seqs.map(x=>x+1).join(' + ')} style={paint(seqs,layer)}
      ref={search && pos===focus ? target:null}>{starts.length>0 && <sup className="chunk-number">{starts.join('·')}</sup>}{content}</mark>;
  })}{unknown.map(c=><section key={c.seq} className="unplaced-chunk"><small>Фрагмент {c.seq+1} · положение в тексте не сохранено</small><div>{c.unplaced}</div></section>)}
    {!search && (data.table_chunks || []).filter(r=>!page || r.page===page).map(r=>
      <section key={'table-'+r.seq} className="unplaced-chunk"><small>Строка таблицы · фр. {r.seq+1}</small><div>{r.text}</div></section>)}
    {!rows.length && <p className="reader-location">Для этой страницы в индексе нет фрагментов.</p>}
  </div></>;
}

export function PaperLayers({ marks }) {
  const labelled = new Set();
  return marks.flatMap(({boxes,chunks,layer},i)=>boxes.map(([a,b,c,d],j)=>{
    const fresh = layer==='index' ? chunks.filter(n=>!labelled.has(n)) : [];
    fresh.forEach(n=>labelled.add(n));
    return <mark key={i+'-'+j} className={'paper-mark indexed-box layer-'+layer} data-chunks={chunks.join(',')}
      data-layer={layer} aria-label={'Фрагмент '+chunks.map(n=>n+1).join(' + ')} style={{...paint(chunks,layer),
        left:(a*100)+'%',top:(b*100)+'%',width:((c-a)*100)+'%',height:((d-b)*100)+'%'}}>
      {fresh.length>0 && <sup className="chunk-number">{fresh.map(n=>n+1).join('·')}</sup>}
    </mark>;
  }));
}
