import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { PageReading } from './DocumentMarkdown';
import { FlowView } from './Flow';
import './searchEvidence.css';
import { IndexText, IndexKey, PaperLayers, legend } from './IndexMarks';

function sourceLabel(ref) {
  const page = ref.page ? ' · стр. ' + ref.page : '';
  if (ref.table_row) return ref.name + page + ' · строка таблицы';
  if (ref.context_kind === 'page_text') return ref.name + page;
  return ref.name + page + (ref.kind === 'page' ? ' · ' + ref.region_label :
    ref.chunk_index != null ? ' · фр. ' + (ref.chunk_index + 1) : '');
}

const formatScore = value => Number(value).toLocaleString('ru', {maximumSignificantDigits:4});
const metricName = metric => ({l2:'Расстояние L2²', cosine:'Косинусное расстояние',
  ip:'Расстояние по скалярному произведению', bm25:'BM25', rrf:'RRF'})[metric] || metric;

function Excerpt({hit, matches}) {
  if (!hit.text || !hit.span || hit.context_span) return hit.preview ? <p>{hit.preview}</p> : null;
  const chars = Array.from(hit.text);
  const matchesInChunk = matches.filter(m=>hit.span[0]<=m.start && m.stop<=hit.span[1])
    .sort((a,b)=>a.start-b.start || b.stop-a.stop);
  const start = matchesInChunk.length ? Math.max(0,matchesInChunk[0].start-hit.span[0]-55) : 0;
  const stop = Math.min(chars.length,start+230);
  let cursor = start;
  const content = [];
  for (const match of matchesInChunk) {
    const a=match.start-hit.span[0], b=Math.min(match.stop-hit.span[0],stop);
    if (a<cursor || a>=stop) continue;
    content.push(chars.slice(cursor,a).join(''), <mark key={a}>{chars.slice(a,b).join('')}</mark>);
    cursor = b;
  }
  content.push(chars.slice(cursor,stop).join(''));
  return <p className="retrieval-preview"><span className={hit.search?.channels.includes('vector')?'meaning-match':''}>
    {start>0?'…':''}{content}{stop<chars.length?'…':''}</span></p>;
}

function Hits({ hits, onSource, metric, searchView=false, term=null }) {
  return <ol className="hit-list">{hits.map((hit,i)=>{
    const origins=hit.search?.origins || [];
    const matches=(hit.search?.matches || []).filter(m=>!term || m.term===term);
    const view = searchView ? {...hit, view:'search', ...(term && {search:{...hit.search,matches}})} : hit;
    return <li key={i} value={hit.rank || i+1}>
      <button className="source-link" onClick={()=>onSource(view)}>{sourceLabel(hit)}</button>
      {hit.selected != null && <small>{hit.selected ? (
        hit.selection_rank ? 'Отобран № ' + hit.selection_rank : 'Отобран') : 'Вне отбора'}
        {hit.selection_reason==='fusion' && ' · из лидеров объединённой выдачи'}
        {hit.selection_reason==='coverage' && (hit.table_row ? ' · отдельная строка' : hit.page ? ' · отдельная страница' : ' · отдельный фрагмент')}</small>}
      {metric==='cross_encoder' && <small>Место после объединения {hit.rrf_rank} → после оценки {hit.rank} · балл {formatScore(hit.score)}</small>}
      {hit.context_kind==='page_text' && <small>В контексте вся страница · найденных фрагментов: {hit.context_chunks.length}</small>}
      <Excerpt hit={hit} matches={matches}/>
      {!!origins.length && <details className="search-ranks"><summary>Позиции в поиске</summary>
        {origins.map(o=><small key={[o.chunk_index,o.channel,o.query_number].join('-')}>
          {o.channel==='bm25'?'По словам':('По смыслу · формулировка '+o.query_number)} · место {o.rank}
          {' · '+metricName(o.metric)+' '+formatScore(o.score)}</small>)}
        {metric==='rrf' && <small>RRF {formatScore(hit.score)}</small>}
      </details>}
      {!origins.length && metric && hit.score!=null && <small>{metricName(metric)} {formatScore(hit.score)}</small>}
    </li>;
  })}</ol>;
}

function LexicalHits({group,onSource}) {
  const [term,setTerm]=useState(null);
  const chosen=group.terms.includes(term)?term:null;
  const hits=chosen?group.hits.filter(h=>h.search?.matched_terms?.includes(chosen) ||
    h.search?.matches.some(m=>m.term===chosen)):group.hits;
  return <>
    <div className="search-terms" role="group" aria-label="Слова поиска">
      {group.terms.map(t=><button key={t} type="button" aria-pressed={t===chosen}
        onClick={()=>setTerm(t===chosen?null:t)}>{group.labels?.[t] || t}</button>)}
    </div>
    {hits.length ? <Hits hits={hits} onSource={onSource} metric="bm25" searchView term={chosen}/> :
      <p>{chosen?'В этой выдаче совпадений нет.':'Совпадений нет.'}</p>}
  </>;
}

export function Sources({ sources = [], answer = '', onSource }) {
  if (!sources.length) return null;
  const cited = new Set(Array.from(answer.matchAll(/#source-(\d+)/g), m=>Number(m[1])));
  return <details className="sources"><summary>{cited.size?'Источники ответа':'Фрагменты поиска'}</summary>
    <ol>{sources.map((s,i)=>(!cited.size || cited.has(i+1)) && <li key={i} value={i+1}>
      <button className="source-link" onClick={()=>onSource(s)}>{sourceLabel(s)}</button></li>)}</ol>
  </details>;
}

export function TraceView({ steps = [], live = false, onSource, children }) {
  return <FlowView steps={steps} live={live} answer={children} renderDetails={step=><>
    {/(?:^|-)queries$/.test(step.id) && step.queries ?
      <ol className="search-queries">{step.queries.map((q,i)=><li key={i}>{q}</li>)}</ol> :
      step.queries?.map((q,i)=><div className="step-reading" key={i}><PageReading text={q} /></div>)}
    {(step.calculation?.operands || step.analysis?.operands || step.inputs)?.map((op,i)=><p key={i}>{op.label || op.ref} · {op.quote}</p>)}
    {step.metric==='bm25' && step.groups?.length===1 && !step.groups[0].query ?
      <LexicalHits key={step.id} group={step.groups[0]} onSource={onSource}/> :
      step.groups?.map((g,i)=><details key={i} className="hit-group">
      <summary>{i+1}. {g.terms ? (g.terms.join(' · ') || 'Нет поисковых слов') : g.query} <small>Фрагментов: {g.hits.length}</small></summary>
      {g.hits.length>0 && <Hits hits={g.hits} onSource={onSource} metric={step.metric} searchView/>}
    </details>)}
    {step.hits && <Hits hits={step.hits} onSource={onSource} metric={step.metric}
      searchView={step.action==='search' || /(?:^|-)(fusion|rerank)$/.test(step.id)}/>}
  </>} />;
}

function TextWithMarks({ data, source, context, activeRef, uniqueDocument }) {
  // Extraction offsets count Unicode code points. JS slice normally counts UTF-16 units.
  const chars = /[\u{10000}-\u{10FFFF}]/u.test(data.text) ? Array.from(data.text) : data.text;
  const slice = (a, b) => typeof chars === 'string' ? chars.slice(a, b) : chars.slice(a, b).join('');
  const samePage = data.chunks.filter(c => c.page === (source.page ?? null) && c.start >= 0);
  const legacy = source.chunk_index == null;
  const inferred = legacy && uniqueDocument && samePage.length === 1 ? samePage[0] : null;
  const spanOf = ref => ref.context_span ? {start:ref.context_span[0], stop:ref.context_span[1]} :
    data.chunks.find(c => c.seq === ref.chunk_index && c.start >= 0);
  const stored = inferred || spanOf(source);
  const active = stored && (!source.text || slice(stored.start, stored.stop) === source.text) ? stored : null;
  const page = samePage[0];
  const exact = source.kind === 'graph' && source.span && slice(...source.span) === source.anchors?.[0];
  const quotes = exact ? [source.span] : [];
  const refs = source.view==='answer' || source.kind==='graph' ? [source] :
    new Set([source, ...context.filter(s => s.document_id === source.document_id)]);
  for (const ref of refs) {
    let chunk = spanOf(ref);
    const storedText = chunk && (!ref.text || slice(chunk.start,chunk.stop)===ref.text);
    if (!storedText) {
      if (ref.kind!=='page' || !ref.page) continue;
      const rows = data.chunks.filter(c=>c.page===ref.page && c.start>=0 && c.stop>c.start);
      if (!rows.length) continue;
      chunk = {start:Math.min(...rows.map(c=>c.start)),stop:Math.max(...rows.map(c=>c.stop))};
    }
    const body = slice(chunk.start,chunk.stop);
    if (storedText) for (const [a,b] of ref.quotes || []) {
      if (0<=a && a<b && b<=chunk.stop-chunk.start) quotes.push([chunk.start+a,chunk.start+b]);
    }
    for (const needle of ref.anchors || []) {
      if (!needle) continue;
      const offset = body.indexOf(needle);
      if (offset<0 || body.indexOf(needle,offset+1)>=0) continue;
      const before = body.slice(0,offset), after = body.slice(offset+needle.length);
      if (/^\d/u.test(needle) && /[+−–±-][ \t]*$/u.test(before)) continue;
      if (/^[\p{L}\p{N}_]/u.test(needle) && /[\p{L}\p{N}_]$/u.test(before)) continue;
      if (/[\p{L}\p{N}_]$/u.test(needle) && /^[\p{L}\p{N}_]/u.test(after)) continue;
      const a = chunk.start + Array.from(before).length;
      quotes.push([a, a + Array.from(needle).length]);
    }
  }
  const selectedQuote = quotes.find(([a]) => active && active.start <= a && a < active.stop) ||
    quotes.find(([a])=>samePage.some(c=>c.start<=a && a<c.stop));
  const spans = source.kind !== 'graph' && source.view !== 'answer' && active && !selectedQuote ? [active] : [];
  const target = (exact ? source.span[0] : undefined) ?? selectedQuote?.[0] ?? active?.start ?? page?.start ?? quotes[0]?.[0] ?? 0;
  const pageEnd = legacy && source.kind !== 'graph' && source.view !== 'answer' && page && source.page != null ? Math.max(...samePage.map(c => c.stop)) : target;
  const bounds = [...new Set([0, chars.length, target, pageEnd, ...quotes.flat(), ...spans.flatMap(c => [c.start, c.stop])])].sort((a,b) => a-b);
  const located = quotes.length ? 'Жёлтым выделены совпавшие цитаты и значения.' :
    source.view==='answer' || source.kind==='graph' ? 'Точную цитату в извлечённом тексте сопоставить не удалось.' :
    'Жёлтым выделен открытый фрагмент источника.';
  return <><p className="reader-location">{source.page ? 'Стр. ' + source.page + ' · ' : ''}{located}</p>
    <div className="reader-body">{source.text && !active && <blockquote>В контекст передано: {source.text}</blockquote>}{bounds.slice(0,-1).map((a,i) => {
    const text = slice(a, bounds[i+1]);
    const marked = spans.some(c => c.start <= a && a < c.stop) || quotes.some(([x,y]) => x <= a && a < y) || (legacy && target <= a && a < pageEnd);
    const attrs = { ref: a === target ? activeRef : undefined };
    return marked ? <mark key={a} {...attrs} className="current">{text}</mark>
      : <span key={a} {...attrs}>{text}</span>;
  })}</div></>;
}

function ZoomIcon({ plus }) {
  return <svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" aria-hidden="true">
    <circle cx="8.4" cy="8.4" r="5.9"/><path d="m13 13 4.1 4.1M5.8 8.4H11"/>{plus && <path d="M8.4 5.8V11"/>}
  </svg>;
}

function OriginalPage({ path, id, source, doc, initialPage, context, answerText, page, setPage, indexMode, showText }) {
  const search = !indexMode && (source.view==='search' || (source.kind==='search' && source.view!=='answer'));
  const layers = indexMode || search;
  const browsing = !layers && source.kind === 'document';
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);
  const [place, setPlace] = useState(0);
  const [zoom, setZoom] = useState(1);
  const scale = useRef(1);
  const pageFrame = useRef(null);
  const sheet = useRef(null);
  const zoomAt = useCallback((next, x, y) => {
    const frame = pageFrame.current;
    const page = sheet.current;
    const level = Math.min(4, Math.max(.5, next));
    if (!frame || !page || scale.current === level) return;
    const viewport = frame.getBoundingClientRect();
    x ??= viewport.left + frame.clientWidth / 2;
    y ??= viewport.top + frame.clientHeight / 2;
    const before = page.getBoundingClientRect();
    if (!before.width || !before.height) return;
    const fx = (x - before.left) / before.width;
    const fy = (y - before.top) / before.height;
    scale.current = level;
    flushSync(() => setZoom(level));
    const after = page.getBoundingClientRect();
    frame.scrollLeft += after.left + fx * after.width - x;
    frame.scrollTop += after.top + fy * after.height - y;
  }, []);
  useEffect(() => {
    const frame = pageFrame.current;
    function wheel(event) {
      if (!event.ctrlKey) return;
      event.preventDefault();
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? frame.clientHeight : 1;
      zoomAt(scale.current * Math.exp(-event.deltaY * unit * .002), event.clientX, event.clientY);
    }
    frame.addEventListener('wheel', wheel, {passive:false});
    return () => frame.removeEventListener('wheel', wheel);
  }, [zoomAt]);
  const max = doc.pages || 1;
  const location = '/api' + path + '/documents/' + id + '/pages/' + page;
  useEffect(() => setLoaded(false), [location]);
  useEffect(() => {
    const ctrl = new AbortController();
    setResult(null); setPlace(0); setError('');
    pageFrame.current?.scrollTo(0, 0);
    if (browsing) return () => ctrl.abort();
    if (layers) {
      const current = search && page === initialPage;
      const provenance = current ? source.search : null;
      const body = {search, chunk_index:current ? source.chunk_index ?? null : null,
        channels:provenance?.channels || [], matches:(provenance?.matches || []).map(m=>[m.start,m.stop]),
        spans:(provenance?.spans || []).map(s=>[s.start,s.stop])};
      fetch(location + '/index-marks',{method:'POST',signal:ctrl.signal,headers:{'Content-Type':'application/json'},
        body:JSON.stringify(body)}).then(async r=>{ if(!r.ok) throw Error(); return r.json(); })
        .then(setResult).catch(()=>{if(!ctrl.signal.aborted) setError('Не удалось сопоставить разметку с оригиналом.');});
      return () => ctrl.abort();
    }
    const current = page === initialPage ? [source] : [];
    const cited = context.filter(s => s.document_id === id && s.page === page && (s.anchors?.length ||
      answerText.includes('#source-' + s.number + ')')));
    const exactOnly = source.kind==='graph' || source.view==='answer';
    const allRefs = exactOnly ? (page===initialPage ? current : cited) : [...new Set([...current, ...cited])];
    const tableRows = allRefs.filter(s=>s.table_row && s.anchors?.length)
      .map(s=>({chunk_index:s.chunk_index, anchors:s.anchors}));
    const refs = allRefs.filter(s=>!s.table_row);
    const printed = source.view==='answer' ? refs.flatMap(s=>(s.evidence_marks || []).flatMap(m=>{
      if (!m.text || !Array.isArray(m.boxes)) return [];
      const boxes = m.boxes.filter(box=>Array.isArray(box) && box.length===4 && box.every(Number.isFinite) &&
        0<=box[0] && box[0]<box[2] && box[2]<=1 && 0<=box[1] && box[1]<box[3] && box[3]<=1);
      return boxes.length ? [{text:m.text, boxes}] : [];
    })) : [];
    // The "|" delimiters join independently grounded cells, not literal words on the page.
    const anchors = new Set(refs.flatMap(s => (s.anchors || []).filter(a=>!(s.evidence_marks?.length && a.includes(' | ')))));
    const quoteSpans = [];
    for (const ref of refs) {
      const body = Array.from(ref.text || '');
      const base = (ref.context_span || ref.span)?.[0];
      for (const [a,b] of ref.quotes || []) {
        anchors.add(body.slice(a,b).join(''));
        if (base != null) quoteSpans.push([base+a,base+b]);
      }
    }
    // Historical turns may have a page or a chunk but no saved evidence quotes.
    const candidate = !exactOnly && current[0]?.chunk_index != null && !anchors.size && !cited.length;
    const fallback = candidate ? (source.text || source.preview || '') : refs.length ?
      (answerText || current[0]?.preview || current[0]?.text || '') : '';
    if (printed.length && !anchors.size && !tableRows.length) {
      setResult({marks:printed, mode:'table_cells'});
      return () => ctrl.abort();
    }
    fetch(location + '/marks', { method: 'POST', signal: ctrl.signal, headers: {'Content-Type':'application/json'},
      body: JSON.stringify({anchors: [...anchors].slice(0,60), table_rows:tableRows, quote_spans:quoteSpans.slice(0,60), exact_only:exactOnly, graph_span:source.kind==='graph' && page===initialPage ? source.span : null,
        fallback: exactOnly ? '' : fallback.slice(0,14000),
        region: refs.length === 1 ? refs[0].region || 'full' : 'full'}) })
      .then(async r => { if (!r.ok) throw Error(); return r.json(); })
      .then(r => setResult(printed.length ? {...r,marks:[...printed,...r.marks],mode:'verified_places'} :
        candidate && !tableRows.length ? {...r, mode:'fragment'} : r))
      .catch(() => {
        if (ctrl.signal.aborted) return;
        if (printed.length) setResult({marks:printed,mode:'table_cells'});
        setError(printed.length ? 'Показаны ячейки таблицы. Остальные цитаты сопоставить не удалось.' : 'Не удалось определить положение текста.');
      });
    return () => ctrl.abort();
  }, [location, page, initialPage, source, id, context, answerText, browsing, layers, search]);
  useEffect(() => {
    if (!loaded || !result) return;
    const el = search ? pageFrame.current?.querySelector('.layer-bm25, .layer-vector') :
      pageFrame.current?.querySelector('[data-group="' + place + '"]');
    if (el) el.scrollIntoView({block:'center', inline:'nearest'});
    else if (pageFrame.current) pageFrame.current.scrollTop = 0;
  }, [result, loaded, place, search]);
  const groups = result?.marks || [];
  const referenced = [...new Set(context.filter(s => s.document_id === id && s.page &&
    (s.anchors?.length || answerText.includes('#source-' + s.number + ')'))).map(s => s.page))].sort((a,b) => a-b);
  return <>
    <div className="paper-bar">
      <button className="quiet" disabled={page <= 1} onClick={() => setPage(page-1)} aria-label="Предыдущая страница">←</button>
      <span>Стр. {page} / {max}</span>
      <button className="quiet" disabled={page >= max} onClick={() => setPage(page+1)} aria-label="Следующая страница">→</button>
      <div className="paper-zoom" role="group" aria-label="Масштаб оригинала" title="Ctrl + колесо для масштаба">
        <button className="quiet" aria-label="Уменьшить масштаб" disabled={zoom <= .5} onClick={() => zoomAt(zoom / 1.25)}><ZoomIcon /></button>
        <button className="quiet zoom-value" aria-label="Вернуть ширину страницы" title="Вернуть ширину страницы" onClick={() => zoomAt(1)}>{Math.round(zoom * 100)}%</button>
        <button className="quiet" aria-label="Увеличить масштаб" disabled={zoom >= 4} onClick={() => zoomAt(zoom * 1.25)}><ZoomIcon plus /></button>
      </div>
      {!layers && groups.length > 1 && <button className="quiet" onClick={() => setPlace((place+1)%groups.length)}>
        К отметке {(place+1)%groups.length+1} из {groups.length}</button>}
      {!layers && referenced.filter(p => p !== page).map(p => <button className="source-link" key={p}
        onClick={() => setPage(p)}>Основание на стр. {p}</button>)}
    </div>
    {layers && <div className="reader-location index-message" aria-live="polite">
      {search && page===initialPage && legend(source)}
      {indexMode && result?.chunks && <IndexKey chunks={result.chunks} overlap={groups.some(g=>g.chunks?.length>1)} />}
      {error || (!result ? 'Сопоставляем со страницей…' : indexMode && !result.chunks?.length ? 'На странице нет привязанных фрагментов.' :
        result.unplaced || result.mapped < result.total ? 'Часть разметки видна только в тексте.' :
        search && page!==initialPage ? 'На этой странице нет выбранного результата поиска.' : '')}
      {(error || result && (result.unplaced || result.mapped < result.total || !result.chunks?.length)) ?
        <button className="source-link" onClick={showText}>Открыть разметку в тексте</button> : null}
    </div>}
    {!layers && (!browsing || error) && <p className="reader-location" aria-live="polite">{error || (!result ? 'Находим строки на странице…' :
      groups.length ? ['graph_excerpt','quote_excerpt'].includes(result.mode) ? 'Выделена совпавшая часть цитаты. Вся цитата доступна в извлечённом тексте.' :
        source.kind === 'graph' ? 'Жёлтым отмечен текст источника связи.' : result.mode === 'fragment' ? 'Жёлтым выделены строки открытого фрагмента поиска.' :
        result.mode === 'table_cells' ? 'Выделены строка, заголовок и значение из таблицы.' :
        result.mode === 'cells' ? 'Жёлтым выделены совпавшие ячейки строки.' :
        ['quotes','verified_places'].includes(result.mode) ? 'Жёлтым выделены найденные в оригинале цитаты и значения из ответа.' :
        'Жёлтым выделены точные совпадения текста с ответом.' :
        'Точную строку на этой странице сопоставить не удалось. Открыт оригинал.')}</p>}
    {!layers && source.view==='answer' && page===initialPage && source.anchors?.length>0 && result && !groups.length &&
      <details className="reader-location"><summary>Цитаты из источника</summary>
        {source.anchors.map((quote,i)=><p key={i}>{quote}</p>)}</details>}
    <div className="page-reader" ref={pageFrame}>
      <div className="page-sheet" ref={sheet} style={{width: (zoom * 100) + '%'}}>
        <img key={location} alt={'Оригинал · ' + doc.name + ' · стр. ' + page} src={location + '/image'}
          onLoad={() => setLoaded(true)} onError={() => setError('Не удалось открыть страницу оригинала.')} />
        {layers ? <PaperLayers marks={groups.filter(g=>g.layer)}/> : groups.filter(g=>!g.layer).flatMap((g, i) => g.boxes.map(([x,y,r,b], j) =>
          <mark className="paper-mark current" key={i+'-'+j} data-group={i} aria-label={g.text}
            style={{left:(x*100)+'%', top:(y*100)+'%', width:((r-x)*100)+'%', height:((b-y)*100)+'%'}}>
            <span>{g.text}</span></mark>))}
      </div>
      {source.kind === 'page' && page === source.page && <details><summary>Что прочитала модель · {source.region_label}</summary>
        <div className="page-reading"><PageReading text={source.visual} /></div>
        {source.table && <details><summary>Ячейки оригинала</summary><div className="page-reading">
          <table><tbody>{source.table.split('\n').filter(Boolean).map((row,i)=><tr key={i}>
            {row.split(' | ').map((cell,j)=><td key={j}>{cell}</td>)}</tr>)}</tbody></table>
        </div></details>}
        {source.layout && <details><summary>{source.reading_method}</summary><pre>{source.layout}</pre></details>}</details>}
    </div>
  </>;
}

export function SourceReader({ path, source, documents, context, answerText = '', close }) {
  const dialog = useRef(null);
  const target = useRef(null);
  const options = source.document_id ? documents.filter(d => d.id === source.document_id) : documents.filter(d => d.name === source.name);
  const [id, setId] = useState(options.length === 1 ? options[0].id : '');
  const doc = options.find(d => d.id === id);
  const [office, setOffice] = useState(null);
  const legacy = doc && !doc.pages && /\.(docx?|rtf|odt)$/i.test(doc.name);
  const [textMode, setTextMode] = useState(false);
  const [indexMode,setIndexMode] = useState(false);
  const [page,setPage] = useState(source.page || 1);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const pages = doc?.pages || office?.pages;
  const original = Boolean(pages && !textMode);
  const search = !indexMode && (source.view==='search' || (source.kind==='search' && source.view!=='answer'));
  const layerText = !original && (indexMode || search);
  const pagedText = doc?.pages && data?.chunks.every(c => c.page != null);
  const visibleContext = useMemo(() => source.view==='answer' ?
    context.filter(s=>s.number && answerText.includes('#source-'+s.number+')')) : context, [source.view,context,answerText]);
  useEffect(()=>{if (!source.page && office?.page) setPage(office.page);},[source.page,office]);
  useEffect(() => { dialog.current.showModal(); }, []);
  useEffect(() => {
    if (!legacy || !id) return;
    const ctrl = new AbortController();
    fetch('/api' + path + '/documents/' + id + '/office-preview', {method:'POST', signal:ctrl.signal,
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({fallback:(source.text || source.preview || '').slice(0,14000)})})
      .then(async r => { if (!r.ok) throw Error(); return r.json(); }).then(setOffice)
      .catch(() => { if (!ctrl.signal.aborted) setOffice({pages:0}); });
    return () => ctrl.abort();
  }, [path, id, legacy, source]);
  useEffect(() => {
    if (!id || original) return;
    const ctrl = new AbortController();
    fetch('/api' + path + '/documents/' + id + '/text', { signal: ctrl.signal }).then(async r => {
      if (!r.ok) throw new Error();
      setData(await r.json());
    }).catch(() => { if (!ctrl.signal.aborted) setError('Не удалось открыть текст документа.'); });
    return () => ctrl.abort();
  }, [path, id, original]);
  useEffect(() => { if (data) target.current?.scrollIntoView({ block: 'start' }); }, [data, original, search, indexMode]);
  return <dialog ref={dialog} className="graph-dialog reader" aria-label="Текст источника" onClose={close}>
    <header className="dialog-header"><h2>{source.name}</h2>
      {id && <button className="quiet layer-toggle" aria-pressed={indexMode} onClick={()=>setIndexMode(!indexMode)}>Разметка индекса</button>}
      {pages > 0 && <button className="quiet" onClick={() => setTextMode(!textMode)}>{original ? 'Извлечённый текст' : 'Оригинал'}</button>}
      <form method="dialog"><button className="quiet">Закрыть</button></form></header>
    {!id && (options.length ? <select aria-label="Версия документа" defaultValue="" onChange={e => setId(e.target.value)}>
      <option value="" disabled>Выберите версию документа</option>{options.map(d => <option key={d.id} value={d.id}>{d.name} · {d.id.slice(0,8)}</option>)}
    </select> : <p>Исходник недоступен в этом чате.</p>)}
    {legacy && !office && <p role="status">Готовим страницы документа…</p>}
    {original && <OriginalPage path={path} id={id} source={source} doc={{...doc, pages}}
      initialPage={source.page || office?.page || 1} page={page} setPage={setPage} indexMode={indexMode} showText={()=>setTextMode(true)}
      context={visibleContext} answerText={answerText} />}
    {id && layerText && <>{pagedText ? <div className="paper-bar">
      <button className="quiet" aria-label="Предыдущая страница" disabled={page<=1} onClick={()=>setPage(page-1)}>←</button>
      <span>Стр. {page} / {doc.pages}</span>
      <button className="quiet" aria-label="Следующая страница" disabled={page>=doc.pages} onClick={()=>setPage(page+1)}>→</button>
    </div> : doc?.pages && data ? <p className="reader-location">Для части фрагментов страница не сохранена. Показана разметка всего текста.</p> : null}
      {search && legend(source)}
      {search && source.table_row && page===source.page ? <div className="reader-body">{source.text}</div> :
       data ? <IndexText data={data} page={pagedText ? page : null} source={source} search={search} target={target}/> :
        <p role="status">{error || 'Открываем разметку…'}</p>}
    </>}
    {id && !original && !layerText && source.kind === 'document' && (data ? <div className="reader-body">{data.text}</div> : <p role="status">{error || 'Открываем документ…'}</p>)}
    {id && !original && !layerText && source.kind !== 'document' && <>
      {source.table_row ? <div className="reader-body">{source.text.split('\n').map((line,i)=><div key={i}>
        {source.anchors?.some(q=>line.includes(q) || q.includes(line)) ? <mark className="current">{line}</mark> : line}
      </div>)}</div> : !data ? <p role="status">{error || 'Открываем текст…'}</p> :
        <TextWithMarks data={data} source={source} context={visibleContext} activeRef={target} uniqueDocument={options.length === 1} />}</>}
  </dialog>;
}
