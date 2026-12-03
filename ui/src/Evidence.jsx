import React, { useCallback, useEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { PageReading } from './DocumentMarkdown';
import { FlowView } from './Flow';

function sourceLabel(ref) {
  const page = ref.page ? ' · стр. ' + ref.page : '';
  return ref.name + page + (ref.kind === 'page' ? ' · ' + ref.region_label :
    ref.chunk_index != null ? ' · фр. ' + (ref.chunk_index + 1) : '');
}

function Hits({ hits, onSource }) {
  return <ol className="hit-list">{hits.map((hit, i) => <li key={i}>
    <button className="source-link" onClick={() => onSource(hit)}>{sourceLabel(hit)}</button>
    {hit.score != null && <small className="score">Оценка {Number(hit.score.toPrecision(5)).toLocaleString('ru',{maximumSignificantDigits:5})}</small>}
    {hit.selected != null && <small>{hit.selected ? 'В контексте' : 'Вне контекста'}</small>}
    {hit.preview && <p>{hit.preview}</p>}
  </li>)}</ol>;
}

export function Sources({ sources = [], answer = '', onSource }) {
  if (!sources.length) return null;
  const cited = new Set(Array.from(answer.matchAll(/#source-(\d+)/g), m=>Number(m[1])));
  return <details className="sources"><summary>Фрагменты поиска</summary>
    <p>В порядке получения агентом. Номера совпадают со ссылками в ответе.</p>
    <ol>{sources.map((s,i)=><li key={i}><button className="source-link" onClick={()=>onSource(s)}>{sourceLabel(s)}</button>
      {cited.has(i+1) && <small className="source-used">Есть ссылка в ответе</small>}</li>)}</ol>
  </details>;
}

export function TraceView({ steps = [], live = false, onSource }) {
  return <FlowView steps={steps} live={live} renderDetails={step=><>
    {/(?:^|-)queries$/.test(step.id) && step.queries ?
      <ol className="search-queries">{step.queries.map((q,i)=><li key={i}>{q}</li>)}</ol> :
      step.queries?.map((q,i)=><div className="step-reading" key={i}><PageReading text={q} /></div>)}
    {(step.calculation?.operands || step.analysis?.operands || step.inputs)?.map((op,i)=><p key={i}>{op.label || op.ref} · {op.quote}</p>)}
    {step.metric==='bm25' && step.groups?.length>0 && <p>Ищем фрагменты хотя бы с одним словом из формулировки.</p>}
    {step.groups?.map((g,i)=><details key={i} className="hit-group">
      <summary>{i+1}. {g.terms ? (g.terms.join(' · ') || 'Нет поисковых слов') : g.query} <small>Фрагментов: {g.hits.length}</small></summary>
      {g.hits.length>0 && <Hits hits={g.hits} onSource={onSource}/>}
    </details>)}
    {step.hits && <Hits hits={step.hits} onSource={onSource} />}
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
  for (const ref of new Set([source, ...context.filter(s => s.document_id === source.document_id)])) {
    const chunk = spanOf(ref);
    if (!chunk || (ref.text && slice(chunk.start, chunk.stop) !== ref.text)) continue;
    for (const [a,b] of ref.quotes || []) quotes.push([chunk.start + a, chunk.start + b]);
    for (const needle of ref.anchors || []) {
      const offset = ref.text?.indexOf(needle);
      if (offset >= 0 && ref.text.indexOf(needle, offset+1) < 0) {
        const a = chunk.start + Array.from(ref.text.slice(0, offset)).length;
        quotes.push([a, a + Array.from(needle).length]);
      }
    }
  }
  const selectedQuote = quotes.find(([a]) => active && active.start <= a && a < active.stop);
  const spans = source.kind !== 'graph' && active && !selectedQuote ? [active] : [];
  const target = (exact ? source.span[0] : undefined) ?? selectedQuote?.[0] ?? active?.start ?? page?.start ?? quotes[0]?.[0] ?? 0;
  const pageEnd = legacy && page && source.page != null ? Math.max(...samePage.map(c => c.stop)) : target;
  const bounds = [...new Set([0, chars.length, target, pageEnd, ...quotes.flat(), ...spans.flatMap(c => [c.start, c.stop])])].sort((a,b) => a-b);
  return <div className="reader-body">{source.text && !active && <blockquote>В контекст передано: {source.text}</blockquote>}{bounds.slice(0,-1).map((a,i) => {
    const text = slice(a, bounds[i+1]);
    const marked = spans.some(c => c.start <= a && a < c.stop) || quotes.some(([x,y]) => x <= a && a < y) || (legacy && target <= a && a < pageEnd);
    const attrs = { ref: a === target ? activeRef : undefined };
    return marked ? <mark key={a} {...attrs} className="current">{text}</mark>
      : <span key={a} {...attrs}>{text}</span>;
  })}</div>;
}

function ZoomIcon({ plus }) {
  return <svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" aria-hidden="true">
    <circle cx="8.4" cy="8.4" r="5.9"/><path d="m13 13 4.1 4.1M5.8 8.4H11"/>{plus && <path d="M8.4 5.8V11"/>}
  </svg>;
}

function OriginalPage({ path, id, source, doc, initialPage, context, answerText }) {
  const browsing = source.kind === 'document';
  const [page, setPage] = useState(initialPage);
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
  useEffect(() => {
    const ctrl = new AbortController();
    setResult(null); setLoaded(false); setPlace(0); setError('');
    pageFrame.current?.scrollTo(0, 0);
    if (browsing) return () => ctrl.abort();
    const current = page === initialPage ? [source] : [];
    const cited = context.filter(s => s.document_id === id && s.page === page && (s.anchors?.length ||
      answerText.includes('#source-' + s.number + ')')));
    const refs = [...new Set([...current, ...cited])];
    const anchors = refs.flatMap(s => [...(s.anchors || []), ...(s.quotes || []).map(
      ([a,b]) => Array.from(s.text || '').slice(a,b).join(''))]);
    // Historical turns may have a page or a chunk but no saved evidence quotes.
    const candidate = current[0]?.chunk_index != null && !anchors.length && !cited.length;
    const fallback = candidate ? (source.text || source.preview || '') : refs.length ?
      (answerText || current[0]?.preview || current[0]?.text || '') : '';
    fetch(location + '/marks', { method: 'POST', signal: ctrl.signal, headers: {'Content-Type':'application/json'},
      body: JSON.stringify({anchors: anchors.slice(0,60), exact_only:source.kind==='graph', fallback: fallback.slice(0,14000),
        region: refs.length === 1 ? refs[0].region || 'full' : 'full'}) })
      .then(async r => { if (!r.ok) throw Error(); return r.json(); })
      .then(r => setResult(candidate ? {...r, mode:'fragment'} : r))
      .catch(() => { if (!ctrl.signal.aborted) setError('Не удалось определить положение текста.'); });
    return () => ctrl.abort();
  }, [location, page, initialPage, source, id, context, answerText]);
  useEffect(() => {
    if (!loaded || !result) return;
    const el = pageFrame.current?.querySelector('[data-group="' + place + '"]');
    if (el) el.scrollIntoView({block:'center', inline:'nearest'});
    else if (pageFrame.current) pageFrame.current.scrollTop = 0;
  }, [result, loaded, place]);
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
      {groups.length > 1 && <button className="quiet" onClick={() => setPlace((place+1)%groups.length)}>
        К отметке {(place+1)%groups.length+1} из {groups.length}</button>}
      {referenced.filter(p => p !== page).map(p => <button className="source-link" key={p}
        onClick={() => setPage(p)}>Основание на стр. {p}</button>)}
    </div>
    {(!browsing || error) && <p className="reader-location" aria-live="polite">{error || (!result ? 'Находим строки на странице…' :
      groups.length ? source.kind === 'graph' ? 'Жёлтым отмечен текст источника связи.' : result.mode === 'fragment' ? 'Жёлтым выделены строки открытого фрагмента поиска.' :
        result.mode === 'cells' ? 'Жёлтым выделены совпавшие ячейки строки.' :
        result.mode === 'quotes' ? 'Жёлтым выделены найденные в оригинале цитаты и значения из ответа.' :
        'Жёлтым выделены точные совпадения текста с ответом.' :
        'Точную строку на этой странице сопоставить не удалось. Открыт оригинал.')}</p>}
    <div className="page-reader" ref={pageFrame}>
      <div className="page-sheet" ref={sheet} style={{width: (zoom * 100) + '%'}}>
        <img key={location} alt={'Оригинал · ' + doc.name + ' · стр. ' + page} src={location + '/image'}
          onLoad={() => setLoaded(true)} onError={() => setError('Не удалось открыть страницу оригинала.')} />
        {groups.flatMap((g, i) => g.boxes.map(([x,y,r,b], j) =>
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
        <details><summary>{source.reading_method}</summary><pre>{source.layout}</pre></details></details>}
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
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const pages = doc?.pages || office?.pages;
  const original = Boolean(pages && !textMode);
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
  useEffect(() => { if (data) target.current?.scrollIntoView({ block: 'start' }); }, [data, original]);
  return <dialog ref={dialog} className="graph-dialog reader" aria-label="Текст источника" onClose={close}>
    <header className="dialog-header"><h2>{source.name}</h2>
      {pages > 0 && <button className="quiet" onClick={() => setTextMode(!textMode)}>{original ? 'Извлечённый текст' : 'Оригинал'}</button>}
      <form method="dialog"><button className="quiet">Закрыть</button></form></header>
    {!id && (options.length ? <select aria-label="Версия документа" defaultValue="" onChange={e => setId(e.target.value)}>
      <option value="" disabled>Выберите версию документа</option>{options.map(d => <option key={d.id} value={d.id}>{d.name} · {d.id.slice(0,8)}</option>)}
    </select> : <p>Исходник недоступен в этом чате.</p>)}
    {legacy && !office && <p role="status">Готовим страницы документа…</p>}
    {original && <OriginalPage path={path} id={id} source={source} doc={{...doc, pages}}
      initialPage={source.page || office?.page || 1} context={context} answerText={answerText} />}
    {id && !original && source.kind === 'document' && (data ? <div className="reader-body">{data.text}</div> : <p role="status">{error || 'Открываем документ…'}</p>)}
    {id && !original && source.kind !== 'document' && <><p className="reader-location">{source.page ? 'Стр. ' + source.page + ' · ' : ''}
      {source.quotes?.length || source.anchors?.length ? 'Жёлтым выделены совпавшие цитаты и значения.' : 'Жёлтым выделен открытый фрагмент источника.'}</p>
      {!data ? <p role="status">{error || 'Открываем текст…'}</p> :
        <TextWithMarks data={data} source={source} context={context} activeRef={target} uniqueDocument={options.length === 1} />}</>}
  </dialog>;
}
