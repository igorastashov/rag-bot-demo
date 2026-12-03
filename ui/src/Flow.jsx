import React, { useEffect, useRef, useState } from 'react';
import { timeline } from './flowTimeline';

const seconds = ms => ms == null ? '' : (ms < 100 ? '< 0,1' : (ms/1000).toLocaleString('ru', {maximumFractionDigits:1})) + ' с';
const tools = {search:'Поиск',read_page:'Оригинал',calculate:'Калькулятор',python_analysis:'Python',finish:'Проверка ответа'};
const toolUses = {search:'найти фрагменты',read_page:'прочитать страницу',calculate:'сосчитать по двум значениям',
  python_analysis:'обработать ряд или построить график',finish:'сверить ответ с источниками'};
const pythonPhases = {writing:'Модель пишет код',inputs:'Проверяем числа по источникам',running:'Код передан в песочницу',
  done:'Выполнено в песочнице',error:'Попытка не удалась'};

function TaskList({items}) {
  return <ol>{items.map((item,i)=><li key={i}>{typeof item === 'string' ? item :
    <>{item.task} <small className="task-tool">{tools[item.tool]}</small></>}</li>)}</ol>;
}

function SearchFlow({steps, renderDetails}) {
  const [chosen, setChosen] = useState(null);
  const get = key => steps.find(s=>s.id === key || s.id.endsWith('-'+key));
  const vectors = get('vectors');
  const stages = {queries:get('queries'), lexical:get('lexical'), semantic:get('semantic') || vectors,
    fusion:get('fusion'), rerank:get('rerank')};
  const titles = {queries:'Поисковые формулировки', lexical:'По словам', semantic:'По смыслу',
    fusion:'Объединение результатов', rerank:'Повторный отбор'};
  const key = stages[chosen] ? chosen : Object.keys(stages).find(k=>stages[k]?.status==='active') ||
    Object.keys(stages).find(k=>stages[k]);
  const current = stages[key];
  if (!current) return null;
  const button = k => <button type="button" disabled={!stages[k]} aria-pressed={k===key}
    aria-current={stages[k]?.status==='active'?'step':undefined} onClick={()=>setChosen(k)}>{titles[k]}</button>;
  const vectorInfo = vectors?.vector_count != null ? `Векторов: ${vectors.vector_count} · размерность: ${vectors.dimension}` :
    vectors?.detail?.replace(/^BGE-M3 · векторов/, 'Векторов');
  // Saved traces include the old model name and reranker input limit.
  const detail = current===vectors ? (vectors.status==='active' ? 'Готовим векторы поисковых формулировок' : vectorInfo) :
    current.detail?.replace('Модель сравнила вопрос с кандидатами (до 1 000 символов каждого)',
      'Модель упорядочила фрагменты по соответствию вопросу');
  return <>
    <div className="search-flow" role="group" aria-label="Этапы гибридного поиска">
      {button('queries')}
      <div className="search-fork"><div>{button('lexical')}</div><div>{button('semantic')}</div></div>
      {button('fusion')}{button('rerank')}
    </div>
    <p>{detail} <small>{seconds(key==='semantic' && current!==vectors && current.ms!=null ? current.ms+(vectors?.ms || 0) : current.ms)}</small></p>
    {key==='semantic' && current!==vectors && vectorInfo && <small>{vectorInfo}</small>}
    {renderDetails(current)}
  </>;
}

export function AnalysisFigures({ steps = [], sources = [], onSource }) {
  return steps.filter(s => s.analysis?.png).map(s => {
    const a = s.analysis;
    return <figure className="analysis-figure" key={s.id}>
      <img alt={a.title} src={'data:image/png;base64,' + a.png} />
      <figcaption><details><summary>Значения и источники</summary>
        <table><thead><tr><th>Показатель</th><th>Исходное</th><th>{a.unit || 'Результат'}</th></tr></thead>
          <tbody>{a.operands.map((op,i) => {const refs = op.sources || (/^S\d+$/.test(op.ref) ? [Number(op.ref.slice(1))] : []);
            return <tr key={i}><th>{op.label}</th><td>{op.value} {refs.filter(n=>sources[n-1]).map(n=>
              <button key={n} className="source-link" onClick={()=>onSource(sources[n-1])}>[{n}]</button>)}</td><td>{a.values[i]}</td></tr>;
          })}</tbody></table></details>
        <a className="source-link" download="analysis.png" href={'data:image/png;base64,'+a.png}>Скачать PNG</a>
      </figcaption></figure>;
  });
}

function Elapsed() {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const timer = setInterval(() => setElapsed(Math.floor((performance.now()-start)/1000)),1000);
    return () => clearInterval(timer);
  }, []);
  return <small className="flow-clock" aria-hidden="true">{elapsed} с</small>;
}

function RowDetails({ row, steps, renderDetails }) {
  const s = row.step;
  const data = s.queries?.length || s.hits?.length || s.calculation || s.analysis || s.groups?.length;
  const context = steps.find(item=>item.id==='context');
  const python = row.review?.python_phase==='writing' ? row.review : s;
  const retry = python.retry_of && steps.find(item=>item.id===python.retry_of);
  const available = s.available || row.review?.available;
  const clarified = row.dialogue?.status==='done' && row.dialogue.outcome!=='fallback' &&
    row.dialogue.detail!=='Использованы исходная формулировка и история беседы' &&
    (row.dialogue.follow_up ?? true) && row.dialogue.detail!==s.queries?.[0] && row.dialogue.detail;
  return <div className="flow-panel" role="region" aria-label="Подробности шага" tabIndex={0}>
    <div key={row.key} className="flow-detail-content">
      <header><strong>{s.title}</strong><small>{seconds(s.ms)}</small></header>
      {['superseded','planned'].includes(s.status) ? <>
        <small>{s.status==='superseded' ? 'Шаг не выполнялся' : 'В плане'}</small>
        <p>{row.task}</p>
      </> : <>
      {row.task && row.task !== s.detail && <p className="step-task">{row.task}</p>}
      {s.id==='question' ? <><p>{s.queries?.[0]}</p>
        {clarified && <p><small>С учётом беседы</small><br/>{clarified}</p>}</> :
        row.kind==='plan' && s.remaining ?
        <TaskList items={s.remaining}/> :
        <p>{s.detail || (row.kind==='plan' ? 'Агент выбирает инструменты и порядок работы.' : s.status === 'active' ? 'Выполняется запрос.' : '')}</p>}
      {s.outcome === 'error' && <small className="correction">Требуется исправление</small>}
      {row.review?.finding && <p className="flow-review"><strong>{row.review.verdict === 'feedback' ? 'Что исправить' : 'Оценка шага'}</strong> {row.review.finding}</p>}
      {row.review?.status==='active' && !row.review.python_phase && <p>Агент сверяет результат с целью и выбирает следующий шаг.</p>}
      {(python.code || python.analysis?.code) && <section className="python-run" aria-label="Код Python">
        <small>{pythonPhases[python.python_phase] || 'Выполнено в песочнице'}</small>
        <pre><code>{python.code || python.analysis.code}</code></pre>
        {python.analysis?.values && <p>{python.analysis.values.join(' · ')} {python.analysis.unit}</p>}
        {retry && <details><summary>Предыдущая попытка</summary><p>{retry.detail}</p><pre>{retry.code}</pre></details>}
      </section>}
      {available?.length>0 && <details className="flow-detail"><summary>Доступные инструменты</summary>
        <ul>{available.map(name=><li key={name}>{tools[name]} — {toolUses[name]}</li>)}</ul></details>}
      {row.children.length > 0 && <details className="flow-detail"><summary>Этапы поиска</summary>
        <SearchFlow steps={row.children} renderDetails={renderDetails} /></details>}
      {(data || s.inputs?.length) && s.id!=='question' ? <details className="flow-detail"><summary>{s.analysis || s.inputs?'Исходные данные':s.action==='search'?'Результат поиска':'Данные шага'}</summary>{renderDetails(s)}</details> : null}
      {['answer','finish'].includes(s.action || s.id) && context && <details className="flow-detail"><summary>{context.title}</summary>{renderDetails(context)}</details>}
      {row.unfinished?.length > 0 && <details className="flow-detail"><summary>Невыполненные пункты</summary><TaskList items={row.unfinished.map(r=>r.task)}/></details>}
      </>}
    </div>
  </div>;
}

function FlowLayout({rail, children}) {
  const layout = useRef(null);
  const drag = useRef(null);
  const min = 29, max = 65;
  const [width, setWidth] = useState(()=>{
    try {
      const saved = Number(localStorage.getItem('trace-tree-width'));
      if (saved>=min && saved<=max) return saved;
    } catch {}
    return 42;
  });
  const change = value => setWidth(Math.min(max, Math.max(min, Math.round(value))));
  const save = () => { try { localStorage.setItem('trace-tree-width', String(width)); } catch {} };
  return <div ref={layout} className="flow-layout" style={{'--rail-width':width+'%'}}>
    {rail}
    <div className="flow-divider" role="separator" tabIndex={0} aria-orientation="vertical" aria-label="Ширина дерева"
      aria-valuemin={min} aria-valuemax={max} aria-valuenow={width} aria-valuetext={width+'%'}
      onPointerDown={e=>{
        if (e.button!==0 || !e.isPrimary) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = {start:e.clientX, width, id:e.pointerId};
      }}
      onPointerMove={e=>{
        if (drag.current?.id===e.pointerId)
          change(drag.current.width + 100*(e.clientX-drag.current.start)/layout.current.clientWidth);
      }}
      onLostPointerCapture={()=>{ drag.current=null; save(); }}
      onKeyDown={e=>{
        const next = {ArrowLeft:width-2, ArrowRight:width+2, Home:min, End:max}[e.key];
        if (next!=null) { e.preventDefault(); change(next); }
      }} onKeyUp={save}/>
    {children}
  </div>;
}

function FlowRail({rows, running, selected, onSelect}) {
  // Align each former route with the steps that replaced it. Leave room in the
  // side lane before drawing another fork, even when successive actions replan.
  let nextRow = 1, sideEnd = 0;
  const trunk = rows.map(row=>{
    const y = row.formerBranches?.length ? Math.max(nextRow, sideEnd+1) : nextRow;
    nextRow = y+1;
    const branches = (row.formerBranches || []).map(branch=>{
      const start = Math.max(y, sideEnd+1);
      sideEnd = start+branch.rows.length;
      return {...branch,start};
    });
    return {row,y,branches,split:y<=sideEnd};
  });
  const node = (row, position, classes) => {
    const s = row.step;
    const state = row===running ? 'active' : s.outcome==='error' ? 'error' : s.status;
    const label = s.id==='question'?'Вопрос':s.title;
    const hint = {active:'В работе',planned:'В плане',superseded:'Шаг не выполнялся',error:'Требует исправления',done:'Завершено'}[state];
    return <li key={row.key} className={'flow-row '+classes} style={position} data-state={state}>
      <button type="button" aria-pressed={selected?.key===row.key} aria-current={row===running?'step':undefined}
        aria-label={label} aria-description={hint} title={[hint,row.task || label].filter(Boolean).join(' · ')}
        onClick={()=>onSelect(row.key)}><i className="flow-mark" aria-hidden="true"/><span>{label}</span></button>
    </li>;
  };
  return <nav className="flow-rail" aria-label="Выполненные шаги"><ol>
    {trunk.map(({row,y,branches,split},i)=><React.Fragment key={row.key}>
      {node(row,{gridColumn:split?'1':'1 / -1',gridRow:y+' / '+(trunk[i+1]?.y || y+1)},
        (i<trunk.length-1?'linked ':'')+(branches.length?'junction':''))}
      {branches.map(branch=><React.Fragment key={branch.key}>
        <li className="branch-caption" style={{gridColumn:2,gridRow:branch.start}}>Отменённые шаги</li>
        {branch.rows.map((former,j)=>node(former,{gridColumn:2,gridRow:branch.start+j+1},
          'former'+(j<branch.rows.length-1?' linked':'')))}
      </React.Fragment>)}
    </React.Fragment>)}
  </ol></nav>;
}

export function FlowView({ steps = [], live, renderDetails }) {
  const [pinned, setPinned] = useState(null);
  const [expanded, setExpanded] = useState(true);
  if (!steps.length && !live) return null;
  const rows = timeline(steps, live);
  const plans = steps.filter(s=>s.remaining);
  const active = live && steps.filter(s=>s.status==='active').at(-1);
  const running = active && rows.find(r=>r.step.id===active.id || r.review?.id===active.id || r.dialogue?.id===active.id ||
    r.children.some(c=>c.id===active.id));
  const selected = rows.find(r=>r.key===pinned) ||
    rows.flatMap(r=>(r.formerBranches || []).flatMap(b=>b.rows)).find(r=>r.key===pinned) ||
    running || rows.filter(r=>r.step.status!=='planned').at(-1);
  const finished = steps.find(s=>s.id==='answer');
  const activeTitle = pythonPhases[active?.python_phase] || (active && /(?:^|-)vectors$/.test(active.id) ? 'По смыслу' : active?.title);
  const status = live ? (activeTitle || (finished ? 'Сохраняем ответ' : rows.length ? 'Продолжаем работу' : 'Принимаем вопрос')) :
    (finished?.outcome==='partial' ? 'Завершено с ограничениями' : 'Завершено');
  return <section className={'trace'+(live?' live':'')} aria-label="Ход поиска">
    <header className="flow-heading">
      <button className="flow-disclosure" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
        <span aria-hidden="true">{expanded?'▾':'▸'}</span> <span>Ход поиска</span>
      </button>
      <span className="flow-status" role="status">{live && <i className="working-ring" aria-hidden="true"/>}{status}</span>
      {live && <Elapsed key={active?.id || status}/>}
    </header>
    {expanded && <>
      {plans[0]?.goal && <div className="flow-goal"><small>Цель</small><strong>{plans[0].goal}</strong></div>}
      {rows.length>0 && <FlowLayout rail={<FlowRail rows={rows} running={running} selected={selected} onSelect={setPinned}/>}>
        {selected && <RowDetails key={selected.key} row={selected} steps={steps} renderDetails={renderDetails}/>}
      </FlowLayout>}
    </>}
  </section>;
}
