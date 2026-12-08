import React, { useEffect, useRef, useState } from 'react';
import { timeline } from './flowTimeline';

const seconds = ms => ms == null ? '' : (ms < 100 ? '< 0,1' : (ms/1000).toLocaleString('ru', {maximumFractionDigits:1})) + ' с';
const caption = text => typeof text === 'string' ? text.replaceAll('—', '-') : text;
const tools = {search:'Поиск',read_page:'Оригинал',compare_columns:'Сравнение столбцов',calculate:'Калькулятор',python_analysis:'Python',finish:'Подготовка ответа'};
const toolUses = {search:'найти сведения в документах',read_page:'рассмотреть страницу или её часть',
  calculate:'выполнить арифметический расчёт',python_analysis:'выполнить код для анализа данных в песочнице',
  finish:'составить ответ и сверить его с источниками'};
const pythonPhases = {writing:'Модель пишет код',inputs:'Проверяем числа по источникам',running:'Код передан в песочницу',
  done:'Выполнено в песочнице',error:'Попытка не удалась'};

function TaskList({items}) {
  return <ol>{items.map((item,i)=><li key={i}>{typeof item === 'string' ? caption(item) :
    <>{caption(item.task)} <small className="task-tool">{tools[item.tool]}</small></>}</li>)}</ol>;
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
    current.detail?.replace(/^BGE-reranker-v2-m3\s*·\s*[^·]+\s*·\s*отобрано/i, 'Отобрано')
      .replace('Модель сравнила вопрос с кандидатами (до 1 000 символов каждого)',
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
  if(steps.some(step => step.id==='pause' && step.unresolved_calculation)) return null;
  return steps.filter(s => s.analysis?.png && !s.analysis.plot_rejected && !s.analysis.review_feedback).map(s => {
    const a = s.analysis;
    const values = a.chart_values || a.values;
    const labels = a.chart_labels || a.labels;
    return <figure className="analysis-figure" key={s.id}>
      <img alt={a.title} src={'data:image/png;base64,' + a.png} />
      <figcaption>{steps.some(step => step.id==='answer' && step.outcome==='partial') && <small>График ожидает проверки</small>}
        <details><summary>Значения и источники</summary>
        <table><thead><tr><th>На графике</th><th>{(a.chart_unit ?? a.unit) || 'Значение'}</th></tr></thead>
          <tbody>{values.map((v,i)=><tr key={i}><th>{labels?.[i] || (values.length===a.operands.length ? a.operands[i].label : a.title)}</th><td>{v}</td></tr>)}</tbody></table>
        <table><thead><tr><th>Исходные данные</th><th>В источнике</th></tr></thead>
          <tbody>{a.operands.map((op,i) => {const refs = op.sources || (/^S\d+$/.test(op.ref) ? [Number(op.ref.slice(1))] : []);
            return <tr key={i}><th>{op.label}</th><td>{op.value} {refs.filter(n=>sources[n-1]).map(n=>
              <button key={n} className="source-link" onClick={()=>onSource(sources[n-1])}>[{n}]</button>)}</td></tr>;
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
  const python = row.review?.python_phase==='writing' ? row.review : s;
  const retry = python.retry_of && steps.find(item=>item.id===python.retry_of);
  const firstPlan = row.kind==='plan' && s.id===steps.find(step=>step.id.startsWith('plan-'))?.id;
  const catalog = s.tool_catalog || Object.keys(toolUses);
  const inputs = python.analysis?.operands || python.inputs;
  const finish = row.tool === 'finish';
  const clarified = row.dialogue?.status==='done' && row.dialogue.outcome!=='fallback' &&
    row.dialogue.detail!=='Использованы исходная формулировка и история беседы' &&
    (row.dialogue.follow_up ?? true) && row.dialogue.detail!==s.queries?.[0] && row.dialogue.detail;
  return <div className="flow-panel" role="region" aria-label="Подробности шага" tabIndex={0}>
    <div key={row.key} className="flow-detail-content">
      <header><strong>{s.title}{row.tool==='calculate' && s.action && <small className="task-tool">Калькулятор</small>}</strong><small>{seconds(s.ms)}</small></header>
      {['superseded','planned'].includes(s.status) ? <>
        <small>{s.status==='superseded' ? 'Шаг не выполнялся' : 'В плане'}</small>
        <p>{caption(row.task)}{tools[row.tool] && <small className="task-tool">{tools[row.tool]}</small>}</p>
      </> : <>
      {row.task && row.task !== s.detail && <p className="step-task">{caption(row.task)}</p>}
      {s.id==='question' ? <><p>{s.queries?.[0]}</p>
        {clarified && <p><small>С учётом беседы</small><br/>{clarified}</p>}</> :
        row.kind==='plan' && s.remaining ?
        <TaskList items={s.remaining}/> :
        finish && s.verdict==='ok' ?
        <p>{s.answer_kind ? caption(s.detail) : 'Проверка ответа завершена.'}</p> :
        <p>{caption(s.calculation?.expression || s.detail) ||
          (row.kind==='plan' ? 'Агент выбирает инструменты и порядок работы.' : s.status === 'active' ? 'Выполняется запрос.' : '')}</p>}
      {finish && s.checked_quotes?.length>0 ? <details className="flow-detail">
        <summary>Проверенные цитаты · {s.checked_quotes.length}</summary>
        {s.checked_quotes.map((c,i)=><p key={i}>[{c.source}] «{c.quote}»</p>)}
      </details> : finish && s.checked_sources?.length>0 && <small>Источники проверки {s.checked_sources.map(n=>'['+n+']').join(' ')}</small>}
      {finish && s.confidence && <small>Уверенность модели - {({high:'высокая',medium:'средняя',low:'низкая'})[s.confidence]}</small>}
      {row.attempts && <details className="flow-detail"><summary>Предыдущие попытки · {row.attempts.length}</summary>
        <ol>{row.attempts.map(a=><li key={a.id}>{caption(a.detail)}</li>)}</ol></details>}
      {s.outcome === 'error' && s.reason !== 'model_unavailable' && <small className="correction">Требуется исправление</small>}
      {row.review?.finding && <p className="flow-review"><strong>{row.review.verdict === 'feedback' ? 'Что исправить' : 'Оценка шага'}</strong> {caption(row.review.finding)}</p>}
      {row.review?.status==='active' && !row.review.python_phase && <p>Агент сверяет результат с целью и выбирает следующий шаг.</p>}
      {(python.code || python.analysis?.code) && <section className="python-run" aria-label="Код Python">
        <small>{pythonPhases[python.python_phase] || 'Выполнено в песочнице'}</small>
        <pre><code>{python.code || python.analysis.code}</code></pre>
        {python.analysis?.cells?.length>1 && <details><summary>Значения по строкам</summary>
          <ol>{python.analysis.cells.map((cell,i)=><li key={i} value={cell.line}>
            <code>{cell.name}</code> = {cell.values.join(' · ')}</li>)}</ol></details>}
        {inputs?.length>0 && <details><summary>Исходные данные</summary><ol>{inputs.map((op,i)=>
          <li key={i}>{op.label ? op.label+' - ' : ''}{op.value} <small>{op.ref}</small></li>)}</ol></details>}
        {python.analysis?.values && <p><strong>Результат</strong> {python.analysis.values.join(' · ')} {python.analysis.unit}</p>}
        {retry && <details><summary>Предыдущая попытка</summary><p>{retry.detail}</p><pre>{retry.code}</pre></details>}
      </section>}
      {firstPlan && s.documents && <details className="flow-detail"><summary>На входе</summary>
        <p>Вопрос{s.dialogue_turns>0 && ' · Учтено предыдущих вопросов: '+s.dialogue_turns}.</p>
        {s.requested_format && <p>Форма ответа - {s.requested_format}</p>}
        <ul>{s.documents.map((doc,i)=><li key={i}>{doc.файл}{doc.страниц ? ' · '+doc.страниц+' стр.' : ''}</li>)}</ul>
      </details>}
      {firstPlan && <details className="flow-detail"><summary>Инструменты агента</summary>
        <ul>{catalog.filter(name=>name!=='finish' && toolUses[name]).map(name=><li key={name}>{tools[name]} - {toolUses[name]}</li>)}</ul>
        <p>{tools.finish} - {toolUses.finish}.</p></details>}
      {row.children.length > 0 && <details className="flow-detail"><summary>Инструмент поиска</summary>
        {row.children.some(child=>child.search_group) ?
          [...new Set(row.children.map(child=>child.search_group))].map(group=>{
            const stages = row.children.filter(child=>child.search_group===group);
            return <details key={group} className="flow-detail"><summary>{stages[0].search_target}</summary>
              <SearchFlow steps={stages} renderDetails={renderDetails}/></details>;
          }) : <SearchFlow steps={row.children} renderDetails={renderDetails}/>}</details>}
      {s.evidence?.length>0 && <details className="flow-detail"><summary>Что нашли по каждому запросу</summary>
        {s.evidence.map((entry,i)=><div key={i}><strong>{entry.query}</strong>
          {entry.quotes.length ? <ul>{entry.quotes.map((p,j)=><li key={j}>{p.описание} · «{p.цитата}»</li>)}</ul> : <p>Точная цитата пока не найдена.</p>}</div>)}</details>}
      {data && ['search','read_page','compare_columns'].includes(row.tool) ? <details className="flow-detail">
        <summary>{row.tool==='search'?'Результат поиска':'Прочитанная страница'}</summary>{renderDetails(s)}</details> : null}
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
    const hint = s.reason === 'model_unavailable' ? s.detail :
      {active:'В работе',planned:'В плане',superseded:'Шаг не выполнялся',error:'Требует исправления',done:'Завершено'}[state];
    return <li key={row.key} className={'flow-row '+classes} style={position} data-state={state}>
      <button type="button" aria-pressed={selected?.key===row.key} aria-current={row===running?'step':undefined}
        aria-label={label} aria-description={hint} title={[hint,row.task || label].filter(Boolean).join(' · ')}
        onClick={()=>onSelect(row.key)}><i className="flow-mark" aria-hidden="true"/><span>{caption(label)}
          {s.calculation?.expression && <><br/><small>{s.calculation.expression}</small></>}</span></button>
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

export function FlowView({ steps = [], live, renderDetails, answer }) {
  const [pinned, setPinned] = useState(null);
  const [expanded, setExpanded] = useState(true);
  if (!steps.length && !live) return answer;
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
    (finished?.outcome==='partial' ? (steps.some(s=>s.id==='pause' && s.resumable) ? 'Можно продолжить' :
      steps.some(s=>s.reason==='model_unavailable') ? 'Модель недоступна' : 'Завершено с ограничениями') : 'Завершено');
  return <><section className={'trace'+(live?' live':'')} aria-label="Ход поиска">
    <header className="flow-heading">
      <button className="flow-disclosure" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
        <span aria-hidden="true">{expanded?'▾':'▸'}</span> <span>Ход поиска</span>
      </button>
      <span className="flow-status" role="status">{live && <i className="working-ring" aria-hidden="true"/>}{status}</span>
      {live && <Elapsed key={active?.id || status}/>}
    </header>
    {expanded && <>
      {plans[0]?.goal && <div className="flow-goal"><small>Цель</small><strong>{caption(plans[0].goal)}</strong></div>}
      {rows.length>0 && <FlowLayout rail={<FlowRail rows={rows} running={running} selected={selected} onSelect={setPinned}/>}>
        {selected && <RowDetails key={selected.key} row={selected} steps={steps} renderDetails={renderDetails}/>}
      </FlowLayout>}
    </>}
  </section>
    {!live && (!expanded || !finished || selected?.step.id==='answer') && answer}
  </>;
}
