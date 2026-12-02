import React, { useEffect, useState } from 'react';
import { timeline } from './flowTimeline';

const seconds = ms => ms == null ? '' : (ms < 100 ? '< 0,1' : (ms/1000).toLocaleString('ru', {maximumFractionDigits:1})) + ' с';
const tools = {search:'Поиск',read_page:'Оригинал',calculate:'Калькулятор',python_analysis:'Python',finish:'Проверка ответа'};

function TaskList({items}) {
  return <ol>{items.map((item,i)=><li key={i}>{typeof item === 'string' ? item :
    <>{item.task} <small className="task-tool">{tools[item.tool]}</small></>}</li>)}</ol>;
}

function SearchFlow({steps, renderDetails}) {
  const [chosen, setChosen] = useState(null);
  const get = key => steps.find(s=>s.id === key || s.id.endsWith('-'+key));
  const current = steps.find(s=>s.id===chosen) || steps.find(s=>s.status==='active') || steps[0];
  const branches = [[get('lexical')], [get('vectors'), get('semantic')]]
    .map(branch=>branch.filter(Boolean)).filter(branch=>branch.length);
  const button = s => s && <button type="button" key={s.id} aria-pressed={current.id===s.id} onClick={()=>setChosen(s.id)}>{s.title}</button>;
  const fork = branches.length ? <div className="search-fork" key="methods">
    {branches.map(branch=><div key={branch[0].id}>{branch.map((s,i)=><React.Fragment key={s.id}>
      {i>0 && <span aria-hidden="true">→</span>}{button(s)}</React.Fragment>)}</div>)}
  </div> : null;
  const stages = [button(get('queries')), fork, button(get('fusion')), button(get('rerank'))].filter(Boolean);
  return <>
    <div className="search-flow" aria-label="Этапы гибридного поиска">{stages.map((s,i)=>
      <React.Fragment key={s.key}>{i>0 && <span aria-hidden="true">→</span>}{s}</React.Fragment>)}</div>
    <p>{current.detail} <small>{seconds(current.ms)}</small></p>{renderDetails(current)}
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
  return <div className="flow-panel" role="region" aria-label="Подробности шага" tabIndex={0}>
    <div key={row.key} className="flow-detail-content">
      <header><strong>{s.title}</strong><small>{seconds(s.ms)}</small></header>
      {row.former && <small>Пункт прежнего плана</small>}
      {row.reason && <p>{row.reason}</p>}
      {row.task && row.task !== s.detail && <p className="step-task">{row.task}</p>}
      {row.kind==='branch' ? <>
        <p>{s.finding || s.detail}</p>
        {row.before.length > 0 && <details className="flow-detail"><summary>Прежняя ветка</summary>
          <TaskList items={row.before.map(r=>({task:r.task,tool:r.tool}))}/></details>}
        <details className="flow-detail" open><summary>Дальше по плану</summary><TaskList items={s.remaining}/></details>
      </> : row.kind==='plan' && s.remaining ?
        <TaskList items={s.remaining}/> :
        <p>{s.detail || (row.kind==='plan' ? 'Агент выбирает инструменты и порядок работы.' : s.status === 'active' ? 'Выполняется запрос.' : '')}</p>}
      {s.outcome === 'error' && <small className="correction">Требуется исправление</small>}
      {row.review?.finding && <p className="flow-review"><strong>{row.review.verdict === 'feedback' ? 'Что исправить' : 'Оценка шага'}</strong> {row.review.finding}</p>}
      {row.review?.status==='active' && <p>Агент сверяет результат с целью и выбирает следующий шаг.</p>}
      {row.children.length > 0 && <details className="flow-detail"><summary>Этапы поиска</summary>
        <SearchFlow steps={row.children} renderDetails={renderDetails} /></details>}
      {data ? <details className="flow-detail"><summary>{s.analysis?'Код и данные':'Данные шага'}</summary>{renderDetails(s)}</details> : null}
      {['answer','finish'].includes(s.action || s.id) && context && <details className="flow-detail"><summary>{context.title}</summary>{renderDetails(context)}</details>}
      {row.unfinished?.length > 0 && <details className="flow-detail"><summary>Невыполненные пункты</summary><TaskList items={row.unfinished.map(r=>r.task)}/></details>}
    </div>
  </div>;
}

export function FlowView({ steps = [], live, renderDetails }) {
  const [pinned, setPinned] = useState(null);
  const [expanded, setExpanded] = useState(true);
  if (!steps.length && !live) return null;
  const rows = timeline(steps, live);
  const plans = steps.filter(s=>s.remaining);
  const active = live && steps.filter(s=>s.status==='active').at(-1);
  const running = active && rows.find(r=>r.step.id===active.id || r.review?.id===active.id ||
    r.children.some(c=>c.id===active.id));
  const selected = rows.find(r=>r.key===pinned) || running || rows.filter(r=>r.step.status!=='planned').at(-1);
  const finished = steps.find(s=>s.id==='answer');
  const status = live ? (active?.title || (finished ? 'Сохраняем ответ' : rows.length ? 'Продолжаем работу' : 'Принимаем вопрос')) :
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
      {rows.length>0 && <div className="flow-layout">
        <nav className="flow-rail" aria-label="Выполненные шаги"><ol>
          {rows.map(r=>{
            const s = r.step;
            const isActive = running===r;
            const state = isActive ? 'active' : s.outcome==='error' ? 'error' : s.status;
            const label = s.id==='question'?'Вопрос':s.title;
            const stateText = {active:'В работе',planned:'В плане',superseded:'Прежний план',error:'Требует исправления',done:'Завершено'}[state];
            return <li key={r.key} className={'flow-row'+(r.former?' former':'')+(r.kind==='branch'?' fork':'')+(r.nextBranch?' new-branch':'')}
              style={{'--branch-depth':r.depth || 0}} data-state={state}>
              {r.firstFormer && <small className="branch-caption">Прежний план</small>}
              {r.nextBranch && <small className="branch-caption">Новая ветка</small>}
              <button type="button" aria-pressed={selected?.key===r.key} aria-current={isActive?'step':undefined}
                aria-label={label} aria-description={stateText} title={(stateText || '')+' · '+(r.task || label)} onClick={()=>setPinned(r.key)}>
                <i className="flow-mark" aria-hidden="true"/><span>{label}</span>
              </button>
            </li>;
          })}
        </ol></nav>
        {selected && <RowDetails key={selected.key} row={selected} steps={steps} renderDetails={renderDetails}/>}
      </div>}
    </>}
  </section>;
}
