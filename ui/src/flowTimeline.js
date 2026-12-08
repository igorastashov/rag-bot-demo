const searchStage = /^(?:search-\d+-)?(?:queries|vectors|semantic|lexical|fusion|rerank)$/;

export const toolTitles = {
  search:'Поиск в документах', read_page:'Чтение оригинала', calculate:'Расчёт',
  python_analysis:'Анализ в Python', compare_columns:'Сравнение столбцов', finish:'Подготовка ответа',
};
const toolByTitle = Object.fromEntries(Object.entries(toolTitles).map(([tool,title]) => [title,tool]));
toolByTitle['Проверка ответа'] = 'finish';

// Match unchanged tasks first: two planned reads can refer to different pages.
// A single remaining instance of a tool can keep its identity through a rewording.
function reconcilePlan(old, tasks, planId) {
  const available = new Set(old);
  const next = tasks.map((item,i) => {
    const title = toolTitles[item.tool] || item.task || String(item);
    const task = item.task || title;
    const row = {tool:item.tool, task, children:[],
      step:{id:planId+'/task-'+i, title, status:'planned', detail:task}};
    const match = old.find(r=>available.has(r) && r.tool===row.tool && r.task===task);
    if (match) { row.key=match.key; available.delete(match); }
    return row;
  });
  for (const row of next) {
    if (!row.key) {
      const candidates = [...available].filter(r=>r.tool===row.tool);
      if (row.tool && candidates.length===1 && next.filter(r=>!r.key && r.tool===row.tool).length===1) {
        row.key=candidates[0].key;
        available.delete(candidates[0]);
      }
    }
  }
  for (const row of next) {
    row.key ??= row.step.id;
    row.step.id = row.key;
  }
  return {next, removed:[...available]};
}

// Replay persisted and streaming events identically. Keep the identity of a proposed
// action when its tool starts, even when a subsequent plan describes it differently.
export function timeline(steps, live) {
  const rows = [];
  let pending = [];
  let previousPlan;
  let previousTool;
  let search;
  for (const step of steps) {
    // The API emits the delivery trace just before it saves the message.
    if (step.id === 'context' || (live && step.id === 'answer')) continue;
    if (step.id === 'dialogue') {
      const question = rows.find(r=>r.step.id==='question');
      if (question) {
        question.dialogue = step;
        continue;
      }
    }
    if (step.parent || searchStage.test(step.id)) {
      let owner = step.parent ? rows.find(r => r.step.id === step.parent) : search;
      if (!owner) {
        owner = {key:'legacy-search', step:{id:'legacy-search',title:toolTitles.search,status:'done'}, children:[]};
        rows.push(owner);
        search = owner;
      }
      owner.children.push(step);
      continue;
    }
    if (step.id.startsWith('plan-')) {
      const first = !previousPlan;
      const old = pending;
      if (first || step.outcome === 'error') {
        rows.push({key:step.id, step, kind:'plan', children:[]});
      }
      const owner = (step.reviews && rows.find(r => r.step.id === step.reviews)) || previousTool;
      if (!first && owner) owner.review = step;
      if (!step.remaining) continue;
      const {next, removed} = reconcilePlan(old, step.remaining, step.id);
      pending = next;
      if (owner && removed.length) {
        (owner.formerBranches ??= []).push({key:step.id, rows:removed.map(r=>({
          ...r, step:{...r.step, status:'superseded'},
        }))});
      }
      previousPlan = step;
      continue;
    }
    const tool = step.action || toolByTitle[step.title];
    let proposal;
    if (tool && pending.length) {
      const index = pending.findIndex(r=>r.tool === tool || !r.tool);
      if (index >= 0) {
        proposal = pending[index];
        pending = pending.filter(r => r !== proposal);
      }
    }
    const display = tool === 'finish' ? {...step,title:toolTitles.finish} : step;
    const row = {key:proposal?.key || step.id, task:proposal?.task, tool, step:display, children:[]};
    rows.push(row);
    if (tool) previousTool = row;
    if (tool === 'search') search = row;
    if (step.id === 'answer' && pending.length) row.unfinished = pending;
  }
  if (live && !steps.some(s=>s.id === 'answer')) rows.push(...pending);
  const visible = [];
  for (const row of rows) {
    const prior = visible.at(-1);
    if (row.tool==='finish' && row.step.action && prior?.tool==='finish' &&
        prior.step.outcome==='error' && !prior.formerBranches?.length) {
      row.attempts = [...(prior.attempts || []), prior.step];
      row.key = prior.key;
      visible.pop();
    }
    visible.push(row);
  }
  return visible;
}
