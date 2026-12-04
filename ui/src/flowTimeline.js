const searchStage = /^(?:search-\d+-)?(?:queries|vectors|semantic|lexical|fusion|rerank)$/;

export const toolTitles = {
  search:'Поиск в документах', read_page:'Чтение оригинала', calculate:'Расчёт',
  python_analysis:'Анализ в Python', compare_columns:'Сравнение столбцов', finish:'Подготовка ответа',
};
const revisions = new Set(['replace', 'extend', 'shorten']);
const toolByTitle = Object.fromEntries(Object.entries(toolTitles).map(([tool,title]) => [title,tool]));
toolByTitle['Проверка ответа'] = 'finish';

// Replay persisted and streaming events identically. Keep the identity of a proposed
// action when its tool starts, even when a subsequent plan describes it differently.
export function timeline(steps, live) {
  const rows = [];
  let pending = [];
  let previousPlan;
  let previousTool;
  let search;
  for (const step of steps) {
    if (step.id === 'context') continue;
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
      const used = new Set();
      pending = step.remaining.map((task,i) => {
        const tool = task.tool;
        const title = toolTitles[tool] || task.task || String(task);
        const match = old.find(r => !used.has(r) && (tool ? r.tool === tool : r.step.title === title));
        if (match) used.add(match);
        const key = match?.key || step.id + '/task-' + i;
        return {key, tool, task:task.task || title, children:[],
          step:{id:key,title,status:'planned',detail:task.task || title}};
      });
      const orderChanged = old.map(r=>r.key).join('|') !== pending.map(r=>r.key).join('|');
      if (!first && owner && (revisions.has(step.change) || orderChanged)) {
        if (old.length) {
          (owner.formerBranches ??= []).push({key:step.id, rows:old.map(r=>({
            ...r, step:{...r.step, status:'superseded'},
          }))});
        }
        // Both branches may contain the same tool. The new proposal has its own identity.
        pending = pending.map((r,i)=>({...r,key:step.id+'/task-'+i,step:{...r.step,id:step.id+'/task-'+i}}));
      }
      previousPlan = step;
      continue;
    }
    if (step.id === 'answer' && previousTool?.tool === 'finish' &&
        previousTool.step.verdict === 'ok' && step.outcome !== 'partial') {
      previousTool.delivery = step;
      if (pending.length) previousTool.unfinished = pending;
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
