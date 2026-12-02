const searchStage = /^(?:search-\d+-)?(?:queries|vectors|semantic|lexical|fusion|rerank)$/;

export const toolTitles = {
  search:'Поиск в документах', read_page:'Чтение оригинала', calculate:'Расчёт',
  python_analysis:'Анализ в Python', finish:'Проверка ответа',
};
const changes = {replace:'План изменён', extend:'План дополнен', shorten:'План сокращён'};
const toolByTitle = Object.fromEntries(Object.entries(toolTitles).map(([tool,title]) => [title,tool]));

// Replay persisted and streaming events identically. Keep the identity of a proposed
// action when its tool starts, even when a subsequent plan describes it differently.
export function timeline(steps, live) {
  const rows = [];
  let pending = [];
  let previousPlan;
  let previousTool;
  let search;
  let depth = 0;
  let nextBranch = false;
  for (const step of steps) {
    if (step.id === 'context') continue;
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
      } else if (previousTool) {
        previousTool.review = step;
      }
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
      if (!first && (changes[step.change] || orderChanged)) {
        rows.push({key:step.id, kind:'branch', depth, children:[], before:old,
          step:{...step,title:changes[step.change] || 'План изменён'}});
        depth++;
        rows.push(...old.map((r,i)=>({...r,depth,former:true,firstFormer:i===0,
          reason:step.finding, step:{...r.step,status:'superseded'}})));
        // Both branches may contain the same tool. The new proposal has its own identity.
        pending = pending.map((r,i)=>({...r,key:step.id+'/task-'+i,step:{...r.step,id:step.id+'/task-'+i}}));
        nextBranch = true;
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
    const row = {key:proposal?.key || step.id, task:proposal?.task, step, depth, nextBranch, children:[]};
    nextBranch = false;
    rows.push(row);
    if (tool) previousTool = row;
    if (tool === 'search') search = row;
    if (step.id === 'answer' && pending.length) row.unfinished = pending;
  }
  if (live && !rows.some(r=>r.step.id === 'answer')) rows.push(...pending.map((r,i)=>({...r,depth,nextBranch:nextBranch && i===0})));
  return rows;
}
