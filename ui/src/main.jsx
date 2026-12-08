import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { DocumentMarkdown as Markdown } from './DocumentMarkdown';
import { AnalysisFigures } from './Flow';
import { Sources, SourceReader, TraceView } from './Evidence';
import './styles.css';

const sessionKey = 'drop-rag-session';
const KnowledgeGraph = React.lazy(()=>import('./KnowledgeGraph'));

async function request(path, options) {
  const response = await fetch('/api' + path, options);
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    const error = new Error(typeof body?.detail === 'string' ? body.detail : 'Ошибка связи. Попробуйте ещё раз.');
    error.status = response.status;
    throw error;
  }
  return body;
}

function transfer(path, data, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api' + path);
    xhr.responseType = 'json';
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.round(100 * event.loaded / event.total));
    };
    xhr.onload = () => xhr.status === 202 ? resolve(xhr.response) :
      reject(new Error(xhr.response?.detail || 'Не удалось загрузить документ.'));
    xhr.onerror = () => reject(new Error('Соединение прервалось. Повторите загрузку.'));
    xhr.send(data);
  });
}

function jobLabel(job) {
  switch (job.stage) {
    case 'queued': return 'В очереди';
    case 'reading': return 'Читаем документ…';
    case 'pages': return 'Прочитано страниц: ' + job.done + ' из ' + job.total;
    case 'index': return job.done ? 'В индексе: ' + job.done + ' из ' + job.total + ' фрагментов' : 'Готовим первый фрагмент…';
    case 'words': return 'Индексируем слова и цитаты…';
    case 'graph_blocks': return 'Связи · проверено блоков: ' + job.done + ' из ' + job.total;
    case 'entities': return job.total ? 'Извлекаем связи · документ ' + (job.done + 1) + ' из ' + job.total : 'Извлекаем связи…';
    case 'layout': return 'Собираем граф…';
    case 'evidence': return 'Сверяем цитаты · фрагмент ' + (job.done+1) + ' из ' + job.total;
    case 'error': return job.detail;
    default: return 'Готово';
  }
}

function LiveGraph({ job, path, onSource }) {
  const [facts, setFacts] = useState([]);
  useEffect(() => {
    if (job?.stage !== 'graph_blocks' || !job.done) return;
    const controller = new AbortController();
    let timer;
    async function refreshFacts() {
      try {
        const preview = await request(path + '/jobs/' + job.id + '/graph-preview', {signal:controller.signal});
        if (!controller.signal.aborted) setFacts(preview.facts);
      } catch {
        if (!controller.signal.aborted) timer = setTimeout(refreshFacts, 4000);
      }
    }
    void refreshFacts();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [path, job?.id, job?.stage, job?.done]);

  if (job?.stage === 'graph_blocks') {
    if (!facts.length) return null;
    return <section className="graph-preview" aria-label="Последние подтверждённые связи">
      <p className="graph-summary">Последние подтверждённые связи</p>
      <ul className="live-facts">{facts.map(({text,source})=>
        <li key={JSON.stringify([text,source.document_id,source.span])}>
          <span>{text}</span>
          <button type="button" className="source-link" onClick={()=>onSource(source)}>
            {source.name}{source.page ? ' · стр. ' + source.page : ''}
          </button>
        </li>)}</ul>
    </section>;
  }
  if (!['entities', 'graph_blocks'].includes(job?.stage) || !job.detail) return null;
  let preview;
  try { preview = JSON.parse(job.detail); } catch { return null; }
  return <div className="graph-preview"><p>{preview.nodes.join(' · ')}</p>
    <ul>{preview.edges.map(([a, b], i) => <li key={i}>{a} → {b}</li>)}</ul>
  </div>;
}

function Root() {
  const [initial, setInitial] = useState(null);
  const [error, setError] = useState('');
  async function open(newChat = false) {
    setError('');
    const url = new URL(location.href);
    if (url.searchParams.has('session')) {
      url.searchParams.delete('session');
      history.replaceState(null, '', url);
    }
    let saved = !newChat && sessionStorage.getItem(sessionKey);
    let snapshot;
    if (saved) {
      try { snapshot = await request('/sessions/' + saved); }
      catch (err) { if (err.status !== 404 && err.status !== 422) throw err; }
    }
    if (!snapshot) {
      const { id } = await request(newChat ? '/sessions' : '/workspace', { method: 'POST' });
      snapshot = await request('/sessions/' + id);
    }
    sessionStorage.setItem(sessionKey, snapshot.id);
    setInitial(snapshot);
  }
  function start() { open().catch((err) => setError(err.message)); }
  useEffect(() => { start(); }, []);
  if (initial) return <App key={initial.id} initial={initial} newChat={() => open(true)} />;
  return <main className="feedback" role="status">{error || 'Открываем чат…'} {error &&
    <button className="quiet" onClick={start}>Повторить</button>}</main>;
}

function answerError(message, refresh) {
  return Object.assign(new Error(message), {terminal:true, refresh});
}

async function streamAnswer(path, turn, step) {
  const controller = new AbortController();
  let timer;
  let reader;
  const resetTimeout = () => {
    clearTimeout(timer);
    timer = setTimeout(() => controller.abort(), 30000);
  };
  resetTimeout();
  try {
    const response = await fetch('/api' + path + '/messages?stream=true', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(turn), signal:controller.signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      if (response.status >= 500 || response.status === 408) return;
      throw answerError(body?.detail || 'Запрос не выполнен.', response.status === 409);
    }
    reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      resetTimeout();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error) throw answerError(event.error, event.refresh);
        if (event.step) step(event.step);
        if (event.answer) return event.answer;
      }
      if (done) break;
    }
  } finally {
    clearTimeout(timer);
    if (reader) {
      void reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }
}

async function waitForAnswer(path, turn, step, onReconnect, recovering) {
  let send = !recovering;
  while (true) {
    if (send) {
      try {
        const answer = await streamAnswer(path, turn, step);
        if (answer) return {answer};
      } catch (error) {
        if (error.terminal) throw error;
      }
    }
    onReconnect();
    send = false;
    try {
      const state = await request(path + '/messages/' + turn.request_id, {signal:AbortSignal.timeout(10000)});
      if (state.error) throw answerError(state.error, true);
      if (state.answer) {
        const history = recovering ? await request(path, {signal:AbortSignal.timeout(10000)}) : null;
        return {answer:state.answer, messages:history?.messages};
      }
    } catch (error) {
      if (error.terminal || [401,403,422].includes(error.status)) throw error;
      // The connection may have dropped before the server accepted the POST.
      send = error.status === 404;
    }
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
}

function App({ initial, newChat }) {
  const session = initial.id;
  const path = '/sessions/' + session;
  const [activity, setActivity] = useState(initial);
  const [generation, setGeneration] = useState(0);
  const refresh = () => setGeneration(n => n + 1);
  const [connection, setConnection] = useState('');
  const { jobs, documents } = activity;
  const [messages, setMessages] = useState(initial.messages);
  const [question, setQuestion] = useState('');
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasted, setPasted] = useState('');
  const [upload, setUpload] = useState(null);
  const [docId, setDocId] = useState('');
  const [steps, setSteps] = useState([]);
  const [reader, setReader] = useState(null);
  function read(source, context = [], answerText = '', citations = []) {
    // A search card opens the exact candidate, even when a different excerpt
    // from that page later entered the answer's context.
    let transmitted;
    if (source.view !== 'search' && source.document_id && context.length) {
      const sameDoc = context.filter(s => s.document_id === source.document_id);
      transmitted = sameDoc.find(s => s === source || (source.number != null && s.number === source.number))
        || sameDoc.find(s => source.chunk_index != null && s.chunk_index === source.chunk_index);
    }
    if (source.view === 'search' || !context.length) {
      setReader({source, context, answerText});
      return;
    }
    // Older turns may have intermediate calculation anchors on a source.
    // If the verified citations were saved, reconstruct its final anchors from those.
    const confirmed = citations.length ? context.map((ref,i)=>{
      const quotes = citations.filter(q=>q.source===(ref.number ?? i+1) && q.doc_id===ref.document_id && q.page==ref.page);
      return {...ref, anchors:quotes.map(q=>q.quote),
        quotes:quotes.filter(q=>q.field==='text').map(q=>[q.start,q.stop])};
    }) : context;
    const chosen = confirmed[context.indexOf(transmitted)] || source;
    setReader({source:{...chosen,view:'answer'}, context:confirmed, answerText});
  }
  const [pendingQuestion, setPendingQuestion] = useState('');
  const [recovering, setRecovering] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState('');
  const [chatError, setChatError] = useState('');
  const [graphResult, setGraph] = useState(null);
  const [graphId, setGraphId] = useState('');
  const graph = graphResult?.id === graphId ? graphResult : null;
  const [graphRequest, setGraphRequest] = useState(false);
  const [graphOpen, setGraphOpen] = useState(false);
  const graphJob = jobs.find(job => job.id === graphId);
  const currentGraph = jobs.find(job => job.kind === 'graph' && job.current);
  const pendingDocs = jobs.filter(job => job.kind === 'document' && job.stage !== 'ready');
  const input = useRef(null);
  const conversation = useRef(null);
  const dialog = useRef(null);
  const chatField = useRef(null);
  const chatLock = useRef(false);
  const uploadLock = useRef(false);
  const hasContent = Boolean(documents.length || messages.length);
  const uploading = Boolean(upload || resetting);

  useEffect(() => {
    let cancelled = false;
    let timer;
    async function poll() {
      let delay = 1500;
      try {
        const snapshot = await request(path + '/activity');
        if (cancelled) return;
        setActivity(snapshot);
        setConnection('');
        delay = snapshot.jobs.some(job => !['ready', 'error'].includes(job.stage)) ? 650 : 9000;
      } catch (err) {
        if (!cancelled) setConnection('Обновляем соединение…');
      }
      if (!cancelled) timer = setTimeout(poll, delay);
    }
    void poll();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [path, generation]);

  useEffect(() => {
    if (!graphOpen || graphJob?.stage !== 'ready') return;
    let cancelled = false;
    request(path + '/jobs/' + graphId + '/result')
      .then(result => { if (!cancelled) setGraph({...result,id:graphId}); })
      .catch(err => { if (!cancelled) setGraph({id:graphId, summary:err.message}); });
    return () => { cancelled = true; };
  }, [path, graphOpen, graphId, graphJob?.stage]);

  useEffect(() => {
    const area = conversation.current;
    if (area) area.scrollTop = area.scrollHeight;
  }, []);
  useEffect(() => {
    const area = conversation.current;
    const row = pendingQuestion && area?.querySelector('.current-question');
    if (row) area.scrollTop += row.getBoundingClientRect().top - area.getBoundingClientRect().top;
  }, [pendingQuestion]);

  async function addDocuments(entries) {
    if (uploadLock.current || resetting || !entries.length) return;
    uploadLock.current = true;
    setFileError('');
    const errors = [];
    try {
      for (const { file, text, name } of entries) {
        setUpload({ name, percent: 0 });
        const data = new FormData();
        data.append('file', file ?? new Blob([text], { type: 'text/plain' }), name);
        try {
          await transfer(path + '/documents?background=true', data, percent => setUpload({ name, percent }));
          refresh();
          if (!file) { setPasted(''); setPasteOpen(false); }
        } catch (error) { errors.push(name + '. ' + error.message); }
      }
    } finally {
      setUpload(null);
      setFileError(errors.join('\n'));
      uploadLock.current = false;
    }
  }

  function addFiles(files) {
    void addDocuments(Array.from(files, file => ({ file, name: file.name })));
  }

  const pendingKey = sessionKey + ':answer:' + session;

  useEffect(() => {
    let turn;
    try { turn = JSON.parse(sessionStorage.getItem(pendingKey)); } catch {}
    if (turn?.request_id && turn.question) void sendQuestion(turn.question, turn.continuation_id, true, turn);
  }, [pendingKey]);

  async function sendQuestion(text, continuationId = null, fromButton = false, previous = null) {
    if (chatLock.current || resetting || !text) return;
    chatLock.current = true;
    const turn = previous || {
      question:text, document_id:docId || null, continuation_id:continuationId,
      request_id:Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2,'0')).join(''),
    };
    try { sessionStorage.setItem(pendingKey, JSON.stringify(turn)); } catch {}
    setChatError('');
    if (!fromButton) setQuestion('');
    setSteps([]);
    setPendingQuestion(text);
    try {
      const result = await waitForAnswer(path, turn, step => setSteps(current => {
        return current.some(item => item.id === step.id) ? current.map(item => item.id === step.id ? step : item) : [...current, step];
      }), () => setRecovering(true), Boolean(previous));
      if (result.messages) {
        setMessages(result.messages);
      } else {
        setMessages(current => [...current, { role: 'user', content: text }, result.answer]);
      }
    } catch (error) {
      setChatError(error.message);
      if (!fromButton || (previous && !continuationId)) setQuestion(text);
      if (error.refresh || continuationId) {
        try { setMessages((await request(path)).messages); } catch { /* The chat can be reopened after reconnecting. */ }
      }
    } finally {
      try { sessionStorage.removeItem(pendingKey); } catch {}
      setRecovering(false);
      setPendingQuestion('');
      chatLock.current = false;
      if (document.activeElement === document.body) chatField.current?.focus({preventScroll:true});
    }
  }

  async function reset() {
    setResetting(true);
    try { await newChat(); }
    catch (error) { setChatError(error.message); setResetting(false); }
  }

  async function retryJob(id) {
    try { await request(path + '/jobs/' + id + '/retry', { method: 'POST' }); refresh(); }
    catch (error) { setFileError(error.message); }
  }

  async function showGraph() {
    dialog.current.showModal();
    setGraphOpen(true);
    setGraphRequest(true);
    setGraph(null);
    setGraphId(currentGraph?.id || '');
    try {
      const { job_id } = await request(path + '/graph?background=true', {method:'POST'});
      setGraphId(job_id);
      refresh();
    } catch (error) { setGraphId(''); setGraph({ id:'', summary: error.message }); }
    finally { setGraphRequest(false); }
  }

  const chatting = Boolean(messages.length || pendingQuestion);
  const canContinue = messages.at(-1)?.continuation_id;
  const visibleMessages = pendingQuestion ? [...messages, {role:'user', content:pendingQuestion},
    {role:'assistant', pending:true, trace:steps, sources:steps.find(s=>s.id==='context')?.hits || []}] : messages;

  return (
    <div className="shell">
      <header className="topbar">
        {(hasContent || question || pasted) && (
          <button type="button" className="quiet reset" disabled={uploading || Boolean(pendingQuestion) || graphRequest} onClick={reset}>Новый чат</button>
        )}
      </header>

      <main className="workspace">
        <aside className="library" aria-labelledby="library-title">
          <h2 id="library-title">Документы</h2>
          <input ref={input} hidden type="file" multiple onChange={(event) => {
            addFiles(event.target.files);
            event.target.value = '';
          }} />
          <button
            type="button"
            className={'dropzone' + (dragging ? ' dropzone--active' : '')}
            disabled={uploading}
            onClick={() => input.current.click()}
            onDragOver={(event) => { event.preventDefault(); if (!uploading) setDragging(true); }}
            onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false); }}
            onDrop={(event) => { event.preventDefault(); setDragging(false); addFiles(event.dataTransfer.files); }}
          >
            <span className="plus" aria-hidden="true">+</span>
            <span className="drop-title">Загрузить файл</span>
            <span className="drop-hint">PDF, Word, текст, изображения</span>
          </button>
          <button type="button" className="quiet paste-toggle" aria-expanded={pasteOpen} aria-controls="pasted-text-form"
            disabled={uploading} onClick={() => setPasteOpen((open) => !open)}>
            Вставить текст
          </button>
          {pasteOpen && (
            <form id="pasted-text-form" className="paste-form" onSubmit={(event) => {
              event.preventDefault();
              const text = pasted.trim();
              if (text) void addDocuments([{ text, name: 'Вставленный текст' }]);
            }}>
              <textarea autoFocus aria-label="Текст документа" placeholder="Введите или вставьте текст" value={pasted}
                onChange={(event) => setPasted(event.target.value)} rows={5} />
              <button className="primary" type="submit" disabled={!pasted.trim() || uploading}>Добавить</button>
            </form>
          )}
          {upload && <div className="feedback progress" role="status">
            <span>{upload.name}</span>Передано {upload.percent}%<progress value={upload.percent} max={100} />
          </div>}
          {pendingDocs.map(job => <div key={job.id} className="feedback progress" role="status">
            <span title={job.name}>{job.name}</span>
            {job.stage === 'index' && !job.done && <i className="working-ring" aria-hidden="true"/>}{jobLabel(job)}
            {job.stage === 'error' ? <button type="button" className="quiet retry" onClick={() => retryJob(job.id)}>Повторить</button> :
              <progress aria-label={jobLabel(job)} value={job.total && job.done ? job.done : undefined} max={job.total || 1} />}
          </div>)}
          {connection && <p className="feedback" role="status">{connection}</p>}
          {fileError && <p className="feedback error" role="alert">{fileError}</p>}
          {documents.length > 0 && (
            <ul className="document-list" aria-label="Загруженные документы">
              {documents.map(({ id, name, pages, ocr_pages: ocrPages }) => {
                const tableJob = jobs.find(j=>j.kind==='tables' && j.document_id===id);
                return (
                <li key={id}>
                  <span className="paper" aria-hidden="true" />
                  <div>
                    <button type="button" className="document-name document-open" title={name}
                      onClick={() => read({name, document_id:id, kind:'document'})}>{name}</button>
                    <span className="document-meta">
                      {['Готово', pages && pages + ' стр.', ocrPages && 'Распознан скан',
                        tableJob?.stage==='ready' && tableJob.done>0 && 'Строк таблиц: '+tableJob.done].filter(Boolean).join(' · ')}
                    </span>
                    {tableJob && tableJob.stage!=='ready' && <span className="document-meta" role="status">
                      {tableJob.stage==='error' ? <>Таблицы · <button className="quiet retry" onClick={()=>retryJob(tableJob.id)}>Повторить</button></> :
                       tableJob.detail || (tableJob.total ? 'Таблицы · проверено страниц '+tableJob.done+' из '+tableJob.total : 'Таблицы в очереди')}
                    </span>}
                  </div>
                </li>
              )})}
            </ul>
          )}
          {hasContent && (
            <button type="button" className="quiet graph-control" disabled={resetting || graphRequest} onClick={showGraph}>Граф связей</button>
          )}
          {currentGraph && <span className="document-meta graph-state" role="status">
            {!['ready','error'].includes(currentGraph.stage) && <i className="working-ring" aria-hidden="true"/>}
            {currentGraph.stage === 'ready' ? 'Готов к просмотру' : jobLabel(currentGraph)}
          </span>}
        </aside>

        <section className="chat" aria-label="Чат по документам">
          <div ref={conversation} className={'conversation' + (chatting ? ' conversation--active' : '')}
            role={chatting ? 'log' : undefined} aria-live="polite">
            {!chatting ? (
              <div className="welcome">
                <h1>Чат по документам</h1>
                <p>{documents.length ? 'Документы готовы. Задайте вопрос.' :
                  upload || pendingDocs.some(job => job.stage !== 'error') ? 'Готовим первый документ к поиску…' :
                    'Загрузите документ или вставьте текст.'}</p>
              </div>
            ) : (
              <>
                {visibleMessages.map((message, index) => (
                  <article className={'message message--' + message.role + (pendingQuestion && index===messages.length?' current-question':'')} key={index}
                    aria-label={message.role === 'user' ? 'Ваш вопрос' : message.pending ? 'Агент работает' : 'Ответ'}>
                    {message.role === 'user' ? <p>{message.content}</p> : (
                      <>
                        <TraceView steps={message.trace} live={Boolean(message.pending)} onSource={s => read(s, message.sources, message.content, message.citations)}>
                        {!message.pending && <>
                        <Markdown skipHtml components={{
                          a: ({ href, children }) => {
                            const match = /^#source-(\d+)$/.exec(href || '');
                            const source = match && message.sources?.[Number(match[1]) - 1];
                            return source ? <button className="source-link inline" onClick={() => read(source, message.sources, message.content, message.citations)}>[{children}]</button> :
                              <a href={href} target="_blank" rel="noreferrer">{children}</a>;
                          },
                          img: () => null,
                        }}>{message.content}</Markdown>
                        <AnalysisFigures steps={message.trace} sources={message.sources} onSource={s => read(s, message.sources, message.content, message.citations)} />
                        <Sources sources={message.sources} answer={message.content} onSource={s => read(s, message.sources, message.content, message.citations)} />
                        {canContinue && index === messages.length - 1 && !pendingQuestion &&
                          <button type="button" className="quiet" disabled={resetting}
                            onClick={() => sendQuestion('Продолжить', canContinue, true)}>Продолжить</button>}
                        </>}
                        </TraceView>
                      </>
                    )}
                  </article>
                ))}
              </>
            )}
          </div>
          {recovering && <p className="chat-error" role="status">Восстанавливаем связь с ответом…</p>}
          {chatError && <p className="chat-error error" role="alert">{chatError}</p>}
          <div className="ask-area">
          {documents.length > 1 && <select className="scope" aria-label="Где искать" value={docId} onChange={e => setDocId(e.target.value)}>
            <option value="">Все документы</option>{documents.map(d => <option key={d.id} value={d.id}>
              {d.name}{documents.some(other => other.id !== d.id && other.name === d.name) ? ' · ' + d.id.slice(0, 6) : ''}
            </option>)}
          </select>}
          <form className="composer" onSubmit={event => {
            event.preventDefault();
            const text = question.trim();
            const confirms = /^(?:ок|ok|продолжай(?:те)?|продолжить|продолжи|да[, ]+продолжай(?:те)?)\s*[.!]*$/iu.test(text);
            sendQuestion(text, confirms ? canContinue || null : null);
          }}>
            <textarea ref={chatField} aria-label="Вопрос" placeholder="Задайте вопрос…" maxLength={32000} rows={1}
              value={question} onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  event.currentTarget.form.requestSubmit();
                }
              }} />
            <button className="primary" type="submit" disabled={!question.trim() || Boolean(pendingQuestion) || resetting}>Спросить</button>
          </form></div>
        </section>
      </main>

      {reader && <SourceReader path={path} {...reader} documents={documents} close={() => setReader(null)} />}
      <dialog className="graph-dialog knowledge-dialog" ref={dialog} aria-labelledby="graph-title" onClose={()=>setGraphOpen(false)}>
        <header className="dialog-header">
          <h2 id="graph-title">Граф связей</h2>
          <form method="dialog"><button className="quiet">Закрыть</button></form>
        </header>
        <p role="status" className="graph-summary">{graphRequest ? 'Открываем граф…' : graph?.summary || (graphJob && graphJob.stage !== 'ready' ? jobLabel(graphJob) : 'Загружаем граф…')}</p>
        {graphJob?.stage === 'error' && <button type="button" className="quiet" onClick={() => retryJob(graphJob.id)}>Повторить построение</button>}
        {graphJob && !['ready','error'].includes(graphJob.stage) && <p className="graph-background">
          <i className="working-ring" aria-hidden="true"/> Граф строится в фоне. Вкладку можно закрыть.</p>}
        {graphOpen && !graphRequest && graph?.graph && <React.Suspense fallback={<p>Открываем граф…</p>}>
          <KnowledgeGraph graph={graph.graph} onSource={s=>read(s)}/></React.Suspense>}
        {graphOpen && !graph?.graph && <LiveGraph key={graphId} job={graphJob} path={path} onSource={read} />}
      </dialog>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<Root />);
