import React from 'react';
import Markdown from 'react-markdown';
import gfm from 'remark-gfm';
import math from 'remark-math';
import katex from 'rehype-katex';
import 'katex/dist/katex.min.css';

export function DocumentMarkdown({ children, components }) {
  return <Markdown skipHtml remarkPlugins={[gfm, math]} rehypePlugins={[[katex, {throwOnError:false, trust:false}]]}
    components={{img: () => null, ...components}}>{children || ''}</Markdown>;
}

// Older visual readings sometimes used two labelled lines in place of a Markdown table.
export function PageReading({ text }) {
  const lines = (text || '').split(/\r?\n/);
  const plain = line => line.replace(/\*\*/g, '').trim();
  const header = lines.findIndex(l => /^заголов(?:ок|ки) столбцов\s*:/i.test(plain(l)));
  const row = lines.findIndex((l,i) => i > header && /^строк[аи] данных\s*:/i.test(plain(l)));
  if (header < 0 || row < 0) return <DocumentMarkdown>{text}</DocumentMarkdown>;
  const after = line => line.replace(/^[^:]*:\s*\*{0,2}\s*/, '').trim();
  const cells = line => line.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
  let headerEnd = header;
  let headerLine = after(lines[header]);
  if (!headerLine && lines[header+1]?.includes('|')) headerLine = lines[++headerEnd];
  const titles = cells(headerLine);
  let end = row;
  const rows = [];
  if (after(lines[row])) rows.push(cells(after(lines[row])));
  while (end+1 < lines.length && (!lines[end+1].trim() || lines[end+1].includes('|'))) {
    const line = lines[++end].trim();
    if (line) rows.push(cells(line));
  }
  if (titles.length < 2 || !rows.length || rows.some(values => values.length !== titles.length))
    return <DocumentMarkdown>{text}</DocumentMarkdown>;
  const table = ['| '+titles.join(' | ')+' |', '| '+titles.map(()=>'---').join(' | ')+' |',
    ...rows.map(values=>'| '+values.join(' | ')+' |')];
  return <DocumentMarkdown>{[...lines.slice(0, header), ...lines.slice(headerEnd+1,row), '',
    ...table, '', ...lines.slice(end+1)].join('\n')}</DocumentMarkdown>;
}
