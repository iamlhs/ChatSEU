(() => {
  'use strict';

  const ICON_PATHS = {
    book: '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    check: '<path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>',
    chart: '<path d="M3 3v18h18"/><rect x="7" y="12" width="3" height="6" rx="1"/><rect x="12" y="8" width="3" height="10" rx="1"/><rect x="17" y="5" width="3" height="13" rx="1"/>',
    calendar: '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    door: '<path d="M3 21h18"/><path d="M6 21V5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v16"/><path d="M14 12h.01"/>',
    spark: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15z"/>',
    layers: '<path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="m2 12 10 5 10-5"/><path d="m2 17 10 5 10-5"/>',
    send: '<path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    tool: '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
    quote: '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    arrow: '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    arrowUpRight: '<path d="M7 17 17 7"/><path d="M7 7h10v10"/>',
    alert: '<circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/>',
    user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    cap: '<path d="M22 10 12 5 2 10l10 5 10-5Z"/><path d="M6 12v5c3 2 9 2 12 0v-5"/><path d="M22 10v6"/>',
  };

  const ROUTE_ICONS = { rag: 'book', tool: 'tool', hybrid: 'layers', chat: 'spark' };

  const OBSERVATIONS = {
    ok: { label: '调用成功', cls: 'ok' },
    empty_result: { label: '无结果', cls: 'warn' },
    need_clarification: { label: '待补充参数', cls: 'warn' },
    invalid_param: { label: '参数无效', cls: 'bad' },
    tool_not_allowed: { label: '未授权工具', cls: 'bad' },
    duplicate_call: { label: '已拦截重复调用', cls: 'bad' },
    unknown_tool: { label: '未知工具', cls: 'bad' },
    execution_error: { label: '执行失败', cls: 'bad' },
    error: { label: '调用失败', cls: 'bad' },
  };

  const KB_COLORS = ['#17916c', '#c08a2e', '#3d8bd9', '#8c6fd6', '#d06b57'];

  const state = {
    status: null,
    history: [],
    streaming: false,
    controller: null,
    active: null,
    started: false,
    theme: 'light',
    sessionId: '',
    clientId: '',
    userId: 'demo-user',
    stopReadyAt: 0,
  };

  const els = {
    welcome: document.getElementById('welcome'),
    promptGrid: document.getElementById('prompt-grid'),
    messages: document.getElementById('messages'),
    chatScroll: document.getElementById('chat-scroll'),
    input: document.getElementById('input'),
    composer: document.getElementById('composer'),
    sendBtn: document.getElementById('send-btn'),
    exampleList: document.getElementById('example-list'),
    exampleCount: document.getElementById('example-count'),
    kbList: document.getElementById('kb-list'),
    kbCount: document.getElementById('kb-count'),
    statusPill: document.getElementById('status-pill'),
    statusText: document.getElementById('status-text'),
    topbarSub: document.getElementById('topbar-sub'),
    sideModeText: document.getElementById('side-mode-text'),
    sideDot: document.getElementById('side-dot'),
    eyebrowText: document.getElementById('eyebrow-text'),
    themeToggle: document.getElementById('theme-toggle'),
    newChat: document.getElementById('new-chat'),
    menuBtn: document.getElementById('menu-btn'),
    sidebarClose: document.getElementById('sidebar-close'),
    sidebarScrim: document.getElementById('sidebar-scrim'),
    toastStack: document.getElementById('toast-stack'),
  };

  /* ------------------------------------------------------------ Utilities */

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[ch]));
  }

  const escapeAttr = escapeHtml;

  function icon(name, className = '') {
    const cls = className ? `icon ${className}` : 'icon';
    return `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name] || ICON_PATHS.spark}</svg>`;
  }

  function timeNow() {
    return new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false });
  }

  function randomId(prefix) {
    const raw = window.crypto && typeof window.crypto.randomUUID === 'function'
      ? window.crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    return `${prefix}-${raw}`;
  }

  function loadClientId() {
    try {
      const saved = localStorage.getItem('chatseu-client-id');
      if (saved) return saved;
      const created = randomId('client');
      localStorage.setItem('chatseu-client-id', created);
      return created;
    } catch (error) {
      return randomId('client');
    }
  }

  function inlineMd(text) {
    const codes = [];
    let value = escapeHtml(text);
    value = value.replace(/`([^`\n]+)`/g, (_, code) => {
      codes.push(code);
      return `\u0001IC${codes.length - 1}\u0001`;
    });
    value = value.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    value = value.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    value = value.replace(
      /\[([a-z][a-z0-9-]*:\d+)\]/g,
      '<button class="cite-chip" type="button" data-doc="$1" title="定位到引用来源">$1</button>'
    );
    value = value.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    value = value.replace(/\u0001IC(\d+)\u0001/g, (_, index) => `<code>${codes[Number(index)]}</code>`);
    return value;
  }

  function renderMarkdown(raw) {
    const source = String(raw || '').replace(/\r\n/g, '\n');
    const codeBlocks = [];
    const masked = source.replace(/```([\w+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      codeBlocks.push({ lang: lang || '', code: code.replace(/\n$/, '') });
      return `\n\u0000CODE${codeBlocks.length - 1}\u0000\n`;
    });
    const lines = masked.split('\n');
    const out = [];
    let i = 0;

    const isTableRow = (line) => /^\s*\|.*\|\s*$/.test(line);
    const isTableSeparator = (line) => /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
    const isBlockStart = (line) => /^\s*$/.test(line)
      || /^\u0000CODE\d+\u0000$/.test(line.trim())
      || /^#{1,6}\s+/.test(line)
      || /^>\s?/.test(line)
      || /^\s*[-*•]\s+/.test(line)
      || /^\s*\d+[.)、]\s+/.test(line)
      || /^---+$/.test(line.trim())
      || isTableRow(line);

    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim()) {
        i += 1;
        continue;
      }

      const codeMatch = line.trim().match(/^\u0000CODE(\d+)\u0000$/);
      if (codeMatch) {
        const block = codeBlocks[Number(codeMatch[1])];
        out.push(`<pre><code>${escapeHtml(block.code)}</code></pre>`);
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^(#{1,6})\s+(.*)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const tag = level <= 2 ? 'h3' : `h${Math.min(level + 1, 6)}`;
        out.push(`<${tag}>${inlineMd(headingMatch[2])}</${tag}>`);
        i += 1;
        continue;
      }

      if (/^---+$/.test(line.trim())) {
        out.push('<hr>');
        i += 1;
        continue;
      }

      if (/^>\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^>\s?/, ''));
          i += 1;
        }
        out.push(`<blockquote>${quoteLines.map(inlineMd).join('<br>')}</blockquote>`);
        continue;
      }

      if (isTableRow(line) && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        const splitRow = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
        const headers = splitRow(line);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && isTableRow(lines[i])) {
          bodyRows.push(splitRow(lines[i]));
          i += 1;
        }
        const headHtml = headers.map((cell) => `<th>${inlineMd(cell)}</th>`).join('');
        const bodyHtml = bodyRows
          .map((row) => `<tr>${row.map((cell) => `<td>${inlineMd(cell)}</td>`).join('')}</tr>`)
          .join('');
        out.push(`<div class="table-wrap"><table><thead><tr>${headHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`);
        continue;
      }

      if (/^\s*[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*•]\s+/, ''));
          i += 1;
        }
        out.push(`<ul>${items.map((item) => `<li>${inlineMd(item)}</li>`).join('')}</ul>`);
        continue;
      }

      if (/^\s*\d+[.)、]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)、]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+[.)、]\s+/, ''));
          i += 1;
        }
        out.push(`<ol>${items.map((item) => `<li>${inlineMd(item)}</li>`).join('')}</ol>`);
        continue;
      }

      const paragraph = [line];
      i += 1;
      while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) {
        paragraph.push(lines[i]);
        i += 1;
      }
      out.push(`<p>${paragraph.map(inlineMd).join('<br>')}</p>`);
    }

    return out.join('');
  }

  /* -------------------------------------------------------- Render helpers */

  function renderExamples(examples) {
    els.exampleList.innerHTML = examples.map((example) => `
      <button type="button" class="example-item" data-prompt="${escapeAttr(example.text)}">
        <span class="example-icon">${icon(example.icon || 'spark')}</span>
        <span class="example-text">${escapeHtml(example.text)}</span>
        <span class="example-arrow">${icon('arrow')}</span>
      </button>`).join('');
  }

  function renderFeatured(featured, examples) {
    const byText = new Map(examples.map((example) => [example.text, example]));
    els.promptGrid.innerHTML = featured.map((text) => {
      const example = byText.get(text) || { text, tag: '试试看', icon: 'spark' };
      return `
        <button type="button" class="prompt-card" data-prompt="${escapeAttr(example.text)}">
          <span class="prompt-icon">${icon(example.icon || 'spark')}</span>
          <span class="prompt-copy">
            <strong>${escapeHtml(example.text)}</strong>
            <small>${escapeHtml(example.tag || '')}</small>
          </span>
          <span class="prompt-go">${icon('arrow')}</span>
        </button>`;
    }).join('');
  }

  function renderKb(sources) {
    els.kbList.innerHTML = sources.map((source, index) => `
      <a class="kb-item" href="${escapeAttr(source.url || '#')}" target="_blank" rel="noopener noreferrer" title="${escapeAttr(source.title)}">
        <span class="kb-dot" style="--dot:${KB_COLORS[index % KB_COLORS.length]}"></span>
        <span class="kb-copy">
          <span class="kb-title">${escapeHtml(source.title)}</span>
          <span class="kb-meta">${Number(source.chunks) || 0} 个片段 · 抓取于 ${escapeHtml(source.retrieved_at || '')}</span>
        </span>
        ${icon('arrowUpRight', 'kb-arrow')}
      </a>`).join('');
  }

  function renderStatus(data) {
    state.status = data;
    const isDeepSeek = data.mode === 'deepseek';
    const sources = data.sources || [];
    const tools = data.tools || [];
    const examples = data.examples || [];

    els.statusPill.classList.remove('offline');
    els.statusPill.classList.toggle('local', !isDeepSeek);
    els.statusText.textContent = isDeepSeek ? `DeepSeek 在线 · ${data.model}` : '本地演示模式';
    els.statusPill.title = data.notice || '';
    els.topbarSub.textContent = `${sources.length} 篇资料快照 · ${data.knowledge_chunks} 个检索片段 · ${tools.length} 个校园工具`;
    els.sideModeText.textContent = isDeepSeek ? `DeepSeek 已连接 · ${data.model}` : '本地演示模式 · 规则 + RAG';
    els.sideDot.classList.toggle('local', !isDeepSeek);
    els.sideDot.classList.remove('offline');
    els.eyebrowText.textContent = isDeepSeek
      ? 'DeepSeek 在线 · RAG 检索 · Function Calling · SSE 流式输出'
      : '本地演示模式 · RAG 检索 · Function Calling · SSE 流式输出';
    els.eyebrowText.parentElement.title = data.notice || '';
    els.kbCount.textContent = `${sources.length} 篇`;
    els.exampleCount.textContent = `${examples.length} 个`;

    renderExamples(examples);
    renderKb(sources);
    renderFeatured(data.featured || examples.slice(0, 4).map((item) => item.text), examples);

    if (!isDeepSeek) {
      showToast('未检测到 DEEPSEEK_API_KEY，当前使用本地演示模式', 'info');
    }
  }

  async function loadStatus() {
    try {
      const response = await fetch('/api/status', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      renderStatus(await response.json());
    } catch (error) {
      els.statusPill.classList.add('offline');
      els.statusText.textContent = '服务未连接';
      els.topbarSub.textContent = '请确认本地服务已启动';
      els.sideModeText.textContent = '无法连接后端服务';
      els.sideDot.classList.add('offline');
      showToast('无法连接后端服务，请确认已运行 python apps/web_demo.py', 'error');
    }
  }

  /* ------------------------------------------------------------- Tool cards */

  function toolCardHtml(tool) {
    const info = OBSERVATIONS[tool.observation] || { label: tool.ok ? '调用成功' : '调用失败', cls: tool.ok ? 'ok' : 'bad' };
    const args = tool.arguments;
    let argsChips = '';
    if (args && typeof args === 'object' && !Array.isArray(args) && Object.keys(args).length) {
      argsChips = Object.entries(args)
        .map(([key, value]) => {
          const rendered = Array.isArray(value) ? `[${value.join(', ')}]` : String(value);
          return `<span class="tool-arg">${escapeHtml(key)}=${escapeHtml(rendered)}</span>`;
        })
        .join('');
    } else if (typeof args === 'string' && args.trim()) {
      argsChips = `<span class="tool-arg">${escapeHtml(args)}</span>`;
    }
    const argsText = typeof args === 'string' ? args : JSON.stringify(args ?? {}, null, 2);
    const resultText = tool.ok ? JSON.stringify(tool.data, null, 2) : (tool.message || tool.error_code || '（无返回）');
    const provenance = tool.provenance ? ` · ${tool.provenance}` : '';
    return `
      <div class="tool-card ${info.cls}">
        <div class="tool-head">
          <span class="tool-icon">${icon('tool')}</span>
          <code class="tool-name">${escapeHtml(tool.name || 'tool')}</code>
          <span class="tool-badge">${escapeHtml(info.label)}</span>
        </div>
        ${argsChips ? `<div class="tool-args">${argsChips}</div>` : ''}
        <details class="tool-details">
          <summary>查看参数与返回${escapeHtml(provenance)}</summary>
          <pre>参数\n${escapeHtml(argsText)}\n\n返回\n${escapeHtml(resultText)}</pre>
        </details>
      </div>`;
  }

  function citationsHtml(citations) {
    if (!citations.length) return '';
    const cards = citations.map((citation, index) => `
      <article class="citation-card" data-doc="${escapeAttr(citation.doc_id)}">
        <div class="citation-top">
          <span class="citation-index">${index + 1}</span>
          <span class="citation-title" title="${escapeAttr(citation.title || citation.doc_id)}">${escapeHtml(citation.title || citation.doc_id)}</span>
        </div>
        <p class="citation-snippet">${escapeHtml(citation.snippet || citation.text || '')}</p>
        <div class="citation-foot">
          <span class="citation-id">${escapeHtml(citation.doc_id)} · ${escapeHtml(citation.retrieved_at || '')}</span>
          <a href="${escapeAttr(citation.source_url || '#')}" target="_blank" rel="noopener noreferrer">原文 ${icon('arrowUpRight')}</a>
        </div>
      </article>`).join('');
    return `
      <div class="citations-head">
        ${icon('quote')}
        <span>参考来源</span>
        <span class="citation-count">${citations.length}</span>
      </div>
      <div class="citation-list">${cards}</div>`;
  }

  /* ------------------------------------------------------------- Messages */

  function createMessage(role, text = '') {
    const row = document.createElement('div');
    row.className = `message ${role}`;
    if (role === 'user') {
      row.innerHTML = `
        <div class="avatar user" aria-hidden="true">${icon('user')}</div>
        <div class="message-body">
          <div class="message-meta"><span class="name">你</span><span class="time">${timeNow()}</span></div>
          <div class="bubble user"></div>
        </div>`;
      row.querySelector('.bubble').textContent = text;
      els.messages.appendChild(row);
      return { row, isBot: false };
    }
    row.innerHTML = `
      <div class="avatar bot" aria-hidden="true">${icon('cap')}</div>
      <div class="message-body">
        <div class="message-meta">
          <span class="name">ChatSEU</span>
          <span class="route-badge" hidden></span>
          <span class="time">${timeNow()}</span>
        </div>
        <div class="bubble bot">
          <div class="notice-slot"></div>
          <div class="typing" aria-label="正在思考"><span></span><span></span><span></span></div>
          <div class="tools" hidden></div>
          <div class="md"></div>
          <div class="citations" hidden></div>
          <div class="msg-actions" hidden>
            <button type="button" class="action-btn copy-btn">${icon('copy')}<span>复制回答</span></button>
          </div>
        </div>
      </div>`;
    els.messages.appendChild(row);
    return {
      row,
      isBot: true,
      bubble: row.querySelector('.bubble'),
      badge: row.querySelector('.route-badge'),
      noticeSlot: row.querySelector('.notice-slot'),
      typing: row.querySelector('.typing'),
      toolsEl: row.querySelector('.tools'),
      md: row.querySelector('.md'),
      citationsEl: row.querySelector('.citations'),
      actions: row.querySelector('.msg-actions'),
      raw: '',
      tools: [],
      citations: [],
      done: false,
      streaming: true,
      error: false,
    };
  }

  function handleEvent(event, assistant) {
    switch (event.type) {
      case 'meta': {
        assistant.badge.hidden = false;
        assistant.badge.dataset.route = event.route || 'chat';
        assistant.badge.innerHTML = `${icon(ROUTE_ICONS[event.route] || 'spark')}<span>${escapeHtml(event.route_label || '')}</span>`;
        assistant.badge.title = event.reason || '';
        break;
      }
      case 'notice': {
        const box = document.createElement('div');
        box.className = 'notice-inline';
        box.innerHTML = `${icon('info')}<span>${escapeHtml(event.message || '')}</span>`;
        assistant.noticeSlot.appendChild(box);
        showToast(event.message || '', 'info');
        break;
      }
      case 'citation': {
        assistant.citations.push(event);
        assistant.citationsEl.hidden = false;
        assistant.citationsEl.innerHTML = citationsHtml(assistant.citations);
        break;
      }
      case 'tool': {
        assistant.tools.push(event);
        assistant.toolsEl.hidden = false;
        assistant.toolsEl.innerHTML = assistant.tools.map(toolCardHtml).join('');
        break;
      }
      case 'token': {
        if (!assistant.typing.hidden) assistant.typing.hidden = true;
        assistant.raw += event.text || '';
        assistant.md.innerHTML = renderMarkdown(assistant.raw) + '<span class="stream-cursor"></span>';
        scrollIfNearBottom();
        break;
      }
      case 'error': {
        assistant.error = true;
        if (!assistant.typing.hidden) assistant.typing.hidden = true;
        const box = document.createElement('div');
        box.className = 'notice-inline error';
        box.innerHTML = `${icon('alert')}<span>${escapeHtml(event.message || '请求出错')}</span>`;
        assistant.noticeSlot.appendChild(box);
        break;
      }
      case 'done': {
        assistant.done = true;
        assistant.streaming = false;
        if (!assistant.typing.hidden) assistant.typing.hidden = true;
        if (event.answer) assistant.raw = event.answer;
        assistant.md.innerHTML = renderMarkdown(assistant.raw);
        if (assistant.citations.length) {
          assistant.citationsEl.hidden = false;
          assistant.citationsEl.innerHTML = citationsHtml(assistant.citations);
        }
        if (assistant.raw) assistant.actions.hidden = false;
        assistant.row.classList.add('done');
        break;
      }
      default:
        break;
    }
  }

  function parseSseFrame(frame) {
    let eventType = 'message';
    const dataLines = [];
    for (const line of frame.split('\n')) {
      if (line.startsWith('event:')) {
        eventType = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return null;
    try {
      const payload = JSON.parse(dataLines.join('\n'));
      return { type: payload.type || eventType, payload };
    } catch (error) {
      return null;
    }
  }

  function finalizeAssistant(assistant, message, completed, aborted = false) {
    if (!assistant.typing.hidden) assistant.typing.hidden = true;
    assistant.streaming = false;
    if (assistant.raw) {
      assistant.md.innerHTML = renderMarkdown(assistant.raw);
      assistant.actions.hidden = false;
      if (aborted) {
        const box = document.createElement('div');
        box.className = 'notice-inline';
        box.innerHTML = `${icon('info')}<span>已停止生成，以上为已输出的部分内容。</span>`;
        assistant.noticeSlot.appendChild(box);
      }
    } else if (!assistant.error) {
      assistant.md.innerHTML = renderMarkdown('抱歉，没有收到有效回答，请稍后重试。');
    }
    assistant.row.classList.add('done');
    if (completed && assistant.done && assistant.raw) {
      state.history.push({ role: 'user', content: message }, { role: 'assistant', content: assistant.raw });
      if (state.history.length > 12) state.history = state.history.slice(-12);
    }
    scrollIfNearBottom();
  }

  /* ------------------------------------------------------------- Streaming */

  async function sendMessage(rawText) {
    const message = String(rawText || '').trim();
    if (!message) return;
    if (state.streaming) {
      showToast('正在生成回答，请稍候或先停止当前生成', 'info');
      return;
    }

    if (!state.started) {
      state.started = true;
      els.welcome.hidden = true;
    }
    createMessage('user', message);
    els.input.value = '';
    autoResizeInput();
    const controller = new AbortController();
    setStreaming(true);
    state.controller = controller;

    const assistant = createMessage('assistant');
    state.active = assistant;
    scrollToBottom(true);

    const historySnapshot = state.history.slice(-8);
    const requestId = randomId('req');

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Client-Id': state.clientId,
          'X-User-Id': state.userId,
          'X-Session-Id': state.sessionId,
          'X-Request-Id': requestId,
          'X-Idempotency-Key': requestId,
        },
        body: JSON.stringify({
          message,
          history: historySnapshot,
          session_id: state.sessionId,
          request_id: requestId,
        }),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        let detail = '';
        try {
          const payload = await response.json();
          detail = typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail || payload);
        } catch (error) {
          detail = await response.text().catch(() => '');
        }
        throw new Error(`请求失败（HTTP ${response.status}）${detail ? '：' + String(detail).slice(0, 180) : ''}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done: streamDone } = await reader.read();
        if (streamDone) break;
        buffer += decoder.decode(value, { stream: true });
        let match;
        while ((match = buffer.match(/\r?\n\r?\n/))) {
          const frame = buffer.slice(0, match.index);
          buffer = buffer.slice(match.index + match[0].length);
          const parsed = parseSseFrame(frame);
          if (parsed) handleEvent(parsed.payload, assistant);
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        const parsed = parseSseFrame(buffer);
        if (parsed) handleEvent(parsed.payload, assistant);
      }
      finalizeAssistant(assistant, message, true);
    } catch (error) {
      if (error && error.name === 'AbortError') {
        finalizeAssistant(assistant, message, false, true);
        showToast('已停止生成', 'info');
      } else {
        assistant.error = true;
        if (!assistant.typing.hidden) assistant.typing.hidden = true;
        const box = document.createElement('div');
        box.className = 'notice-inline error';
        box.innerHTML = `${icon('alert')}<span>${escapeHtml(error && error.message ? error.message : '请求失败')}</span>`;
        assistant.noticeSlot.appendChild(box);
        if (!assistant.raw) {
          assistant.md.innerHTML = renderMarkdown('抱歉，请求没有成功，请检查本地服务是否正常运行后重试。');
        }
        assistant.row.classList.add('done');
        showToast(error && error.message ? error.message : '请求失败', 'error');
      }
    } finally {
      if (state.controller === controller) {
        setStreaming(false);
      }
    }
  }

  function setStreaming(flag) {
    state.streaming = flag;
    if (flag) state.stopReadyAt = performance.now() + 250;
    if (!flag) state.controller = null;
    updateSendButton();
  }

  function stopStreaming() {
    if (!state.controller) return;
    if (performance.now() < state.stopReadyAt) return;
    state.controller.abort();
  }

  function updateSendButton() {
    if (state.streaming) {
      els.sendBtn.disabled = false;
      els.sendBtn.classList.add('stop');
      els.sendBtn.title = '停止生成';
      els.sendBtn.setAttribute('aria-label', '停止生成');
      return;
    }
    els.sendBtn.classList.remove('stop');
    els.sendBtn.title = '发送';
    els.sendBtn.setAttribute('aria-label', '发送');
    els.sendBtn.disabled = !els.input.value.trim();
  }

  /* ---------------------------------------------------------- Scroll / UI */

  function isNearBottom() {
    const el = els.chatScroll;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 160;
  }

  function scrollIfNearBottom() {
    if (isNearBottom()) {
      els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    }
  }

  function scrollToBottom(force = false) {
    if (!force && !isNearBottom()) return;
    requestAnimationFrame(() => {
      els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    });
  }

  function autoResizeInput() {
    els.input.style.height = 'auto';
    els.input.style.height = `${Math.min(els.input.scrollHeight, 168)}px`;
  }

  function showToast(message, kind = 'info') {
    if (!message) return;
    const toast = document.createElement('div');
    toast.className = `toast ${kind}`;
    const iconName = kind === 'error' ? 'alert' : kind === 'success' ? 'check' : 'info';
    toast.innerHTML = `${icon(iconName)}<span>${escapeHtml(message)}</span>`;
    els.toastStack.appendChild(toast);
    setTimeout(() => {
      toast.classList.add('leaving');
      setTimeout(() => toast.remove(), 260);
    }, kind === 'error' ? 5200 : 3200);
  }

  function openSidebar() {
    document.body.classList.add('sidebar-open');
  }

  function closeSidebar() {
    document.body.classList.remove('sidebar-open');
  }

  function newChat() {
    if (state.controller) state.controller.abort();
    state.history = [];
    state.started = false;
    state.active = null;
    state.streaming = false;
    state.controller = null;
    state.sessionId = randomId('session');
    els.messages.innerHTML = '';
    els.welcome.hidden = false;
    updateSendButton();
    closeSidebar();
    scrollToBottom(true);
    els.input.focus({ preventScroll: true });
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.dataset.theme = theme;
    els.themeToggle.innerHTML = icon(theme === 'dark' ? 'sun' : 'moon');
    const label = theme === 'dark' ? '切换到浅色主题' : '切换到深色主题';
    els.themeToggle.title = label;
    els.themeToggle.setAttribute('aria-label', label);
    try {
      localStorage.setItem('chatseu-theme', theme);
    } catch (error) {
      /* storage may be unavailable in private mode */
    }
  }

  function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem('chatseu-theme');
    } catch (error) {
      saved = null;
    }
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    applyTheme(saved || (prefersDark ? 'dark' : 'light'));
  }

  /* ---------------------------------------------------------------- Events */

  function bindEvents() {
    els.composer.addEventListener('submit', (event) => {
      event.preventDefault();
      if (state.streaming) {
        stopStreaming();
        return;
      }
      sendMessage(els.input.value);
    });

    els.input.addEventListener('input', () => {
      autoResizeInput();
      updateSendButton();
    });

    els.input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (state.streaming) return;
        if (els.input.value.trim()) sendMessage(els.input.value);
      }
    });

    const onPromptClick = (event) => {
      const target = event.target.closest('[data-prompt]');
      if (!target) return;
      closeSidebar();
      sendMessage(target.dataset.prompt);
    };
    els.exampleList.addEventListener('click', onPromptClick);
    els.promptGrid.addEventListener('click', onPromptClick);

    els.messages.addEventListener('click', async (event) => {
      const copyButton = event.target.closest('.copy-btn');
      if (copyButton) {
        const row = copyButton.closest('.message');
        const markdown = row ? row.querySelector('.md') : null;
        const text = markdown ? markdown.innerText : '';
        try {
          await navigator.clipboard.writeText(text);
          const label = copyButton.querySelector('span');
          if (label) label.textContent = '已复制';
          showToast('已复制回答', 'success');
          setTimeout(() => {
            if (label) label.textContent = '复制回答';
          }, 1600);
        } catch (error) {
          showToast('复制失败，请手动选择文本复制', 'error');
        }
        return;
      }
      const chip = event.target.closest('.cite-chip');
      if (chip) {
        const row = chip.closest('.message');
        const docId = chip.dataset.doc;
        const card = row
          ? Array.from(row.querySelectorAll('.citation-card')).find((item) => item.dataset.doc === docId)
          : null;
        if (card) {
          card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          card.classList.remove('flash');
          void card.offsetWidth;
          card.classList.add('flash');
        } else {
          showToast('该引用未出现在下方的参考来源中', 'info');
        }
      }
    });

    els.themeToggle.addEventListener('click', () => {
      applyTheme(state.theme === 'dark' ? 'light' : 'dark');
    });

    els.newChat.addEventListener('click', newChat);
    els.menuBtn.addEventListener('click', openSidebar);
    els.sidebarClose.addEventListener('click', closeSidebar);
    els.sidebarScrim.addEventListener('click', closeSidebar);

    document.addEventListener('keydown', (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        newChat();
      }
      if (event.key === 'Escape') closeSidebar();
    });

    window.addEventListener('resize', () => {
      if (window.innerWidth > 960) closeSidebar();
    });
  }

  function init() {
    initTheme();
    state.clientId = loadClientId();
    state.sessionId = randomId('session');
    bindEvents();
    autoResizeInput();
    updateSendButton();
    loadStatus();
    els.input.focus({ preventScroll: true });
  }

  init();
})();
