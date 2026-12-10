/* LLM calls page (#/llm): every LLM call of the local AI Agent Platform, the model each one goes to,
   runtime models, recent calls, and the talk-bench tests of the local platform with the LLM setup
   they ran on. Backend: app/llm_calls.py → the platform's dev API /dev/llm-calls.
   Loaded before index.html's main script; it uses that script's globals (esc, setView, ICONS,
   routeSeq, testPollTimer, fmtWhen, fmtElapsed, jobStatusHTML, jobResultHTML, jobRunning,
   smoothScroll) only at call time.

   Layout: summary chips, then tabs — "Call models" (one card per module, a model picker per call and
   one for the whole module), "Models", "Recent calls", "Tests", "History". The tab is kept in the
   hash (#/llm?tab=models) with replaceState, so switching tabs never re-runs the route. */

const LLM_GROUPS = [
  ['agent', 'Agent turns', 'The coordinator, the agents and the guardrail that speak to the caller'],
  ['voice', 'Voice', 'Fillers, turn taking, language detection and the other real-time helpers'],
  ['context', 'Context & summaries', 'Summaries and extraction over the conversation'],
  ['overwatch', 'Overwatch', 'Judges and rewrites that check the agent\'s answers'],
  ['design', 'Agent builder', 'Calls made while building or reviewing an agent'],
  ['simulator', 'Simulator', 'The platform\'s own simulated users'],
  ['other', 'Other', 'Calls seen at runtime that the platform does not list'],
];
const LLM_TABS = [['calls', 'Call models'], ['models', 'Models'], ['recent', 'Recent calls'], ['tests', 'Tests'], ['history', 'History']];
const LLM_EFFORTS = ['', 'minimal', 'low', 'medium', 'high'];
const llmState = { data: null, editing: null, tab: 'calls', filter: 'all', q: '', busy: false, source: 'baseten', names: [] };
/* Where a new model lives. Each source fills the form with settings that suit it; anyone may add a Baseten model,
   the others only in the viewer opened at localhost (their base URL decides where a key goes). */
const LLM_SOURCES = [
  ['baseten', 'Baseten', 'A model deployed on Baseten (e.g. a fine-tune): give its model ID'],
  ['local', 'Local server', 'An OpenAI-compatible server on the platform\'s host: vLLM, SGLang, llama.cpp, Ollama, LM Studio…'],
  ['custom', 'Other', 'Any endpoint, every setting by hand'],
];
const LLM_SOURCE_DEFAULTS = {
  baseten: { provider_type: 'openai_compatible', api_key_env: 'BASETEN_API_KEY', timeout_seconds: 60, max_completion_tokens: 2048, temperature: 0, fold_system_messages: true, disable_thinking_mode: true },
  local: { provider_type: 'openai_compatible', api_key_env: '', base_url: 'http://127.0.0.1:8000/v1', timeout_seconds: 60, max_completion_tokens: 2048, temperature: 0, fold_system_messages: true, disable_thinking_mode: true },
  custom: {},
};
const llmBasetenId = s => { const m = /model-([a-z0-9]+)\.api\.baseten\.co/i.exec(s || ''); return m ? m[1].toLowerCase() : (/^[a-z0-9]+$/i.test((s || '').trim()) ? s.trim().toLowerCase() : ''); };
const llmBasetenUrl = id => `https://model-${id}.api.baseten.co/environments/production/sync/v1`;
const llmOk = m => m.check && m.check.state === 'ok';
const LLM_RESET_ICON = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>';

(function llmStyles() {
  const css = `
  #llmPage .page-head { margin-bottom: 4px; }
  .llm-sub { font-size: 13px; color: var(--muted); margin-top: 4px; max-width: 760px; line-height: 1.5; }
  .llm-kpis { grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); margin: 16px 0 18px; }
  .llm-kpis .v.mono { font-family: var(--mono); font-size: 14px; letter-spacing: 0; margin-top: 6px; overflow-wrap: anywhere; line-height: 1.35; }
  .llm-kpis .v.bad { color: var(--fail); }
  .llm-kpis .v small { font-size: 13px; font-weight: 500; color: var(--muted); }
  .llm-tabs { margin: 0 0 14px; }
  .llm-tabs .seg-n { margin-left: 4px; }
  .llm-notice { margin: 0 0 14px; display: flex; gap: 8px; align-items: flex-start; line-height: 1.5; }
  .llm-notice svg { flex: none; margin-top: 2px; color: var(--muted); }

  .llm-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px; margin: 0 0 12px; }
  .llm-toolbar .search-wrap { flex: 0 1 300px; }
  .llm-toolbar input[type=search] { width: 100%; padding: 7px 10px 7px 30px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--fg); font: inherit; font-size: 13px; }
  .llm-toolbar input[type=search]:focus { outline: none; border-color: var(--focus); box-shadow: 0 0 0 3px var(--ring); }
  .llm-status { font-size: 12.5px; color: var(--muted); margin-left: auto; min-height: 18px; }
  .llm-status.bad { color: var(--fail); }
  .llm-status.ok { color: var(--pass); }

  .llm-mod { padding: 0; overflow: hidden; container-type: inline-size; }
  .llm-mod-head { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; padding: 14px 16px; border-bottom: 1px solid var(--border); background: var(--surface-2); }
  .llm-mod-head > div:first-child { flex: 1 1 260px; min-width: 0; }
  .llm-mod-head h3 { margin: 0; font-size: 14.5px; display: flex; align-items: baseline; gap: 8px; }
  .llm-mod-head .llm-mod-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .llm-mod-count { font-size: 12px; font-weight: 400; color: var(--muted); font-variant-numeric: tabular-nums; }
  .llm-mod-all { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--muted); white-space: nowrap; }
  .llm-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(230px, 290px) minmax(150px, 200px); gap: 8px 20px; align-items: center; padding: 12px 16px; border-top: 1px solid var(--border-soft); transition: background-color var(--dur-2); }
  .llm-mod-head + .llm-row { border-top: 0; }
  .llm-row:hover { background: var(--surface-2); }
  .llm-row.is-set { box-shadow: inset 3px 0 0 var(--focus); }
  .llm-name { font-weight: 600; font-size: 13.5px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .llm-name .badge { font-weight: 500; font-size: 11px; padding: 0 7px; line-height: 17px; }
  .badge.set { background: var(--ring); color: var(--link); border-color: transparent; }
  .llm-desc { font-size: 12.5px; color: var(--muted); margin-top: 3px; line-height: 1.45; }
  .llm-pn { font: 11px/1.4 var(--mono); color: var(--faint); margin-top: 3px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .llm-pick { display: flex; align-items: center; gap: 6px; min-width: 0; }
  .llm-sel { flex: 1; min-width: 0; padding: 7px 28px 7px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--fg); font: inherit; font-size: 13px; text-overflow: ellipsis; transition: border-color var(--dur-1), box-shadow var(--dur-1); }
  .llm-sel:hover:not(:disabled) { border-color: var(--faint); }
  .llm-sel:focus { outline: none; border-color: var(--focus); box-shadow: 0 0 0 3px var(--ring); }
  .llm-sel:disabled { opacity: .6; cursor: not-allowed; }
  .llm-sel.is-set { border-color: var(--focus); }
  .llm-sel.saved { box-shadow: 0 0 0 3px var(--pass-border); }
  .llm-mod-all .llm-sel { flex: none; width: 220px; padding-top: 5px; padding-bottom: 5px; font-size: 12.5px; }
  .llm-reset { width: 30px; height: 30px; color: var(--muted); }
  .llm-reset[hidden] { display: none; }
  .llm-stats { font-size: 12px; color: var(--muted); line-height: 1.55; font-variant-numeric: tabular-nums; }
  .llm-stats b { color: var(--fg); font-weight: 600; }
  .llm-stats .bad { color: var(--fail); font-weight: 600; }
  .llm-stats .last { font-size: 11.5px; }
  .llm-stats .last .mono { font-size: 11.5px; }
  .llm-err { color: var(--fail); font-size: 12px; margin-top: 4px; line-height: 1.45; grid-column: 1 / -1; overflow-wrap: anywhere; }
  .llm-none { padding: 28px 16px; text-align: center; color: var(--muted); font-size: 13px; }

  .llm-models { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .llm-model { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; box-shadow: var(--shadow); }
  .llm-model.is-default { border-color: var(--faint); }
  .llm-model-head { display: flex; align-items: flex-start; gap: 8px; }
  .llm-model-key { font: 600 13.5px/1.4 var(--mono); overflow-wrap: anywhere; flex: 1; min-width: 0; }
  .llm-model-tags { display: flex; flex-wrap: wrap; gap: 4px; }
  .llm-model-tags .badge { font-size: 11px; padding: 0 7px; line-height: 17px; }
  .llm-kv { display: grid; grid-template-columns: 76px minmax(0, 1fr); gap: 4px 10px; font-size: 12px; }
  .llm-kv dt { color: var(--muted); }
  .llm-kv dd { margin: 0; overflow-wrap: anywhere; }
  .llm-opts { display: flex; flex-wrap: wrap; gap: 4px; }
  .llm-opt { font-size: 11.5px; padding: 1px 7px; border-radius: 6px; background: var(--surface-2); color: var(--fg-soft); border: 1px solid var(--border-soft); }
  .llm-model .job-actions { margin-top: auto; padding-top: 2px; }
  .llm-lock { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--muted); }
  .llm-check { font-size: 12px; line-height: 1.45; display: flex; gap: 6px; align-items: baseline; flex-wrap: wrap; }
  .llm-check.ok { color: var(--pass); }
  .llm-check.failed { color: var(--fail); overflow-wrap: anywhere; }
  .llm-check.checking, .llm-check.unchecked { color: var(--muted); }
  .llm-check .muted { color: var(--muted); }
  .llm-model.is-failed { opacity: .85; box-shadow: none; }
  .llm-hidden { margin: 4px 0 16px; }
  .llm-hidden > summary { cursor: pointer; font-size: 13px; color: var(--muted); padding: 6px 0; }
  .llm-hidden > summary b { color: var(--fg); }
  .llm-hidden .llm-models { margin-top: 8px; }
  .llm-models-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin: 0 0 12px; font-size: 12.5px; color: var(--muted); }
  .llm-models-bar .navbtn { margin-left: auto; }
  .llm-src { margin: 0 0 6px; }
  .llm-src-help { font-size: 12.5px; color: var(--muted); margin: 0 0 14px; }
  .llm-find { display: flex; gap: 8px; align-items: center; }
  .llm-find input { flex: 1; min-width: 0; }
  .llm-adv { grid-column: 1 / -1; border-top: 1px solid var(--border-soft); padding-top: 10px; }
  .llm-adv > summary { cursor: pointer; font-size: 13px; color: var(--muted); }
  .llm-adv .form-grid { margin-top: 12px; }
  .llm-result { font-size: 12.5px; white-space: pre-wrap; }
  .llm-result.ok { color: var(--pass); }
  .llm-result.bad { color: var(--fail); }

  .llm-setup { font-size: 12px; line-height: 1.5; max-width: 340px; white-space: normal; }
  .llm-num { text-align: right; font-variant-numeric: tabular-nums; }
  #llmPage .table-wrap { overflow-x: auto; }
  #llmPage table td, #llmPage table th { vertical-align: top; }

  @container (max-width: 760px) {
    .llm-row { grid-template-columns: minmax(0, 1fr) minmax(140px, 180px); }
    .llm-row > div:first-child { grid-column: 1 / -1; }
  }
  @container (max-width: 440px) {
    .llm-row { grid-template-columns: minmax(0, 1fr); }
    .llm-mod-all { width: 100%; }
    .llm-mod-all .llm-sel { flex: 1; width: auto; }
  }
  @media (max-width: 860px) {
    .llm-toolbar .search-wrap { flex: 1 1 100%; }
    .llm-status { margin-left: 0; }
  }`;
  const s = document.createElement('style');
  s.textContent = css;
  document.head.appendChild(s);
})();

async function llmApi(method, url, body) {
  const r = await fetch(url, {
    method, headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let d = null;
  try { d = await r.json(); } catch (_) { /* empty body */ }
  if (!r.ok) throw new Error((d && (d.detail || d.error)) || `${url} → ${r.status}`);
  return d;
}

const llmWhen = iso => iso ? fmtWhen(Date.parse(iso) / 1000) : '—';
const llmMs = ms => ms >= 10000 ? (ms / 1000).toFixed(1) + ' s' : ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms';
const llmShort = name => { const s = name.replace(/^ai_agent_/, '').replace(/_prompt$/, '').replace(/_/g, ' '); return s.charAt(0).toUpperCase() + s.slice(1); };

/* What a call uses when no model is picked for it on this page. */
function llmFallback(c, d) {
  if (c.config_model) return `Config: ${c.config_model}`;
  return c.group === 'agent' ? "Default: the agent's own model" : `Default: ${d.overview.default_model}`;
}

/* Only models that answered their check; a call still set to one that failed keeps it, marked, so the picker
   shows the truth. Models still being checked are listed disabled. */
function llmOptionsHTML(d, selected) {
  const ms = d.overview.models.filter(m => llmOk(m) || m.key === selected);
  const opt = m => `<option value="${esc(m.key)}"${selected === m.key ? ' selected' : ''}>${esc(m.key)}${m.runtime ? ' ★' : ''}${llmOk(m) ? '' : ' — unavailable'}</option>`;
  const shared = ms.filter(m => !m.base_url), own = ms.filter(m => m.base_url);
  const pending = d.overview.models.filter(m => m.check && ['checking', 'unchecked'].includes(m.check.state) && m.key !== selected);
  return (shared.length ? `<optgroup label="Azure (shared endpoint)">${shared.map(opt).join('')}</optgroup>` : '')
    + (own.length ? `<optgroup label="Own endpoint">${own.map(opt).join('')}</optgroup>` : '')
    + (pending.length ? `<optgroup label="Being checked">${pending.map(m => `<option disabled>${esc(m.key)} — checking…</option>`).join('')}</optgroup>` : '');
}

function llmCallRowHTML(c, d) {
  const set = !!c.runtime_model, lock = d.calls_editable === false ? ' disabled' : '';
  const name = llmShort(c.prompt_name);
  const stats = c.count
    ? `<div><b>${c.count}</b> call${c.count === 1 ? '' : 's'} · ${llmMs(c.avg_ms)} avg${c.errors ? ` · <span class="bad">${c.errors} error${c.errors === 1 ? '' : 's'}</span>` : ''}</div>
       <div class="last" title="Last call ${esc(llmWhen(c.last_at))} (Beijing)${c.last_model ? ' on ' + esc(c.last_model) : ''}">${c.last_model ? `<span class="mono">${esc(c.last_model)}</span> · ` : ''}${c.last_at ? fmtElapsed(Date.parse(c.last_at) / 1000) + ' ago' : ''}</div>`
    : '<div>Not called yet</div>';
  return `<div class="llm-row${set ? ' is-set' : ''}" data-row="${esc(c.prompt_name)}">
    <div>
      <div class="llm-name">${esc(name)}${set ? '<span class="badge set" title="Chosen on this page; kept across platform restarts">custom</span>'
        : c.source === 'config' ? '<span class="badge na" title="Set by llm.call-models / LLM_CALL_MODELS">config</span>' : ''}</div>
      ${c.description ? `<div class="llm-desc">${esc(c.description)}</div>` : ''}
      <div class="llm-pn" title="${esc(c.prompt_name)}">${esc(c.prompt_name)}</div>
    </div>
    <div class="llm-pick">
      <select class="llm-sel${set ? ' is-set' : ''}" data-llm-call="${esc(c.prompt_name)}" aria-label="Model for ${esc(name)}"${lock}>
        <option value="">${esc(llmFallback(c, d))}</option>${llmOptionsHTML(d, c.runtime_model)}</select>
      <button class="icon-btn llm-reset" type="button" data-llm-reset="${esc(c.prompt_name)}" title="Back to ${esc(llmFallback(c, d).toLowerCase())}" aria-label="Reset ${esc(name)} to its default model"${set ? '' : ' hidden'}${lock}>${LLM_RESET_ICON}</button>
    </div>
    <div class="llm-stats">${stats}</div>
    ${set && (d.overview.models.find(m => m.key === c.runtime_model)?.check?.state === 'failed')
      ? `<div class="llm-err">${esc(c.runtime_model)} failed its check, so this call's requests fail: pick another model or reset it.</div>` : ''}
    ${c.last_error ? `<div class="llm-err" title="${esc(c.last_error)}">Last error: ${esc(c.last_error.slice(0, 200))}</div>` : ''}
  </div>`;
}

function llmVisible(c) {
  if (llmState.filter === 'set' && !c.runtime_model) return false;
  if (llmState.filter === 'used' && !c.count) return false;
  const q = llmState.q.trim().toLowerCase();
  return !q || [c.prompt_name, c.description, c.runtime_model, c.last_model].some(s => (s || '').toLowerCase().includes(q));
}

function llmModulesHTML(d) {
  const byGroup = {};
  for (const c of d.overview.calls) (byGroup[c.group] ||= []).push(c);
  const lock = d.calls_editable === false ? ' disabled' : '';
  const cards = LLM_GROUPS.filter(([g]) => byGroup[g]).map(([g, label, sub]) => {
    const all = byGroup[g], shown = all.filter(llmVisible), nSet = all.filter(c => c.runtime_model).length;
    if (!shown.length) return '';
    return `<section class="card llm-mod" aria-labelledby="llm-mod-${g}">
      <div class="llm-mod-head">
        <div><h3 id="llm-mod-${g}">${esc(label)}<span class="llm-mod-count">${all.length} call${all.length === 1 ? '' : 's'}${nSet ? ` · ${nSet} custom` : ''}</span></h3><div class="llm-mod-sub">${esc(sub)}</div></div>
        <label class="llm-mod-all">All in module
          <select class="llm-sel" data-llm-group="${g}" aria-label="Set every ${esc(label)} call to a model"${lock}>
            <option value="" selected disabled>Choose a model…</option>
            <option value="__reset">Back to defaults</option>${llmOptionsHTML(d, null)}</select></label>
      </div>
      ${shown.map(c => llmCallRowHTML(c, d)).join('')}
    </section>`;
  }).join('');
  return cards || '<div class="card llm-none">No call matches this filter.</div>';
}

function llmKpisHTML(d) {
  const o = d.overview;
  const calls = o.calls.reduce((n, c) => n + (c.count || 0), 0), errors = o.calls.reduce((n, c) => n + (c.errors || 0), 0);
  const nSet = o.calls.filter(c => c.runtime_model).length;
  return `<div class="chip"><div class="k">Default model</div><div class="v mono" title="${esc(o.default_model)}">${esc(o.default_model)}</div></div>
    <div class="chip"><div class="k">Custom calls</div><div class="v">${nSet} <small>/ ${o.calls.length}</small></div></div>
    <div class="chip"><div class="k" title="Models that answered a real request / all the platform lists">Usable models</div><div class="v">${o.models.filter(llmOk).length} <small>/ ${o.models.length}</small></div></div>
    <div class="chip"><div class="k" title="Since the platform started">LLM calls</div><div class="v">${calls.toLocaleString()}</div></div>
    <div class="chip"><div class="k">Errors</div><div class="v${errors ? ' bad' : ''}">${errors.toLocaleString()}</div></div>`;
}

function llmTabsHTML(d) {
  const n = { models: d.overview.models.filter(llmOk).length, recent: d.overview.recent.length, tests: d.jobs.length };
  return LLM_TABS.map(([id, label]) => `<button type="button" role="tab" id="llm-tab-${id}" aria-controls="llm-panel-${id}"
    aria-selected="${llmState.tab === id}" class="${llmState.tab === id ? 'active' : ''}" data-llm-tab="${id}">${label}${n[id] != null ? `<span class="seg-n">${n[id]}</span>` : ''}</button>`).join('');
}

function llmCheckHTML(m) {
  const c = m.check || { state: 'unchecked' };
  const when = c.at ? ` <span class="muted">· ${fmtElapsed(c.at)} ago</span>` : '';
  if (c.state === 'ok') return `<div class="llm-check ok">✓ Answered in ${llmMs(c.ms)}${c.tool_call ? ' with a tool call' : ' (text, no tool call)'}${when}</div>`;
  if (c.state === 'failed') return `<div class="llm-check failed" title="${esc(c.error || '')}">✗ ${esc((c.error || 'failed').slice(0, 220))}${when}</div>`;
  return `<div class="llm-check ${c.state}">${c.state === 'checking' ? 'Checking…' : 'Not checked yet'}</div>`;
}

function llmIsBaseten(m) { return !!llmBasetenId(m.base_url) && /\.api\.baseten\.co/i.test(m.base_url || ''); }

function llmModelCardHTML(m, d) {
  const lock = d.local === false ? ' disabled' : '';
  const canEdit = m.runtime && (d.local !== false || llmIsBaseten(m));
  const isDefault = m.key === d.overview.default_model;
  const tags = [isDefault ? '<span class="badge pass">default</span>' : '', m.runtime ? '<span class="badge set">added here ★</span>' : '<span class="badge na">application.properties</span>',
    m.base_url ? (m.via_proxy ? '<span class="badge na" title="Sent through the LLM proxy, so its calls show in each trial\'s LLM calls">recorded</span>'
      : '<span class="badge warn" title="Goes to this endpoint directly, past the LLM proxy: its calls are missing from the trials\' LLM calls. Edit → Save model while the proxy runs.">not recorded</span>') : ''].join('');
  const opts = [];
  if (m.model_name) opts.push(`sends ${esc(m.model_name)}`);
  if (m.timeout_seconds) opts.push(`timeout ${m.timeout_seconds} s`);
  if (m.max_completion_tokens) opts.push(`max ${m.max_completion_tokens} tokens`);
  if (m.temperature != null) opts.push(`temperature ${m.temperature}`);
  if (m.ignore_temperature) opts.push('no temperature');
  if (m.reasoning_effort) opts.push(`reasoning ${esc(m.reasoning_effort)}`);
  if (m.disable_thinking_mode) opts.push('thinking off');
  if (m.fold_system_messages) opts.push('folds system messages');
  if (m.context_window_tokens) opts.push(`${Math.round(m.context_window_tokens / 1000)}k context`);
  return `<article class="llm-model${isDefault ? ' is-default' : ''}${m.check?.state === 'failed' ? ' is-failed' : ''}">
    <div class="llm-model-head"><div class="llm-model-key">${esc(m.key)}</div>
      <button class="icon-btn llm-reset" type="button" data-llm-recheck="${esc(m.key)}" title="Check ${esc(m.key)} again" aria-label="Check ${esc(m.key)} again"${m.check?.state === 'checking' ? ' disabled' : ''}>${LLM_RESET_ICON}</button></div>
    ${llmCheckHTML(m)}
    <div class="llm-model-tags">${tags}</div>
    <dl class="llm-kv">
      <dt>Endpoint</dt><dd>${m.base_url ? `<span class="mono">${esc(m.base_url)}</span>` : 'Shared Azure endpoint'}${m.provider_type ? ` <span class="muted">· ${esc(m.provider_type)}</span>` : ''}</dd>
      <dt>API key</dt><dd><span class="mono">${esc(m.api_key_env || m.api_key || '—')}</span></dd>
      ${m.extra_body ? `<dt>Extra body</dt><dd><span class="mono">${esc(m.extra_body)}</span></dd>` : ''}
      <dt>Used by</dt><dd>${m.used_by.length ? m.used_by.map(p => esc(llmShort(p))).join(', ') : '<span class="muted">no call picks it</span>'}</dd>
    </dl>
    ${opts.length ? `<div class="llm-opts">${opts.map(o => `<span class="llm-opt">${o}</span>`).join('')}</div>` : ''}
    ${canEdit || d.local !== false ? `<div class="job-actions">${m.runtime
      ? `<button class="navbtn" type="button" data-llm-edit="${esc(m.key)}">Edit</button>${d.local === false ? '' : `<button class="navbtn danger" type="button" data-llm-del="${esc(m.key)}"${lock}>Remove</button>`}`
      : `<button class="navbtn" type="button" data-llm-copy="${esc(m.key)}"${lock} title="Start a new model from these settings">Copy…</button>`}</div>` : ''}
  </article>`;
}

/* Usable (and still-checking) models first; the ones that failed their check behind a disclosure, with why. */
function llmModelsHTML(d) {
  const ms = d.overview.models, failed = ms.filter(m => m.check?.state === 'failed'), shown = ms.filter(m => m.check?.state !== 'failed');
  const open = document.getElementById('llmHiddenModels')?.open ? ' open' : '';
  return `<div class="llm-models">${shown.map(m => llmModelCardHTML(m, d)).join('') || '<div class="muted">No model has passed its check yet.</div>'}</div>
    ${failed.length ? `<details class="llm-hidden" id="llmHiddenModels"${open}><summary><b>${failed.length} model${failed.length === 1 ? '' : 's'} not usable</b> — listed by the platform but did not answer a real request, so the call pickers leave ${failed.length === 1 ? 'it' : 'them'} out</summary>
      <div class="llm-models">${failed.map(m => llmModelCardHTML(m, d)).join('')}</div></details>` : ''}`;
}

function llmSetupHTML(s) {
  if (!s) return '<span class="muted">before this page tracked changes</span>';
  const calls = Object.entries(s.calls || {});
  const head = `default <span class="mono">${esc(s.default_model || '?')}</span>`;
  if (!calls.length) return `${head}<div class="muted">every call on its default model</div>`;
  return `${head}<div>${calls.map(([k, v]) => `<span class="mono">${esc(llmShort(k))}</span> → <span class="mono">${esc(v.model)}</span>`).join('<br>')}</div>`;
}

function llmJobsRowsHTML(d) {
  return d.jobs.map(j => `<tr>
    <td class="nowrap">${jobStatusHTML(j)}</td>
    <td class="nowrap"><b>${esc(j.agent_name)}</b><div class="subscore">${esc(j.domain)} / ${esc(j.split)}${j.scenario_ids?.length ? ` · ${j.scenario_ids.length} ids` : ''}</div></td>
    <td class="nowrap"><span class="mono muted">${esc(fmtWhen(j.started))}</span><div class="subscore">${fmtElapsed(j.started, j.finished)}</div></td>
    <td>${jobResultHTML(j)}</td>
    <td class="llm-setup">${llmSetupHTML(j.llm_setup)}${j.llm_changes_during
      ? `<div><span class="badge warn" title="Models changed on this page while the test ran: later scenarios used the new setup">changed ${j.llm_changes_during}× during the run</span></div>` : ''}</td>
    <td class="nowrap"><div class="job-actions">
      ${j.run_path ? `<a class="navbtn" href="#/run/${encodeURIComponent(j.run_path)}">Open run</a>` : ''}
      ${j.run_path && j.in_archive !== false ? `<a class="navbtn" href="#/test?from=${encodeURIComponent(j.run_path)}" title="Load this run's agent.yaml and scenarios into Run test; it runs on the current call models">Run again…</a>` : ''}
      <a class="navbtn" href="#/test?job=${encodeURIComponent(j.id)}">Log</a></div></td>
  </tr>`).join('');
}

function llmRecentRowsHTML(d) {
  return d.overview.recent.map(r => `<tr>
    <td class="nowrap mono muted">${esc(llmWhen(r.at))}</td>
    <td><span class="llm-name" style="font-size:13px">${esc(llmShort(r.prompt_name))}</span><div class="llm-pn">${esc(r.prompt_name)}</div></td>
    <td class="nowrap"><span class="mono">${esc(r.model)}</span><div class="subscore">${esc(r.source)}</div></td>
    <td class="llm-num">${llmMs(r.millis)}</td>
    <td>${r.ok ? '<span class="badge pass">ok</span>' : `<span class="badge fail">error</span><div class="llm-err">${esc((r.error || '').slice(0, 160))}</div>`}</td>
    <td class="nowrap mono muted" title="${esc(r.session_id || '')}">${esc(r.interaction_id || (r.session_id || '').slice(0, 8))}</td>
  </tr>`).join('');
}

function llmHistoryHTML(d) {
  if (!d.history.length) return '<div class="empty">No model has been changed on this page yet.</div>';
  const what = e => e.action === 'call' ? `<b>${esc(llmShort(e.target))}</b> → ${e.value ? `<span class="mono">${esc(e.value)}</span>` : 'back to its default'}`
    : e.action === 'model' ? `model <span class="mono">${esc(e.target)}</span> saved`
    : e.action === 'model_removed' ? `model <span class="mono">${esc(e.target)}</span> removed` : esc(e.action);
  return `<div class="table-wrap"><table><tbody>${d.history.map(e =>
    `<tr><td class="nowrap mono muted" style="width:1%">${esc(fmtWhen(e.at))}</td><td>${what(e)}</td></tr>`).join('')}</tbody></table></div>`;
}

function llmFormHTML(d) {
  const f = llmState.editing || {};
  const src = llmState.source, admin = d.local !== false;
  const v = k => esc(f[k] ?? '');
  const srcBtn = ([id, label]) => {
    const off = !admin && id !== 'baseten';
    return `<button type="button" data-llm-src="${id}" class="${src === id ? 'active' : ''}" aria-pressed="${src === id}"${off ? ' disabled title="Only in the viewer opened at localhost"' : ''}>${label}</button>`;
  };
  const names = llmState.names.map(n => `<option value="${esc(n)}">`).join('');
  return `
    <div class="seg llm-src" role="group" aria-label="Where the model runs">${LLM_SOURCES.map(srcBtn).join('')}</div>
    <p class="llm-src-help">${esc(LLM_SOURCES.find(x => x[0] === src)[2])}. It is saved only after it answers one real request, and is then offered in every call picker.</p>
    <div class="form-grid">
      ${src === 'baseten' ? `<div class="field wide"><label for="lmBtId">Baseten model ID</label>
        <div class="llm-find"><input id="lmBtId" value="${esc(llmBasetenId(f.base_url) || '')}" placeholder="w522e0pw — or paste the model's URL" spellcheck="false" autocomplete="off">
          <button class="navbtn" type="button" id="lmFind">Find models</button></div>
        <span class="help">From the Baseten dashboard (model-<b>xxxxxxxx</b>.api.baseten.co). The key is the platform's ${esc(d.baseten_key_env || 'BASETEN_API_KEY')}.</span></div>`
      : `<div class="field wide"><label for="lmUrl">Base URL</label>
        <div class="llm-find"><input id="lmUrl" value="${v('base_url')}" placeholder="${src === 'local' ? 'http://127.0.0.1:8000/v1' : 'https://…/v1 (empty: the shared Azure endpoint)'}" spellcheck="false" autocomplete="off">
          <button class="navbtn" type="button" id="lmFind">Find models</button></div>
        <span class="help">${src === 'local' ? 'As the platform reaches it (same host). vLLM / SGLang: http://127.0.0.1:8000/v1 · llama.cpp: :8080/v1 · Ollama: :11434/v1 · LM Studio: :1234/v1' : 'The OpenAI-compatible base URL, ending before /chat/completions.'}</span></div>`}
      <div class="field"><label for="lmName">Model name sent</label><input id="lmName" list="lmNames" value="${v('model_name')}" placeholder="${src === 'custom' ? 'empty: the key' : 'Find models fills this'}" spellcheck="false" autocomplete="off"><datalist id="lmNames">${names}</datalist></div>
      <div class="field"><label for="lmKey">Model key</label><input id="lmKey" value="${v('key')}" placeholder="${src === 'baseten' ? 'baseten-<id>' : src === 'local' ? 'local-qwen3-4b' : 'my-model'}" spellcheck="false" autocomplete="off"><span class="help">The name the call pickers show; not one from application.properties.</span></div>
      <details class="llm-adv"${src === 'custom' ? ' open' : ''}><summary>Request settings</summary>
        <div class="form-grid">
          <div class="field"><label for="lmProv">Provider type</label><select id="lmProv">${['', 'openai_compatible', 'azure'].map(p =>
            `<option value="${p}"${(f.provider_type || '') === p ? ' selected' : ''}>${p || '(platform default)'}</option>`).join('')}</select></div>
          <div class="field"><label for="lmKeyEnv">API key variable</label><input id="lmKeyEnv" value="${v('api_key_env')}" placeholder="${src === 'local' ? 'empty: the platform sends its shared key' : 'BASETEN_API_KEY'}" spellcheck="false"><span class="help">Name of an env var / .env entry of ai-agent-system. The key itself never leaves the platform.</span></div>
          <div class="field"><label for="lmTimeout">Timeout (s)</label><input id="lmTimeout" type="number" min="1" value="${v('timeout_seconds')}"></div>
          <div class="field"><label for="lmMax">Max completion tokens</label><input id="lmMax" type="number" min="1" value="${v('max_completion_tokens')}"></div>
          <div class="field"><label for="lmTemp">Temperature</label><input id="lmTemp" type="number" step="0.05" min="0" max="2" value="${v('temperature')}"></div>
          <div class="field"><label for="lmEffort">Reasoning effort</label><select id="lmEffort">${LLM_EFFORTS.map(e =>
            `<option value="${e}"${(f.reasoning_effort || '') === e ? ' selected' : ''}>${e || '(none)'}</option>`).join('')}</select></div>
          <div class="field"><label>Options</label>
            <label class="check"><input type="checkbox" id="lmFold"${f.fold_system_messages ? ' checked' : ''}> fold system messages (Qwen-style chat templates take one)</label>
            <label class="check"><input type="checkbox" id="lmNoTemp"${f.ignore_temperature ? ' checked' : ''}> don't send temperature</label>
            <label class="check"><input type="checkbox" id="lmNoThink"${f.disable_thinking_mode ? ' checked' : ''}> disable thinking mode (Qwen3)</label></div>
          <div class="field wide"><label for="lmExtra">Extra request body (JSON object)</label><textarea id="lmExtra" rows="3" style="min-height:60px" spellcheck="false" placeholder='{"chat_template_kwargs": {"enable_thinking": false}}'>${v('extra_body')}</textarea></div>
        </div></details>
    </div>
    <div class="actions-row"><button class="btn primary" type="button" id="lmSave">Check and save</button>
      <button class="navbtn" type="button" id="lmTest">Check only</button>
      <button class="navbtn" type="button" id="lmClear">Clear form</button>
      <span class="llm-result" id="lmStatus" aria-live="polite"></span></div>`;
}

function llmFormValue() {
  const el = id => document.getElementById(id);
  const val = id => (el(id)?.value || '').trim();
  const num = id => val(id) === '' ? null : Number(val(id));
  const chk = id => !!el(id)?.checked;
  const btId = el('lmBtId') ? llmBasetenId(val('lmBtId')) : '';
  return {
    key: val('lmKey'), btId,
    body: {
      model_name: val('lmName') || null, base_url: el('lmBtId') ? (btId ? llmBasetenUrl(btId) : null) : (val('lmUrl') || null),
      provider_type: val('lmProv') || null,
      api_key_env: val('lmKeyEnv') || null, timeout_seconds: num('lmTimeout'), max_completion_tokens: num('lmMax'),
      temperature: num('lmTemp'), reasoning_effort: val('lmEffort') || null, fold_system_messages: chk('lmFold'),
      ignore_temperature: chk('lmNoTemp'), disable_thinking_mode: chk('lmNoThink'), extra_body: val('lmExtra') || null,
    },
  };
}

/* The source a saved model belongs to, for its Edit / Copy form. */
function llmSourceOf(m) {
  if (llmIsBaseten(m)) return 'baseten';
  try { if (m.base_url && ['localhost', '127.0.0.1', '[::1]'].includes(new URL(m.base_url).hostname)) return 'local'; } catch (_) { /* not a URL */ }
  return 'custom';
}

/* A key for a new model from what the form says, when none was typed. */
function llmSuggestKey(src, btId, name) {
  const short = (name || '').split('/').pop().toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '');
  return src === 'baseten' ? (btId ? `baseten-${btId}` : '') : short ? `local-${short}` : '';
}

function llmRunningHTML(d) {
  const n = d.jobs.filter(j => jobRunning(j)).length;
  return n ? `<div class="notice warn llm-notice">${n} talk-bench test${n === 1 ? ' is' : 's are'} running on this platform. A model change applies to its next LLM calls, so its scenarios would mix two setups.</div>` : '';
}

function llmPanel(id, html) {
  return `<div role="tabpanel" id="llm-panel-${id}" aria-labelledby="llm-tab-${id}"${llmState.tab === id ? '' : ' hidden'}>${html}</div>`;
}

function llmPageHTML(d) {
  const o = d.overview;
  const nSet = o.calls.filter(c => c.runtime_model).length, nUsed = o.calls.filter(c => c.count).length;
  const filterBtn = (id, label, n) => `<button type="button" data-llm-filter="${id}" class="${llmState.filter === id ? 'active' : ''}" aria-pressed="${llmState.filter === id}">${label}${n != null ? `<span class="seg-n">${n}</span>` : ''}</button>`;
  return `<div id="llmPage">
    <div class="page-head"><h2>LLM calls</h2>
      <div class="llm-sub">Choose which model each LLM call of the local AI Agent Platform uses. A change applies to the call's next request, with no restart, and stays across platform restarts.</div></div>
    <div class="chips llm-kpis" id="llmKpis">${llmKpisHTML(d)}</div>
    ${d.local === false ? `<div class="notice llm-notice">${ICONS.lock}<span>You can pick a model for any call and add a Baseten model here. A model on any other endpoint (a local server, …) and removing models are only possible in the viewer opened at localhost.</span></div>` : ''}
    ${o.ai_platform ? '<div class="notice warn llm-notice">The platform sends LLM calls through the AI Platform: per-call models are ignored until it calls OpenAI directly.</div>' : ''}
    <div id="llmRunning">${llmRunningHTML(d)}</div>
    <div class="seg llm-tabs" role="tablist" aria-label="LLM calls sections" id="llmTabs">${llmTabsHTML(d)}</div>

    ${llmPanel('calls', `
      <div class="llm-toolbar">
        <div class="search-wrap">${ICONS.search}<input type="search" id="llmQ" placeholder="Filter calls" aria-label="Filter calls by name, description or model" value="${esc(llmState.q)}" autocomplete="off"></div>
        <div class="seg" role="group" aria-label="Show calls" id="llmFilter">${filterBtn('all', 'All', o.calls.length)}${filterBtn('set', 'Custom', nSet)}${filterBtn('used', 'Called', nUsed)}</div>
        <span class="llm-status" id="llmCallStatus" role="status" aria-live="polite"></span>
      </div>
      <div id="llmMods">${llmModulesHTML(d)}</div>`)}

    ${llmPanel('models', `
      <div class="llm-models-bar"><span>Every model is checked with one real request, the way the platform sends it (tool included); only those that answer show in the call pickers. Checks repeat every 12 h, or when a model changes.</span>
        <button class="navbtn" type="button" id="llmRecheckAll">Check all again</button></div>
      <div id="llmModels">${llmModelsHTML(d)}</div>
      <div class="card" id="llmFormCard"><h3 class="step-h"><span class="step-n">+</span><span id="llmFormTitle">Add a model</span></h3><div id="llmForm">${llmFormHTML(d)}</div></div>`)}

    ${llmPanel('recent', `<div class="card table-card">
      <div class="list-meta"><span class="count">Recent calls</span><span class="hint">newest first, refreshed every 4 s</span>
        ${d.local === false ? '' : '<button class="navbtn" type="button" id="llmClearRecent">Clear</button>'}</div>
      <div class="table-wrap"><table style="min-width:820px"><thead><tr><th>At (Beijing)</th><th>Call</th><th>Model</th><th class="llm-num">Took</th><th>Result</th><th>Interaction</th></tr></thead>
        <tbody id="llmRecentRows">${llmRecentRowsHTML(d)}</tbody></table></div>
      <div class="empty" id="llmRecentEmpty"${o.recent.length ? ' hidden' : ''}>No LLM call since the platform started (or the last clear).</div></div>`)}

    ${llmPanel('tests', `<div class="card">
      <div class="actions-row" style="margin:0 0 12px;justify-content:space-between;align-items:center">
        <p class="muted" style="font-size:12.5px;margin:0;max-width:640px">Tests of the local platform, with the call models each one started on. “Run again…” opens Run test with that run's agent.yaml and scenarios on the current call models.</p>
        <a class="btn primary" href="#/test">${ICONS.play} New test…</a></div>
      <div class="table-wrap jobs-wrap"><table style="min-width:900px"><thead><tr><th>Status</th><th>Agent / domain</th><th>Started (Beijing)</th><th>Result</th><th>LLM setup</th><th></th></tr></thead>
        <tbody id="llmJobRows">${llmJobsRowsHTML(d)}</tbody></table></div>
      <div class="empty" id="llmJobEmpty"${d.jobs.length ? ' hidden' : ''}>No test of the local platform yet.</div></div>`)}

    ${llmPanel('history', `<div class="card" id="llmHistory">${llmHistoryHTML(d)}</div>`)}
  </div>`;
}

function llmRefreshParts(d) {
  const set = (id, html) => { const el = document.getElementById(id); if (el && el._html !== html) { el.innerHTML = html; el._html = html; } };
  // never rebuild a picker the user is using, nor the cards while a module-wide change is being applied
  const busy = llmState.busy || document.activeElement?.matches?.('#llmMods select');
  if (!busy) set('llmMods', llmModulesHTML(d));
  set('llmKpis', llmKpisHTML(d));
  set('llmModels', llmModelsHTML(d));
  set('llmJobRows', llmJobsRowsHTML(d));
  set('llmRecentRows', llmRecentRowsHTML(d));
  set('llmHistory', llmHistoryHTML(d));
  set('llmRunning', llmRunningHTML(d));
  const o = d.overview;
  for (const [id, n] of [['models', o.models.filter(llmOk).length], ['recent', o.recent.length], ['tests', d.jobs.length]]) {
    const el = document.querySelector(`#llm-tab-${id} .seg-n`); if (el) el.textContent = n;
  }
  for (const [id, n] of [['all', o.calls.length], ['set', o.calls.filter(c => c.runtime_model).length], ['used', o.calls.filter(c => c.count).length]]) {
    const el = document.querySelector(`[data-llm-filter="${id}"] .seg-n`); if (el) el.textContent = n;
  }
  const je = document.getElementById('llmJobEmpty'); if (je) je.hidden = d.jobs.length > 0;
  const re = document.getElementById('llmRecentEmpty'); if (re) re.hidden = o.recent.length > 0;
}

async function llmReload(seq) {
  const d = await llmApi('GET', '/api/llm-calls?recent=100');
  if (seq !== routeSeq) return null;
  llmState.data = d;
  llmRefreshParts(d);
  return d;
}

function llmShowTab(id) {
  llmState.tab = id;
  for (const b of document.querySelectorAll('[data-llm-tab]')) {
    const on = b.dataset.llmTab === id;
    b.classList.toggle('active', on); b.setAttribute('aria-selected', on);
  }
  for (const [t] of LLM_TABS) { const p = document.getElementById('llm-panel-' + t); if (p) p.hidden = t !== id; }
  history.replaceState(null, '', id === 'calls' ? '#/llm' : `#/llm?tab=${id}`);
}

function llmFillForm(entry, title, source) {
  llmState.source = source || (entry ? llmSourceOf(entry) : (llmState.data.local === false ? 'baseten' : llmState.source));
  llmState.editing = entry || { ...LLM_SOURCE_DEFAULTS[llmState.source] };
  llmState.names = [];
  llmShowTab('models');
  document.getElementById('llmForm').innerHTML = llmFormHTML(llmState.data);
  document.getElementById('llmFormTitle').textContent = title;
  document.getElementById('llmFormCard').scrollIntoView({ behavior: smoothScroll(), block: 'start' });
  document.getElementById('lmKey')?.focus({ preventScroll: true });
}

function llmStatus(msg, kind) {
  const el = document.getElementById('llmCallStatus');
  if (!el) return;
  el.textContent = msg; el.className = 'llm-status' + (kind ? ' ' + kind : '');
}

async function renderLlmCalls() {
  const seq = routeSeq;
  let d;
  try {
    d = await llmApi('GET', '/api/llm-calls?recent=100');
  } catch (e) {
    if (seq !== routeSeq) return;
    setView(`<div class="page-head"><h2>LLM calls</h2></div><div class="card"><b>Can't load the LLM calls:</b> ${esc(e.message)}</div>`);
    return;
  }
  if (seq !== routeSeq) return;
  const tab = new URLSearchParams(location.hash.split('?')[1] || '').get('tab');
  llmState.tab = LLM_TABS.some(([t]) => t === tab) ? tab : 'calls';
  llmState.data = d;
  llmState.source = 'baseten';
  llmState.editing = { ...LLM_SOURCE_DEFAULTS.baseten };
  llmState.names = [];
  setView(llmPageHTML(d));
  const page = document.getElementById('llmPage');
  const setResult = (msg, kind) => { const el = document.getElementById('lmStatus'); if (el) { el.textContent = msg; el.className = 'llm-result' + (kind ? ' ' + kind : ''); } };

  const setCall = async (call, model) => llmApi('PUT', `/api/llm-calls/calls/${encodeURIComponent(call)}`, { model });

  page.addEventListener('input', ev => {
    if (ev.target.id !== 'llmQ') return;
    llmState.q = ev.target.value;
    const el = document.getElementById('llmMods');
    el.innerHTML = el._html = llmModulesHTML(llmState.data);
  });

  page.addEventListener('change', async ev => {
    const sel = ev.target.closest('select[data-llm-call], select[data-llm-group]');
    if (!sel) return;
    if (sel.dataset.llmCall) {
      const call = sel.dataset.llmCall, model = sel.value || null, name = llmShort(call);
      sel.disabled = true;
      llmStatus(`Setting ${name}…`);
      try {
        await setCall(call, model);
        llmStatus(`${name} → ${model || 'its default'}. Applies to its next call.`, 'ok');
        sel.blur();
        await llmReload(seq);
        document.querySelector(`select[data-llm-call="${CSS.escape(call)}"]`)?.classList.add('saved');
      } catch (e) {
        llmStatus('⚠ ' + e.message, 'bad');
        sel.disabled = false;
      }
      return;
    }
    // a whole module: every call in it to one model, or back to defaults
    const g = sel.dataset.llmGroup, model = sel.value === '__reset' ? null : sel.value;
    const label = (LLM_GROUPS.find(x => x[0] === g) || [g, g])[1];
    const calls = llmState.data.overview.calls.filter(c => c.group === g && (c.runtime_model || null) !== model);
    sel.blur();
    if (!calls.length) { llmStatus(`${label}: every call already uses ${model || 'its default'}.`); sel.value = ''; return; }
    llmState.busy = true;
    sel.disabled = true;
    let done = 0;
    try {
      for (const c of calls) { llmStatus(`${label}: ${++done} of ${calls.length}…`); await setCall(c.prompt_name, model); }
      llmStatus(`${label}: ${calls.length} call${calls.length === 1 ? '' : 's'} → ${model || 'their defaults'}.`, 'ok');
    } catch (e) {
      llmStatus(`⚠ ${label}: stopped after ${done - 1} of ${calls.length}: ${e.message}`, 'bad');
    } finally {
      llmState.busy = false;
      await llmReload(seq).catch(() => {});
    }
  });

  page.addEventListener('click', async ev => {
    const t = ev.target.closest('button');
    if (!t) return;
    const models = llmState.data.overview.models;
    if (t.dataset.llmTab) {
      llmShowTab(t.dataset.llmTab);
    } else if (t.dataset.llmFilter) {
      llmState.filter = t.dataset.llmFilter;
      for (const b of document.querySelectorAll('[data-llm-filter]')) {
        const on = b === t; b.classList.toggle('active', on); b.setAttribute('aria-pressed', on);
      }
      const el = document.getElementById('llmMods');
      el.innerHTML = el._html = llmModulesHTML(llmState.data);
    } else if (t.dataset.llmReset) {
      const call = t.dataset.llmReset, name = llmShort(call);
      t.disabled = true;
      try {
        await setCall(call, null);
        llmStatus(`${name} → its default. Applies to its next call.`, 'ok');
        await llmReload(seq);
      } catch (e) { llmStatus('⚠ ' + e.message, 'bad'); t.disabled = false; }
    } else if (t.dataset.llmEdit || t.dataset.llmCopy) {
      const m = models.find(x => x.key === (t.dataset.llmEdit || t.dataset.llmCopy));
      if (!m) return;
      llmFillForm({ ...m, key: t.dataset.llmEdit ? m.key : m.key + '-copy' }, t.dataset.llmEdit ? `Edit ${m.key}` : `Add a model (copy of ${m.key})`);
    } else if (t.dataset.llmDel) {
      if (!confirm(`Remove runtime model ${t.dataset.llmDel}?`)) return;
      try {
        await llmApi('DELETE', `/api/llm-calls/models/${encodeURIComponent(t.dataset.llmDel)}`);
        await llmReload(seq);
      } catch (e) { alert(e.message); }
    } else if (t.dataset.llmRecheck || t.id === 'llmRecheckAll') {
      t.disabled = true;
      try {
        await llmApi('POST', '/api/llm-calls/check', t.dataset.llmRecheck ? { key: t.dataset.llmRecheck } : {});
        await llmReload(seq);
      } catch (e) { alert(e.message); t.disabled = false; }
    } else if (t.dataset.llmSrc) {
      // keep what was typed that still makes sense; take the new source's settings for the rest
      const cur = llmFormValue();
      llmFillForm({ ...LLM_SOURCE_DEFAULTS[t.dataset.llmSrc], key: cur.key, model_name: cur.body.model_name }, document.getElementById('llmFormTitle').textContent, t.dataset.llmSrc);
    } else if (t.id === 'lmClear') {
      llmFillForm(null, 'Add a model');
    } else if (t.id === 'lmFind') {
      const { btId, body } = llmFormValue();
      if (document.getElementById('lmBtId') && !btId) { setResult('⚠ enter the Baseten model ID first', 'bad'); return; }
      if (!body.base_url) { setResult('⚠ enter the base URL first', 'bad'); return; }
      t.disabled = true;
      setResult('asking the endpoint for its models…');
      try {
        const r = await llmApi('POST', '/api/llm-calls/models/discover', btId ? { baseten_id: btId } : body);
        llmState.names = r.models;
        document.getElementById('lmNames').innerHTML = r.models.map(n => `<option value="${esc(n)}">`).join('');
        const name = document.getElementById('lmName');
        if (!name.value && r.models.length) name.value = r.models[0];
        const key = document.getElementById('lmKey');
        if (!key.value) key.value = llmSuggestKey(llmState.source, btId, name.value);
        setResult(r.models.length ? `serves ${r.models.join(', ')}` : 'the endpoint lists no model; type the name it expects', r.models.length ? 'ok' : '');
      } catch (e) { setResult('⚠ ' + e.message, 'bad'); }
      finally { t.disabled = false; }
    } else if (t.id === 'lmSave' || t.id === 'lmTest') {
      const { key: typed, btId, body } = llmFormValue();
      const key = typed || llmSuggestKey(llmState.source, btId, body.model_name);
      if (!body.base_url && llmState.source !== 'custom') { setResult(`⚠ ${btId === '' && document.getElementById('lmBtId') ? 'the Baseten model ID' : 'the base URL'} is required`, 'bad'); return; }
      if (!key) { setResult('⚠ a model key is required', 'bad'); return; }
      if (body.extra_body) {
        try { const x = JSON.parse(body.extra_body); if (!x || typeof x !== 'object' || Array.isArray(x)) throw new Error(); }
        catch (_) { setResult('⚠ extra request body must be a JSON object', 'bad'); return; }
      }
      document.getElementById('lmKey').value = key;
      const btns = ['lmSave', 'lmTest'].map(id => document.getElementById(id));
      btns.forEach(b => { b.disabled = true; });
      setResult(`sending ${key} one request…`);
      try {
        if (t.id === 'lmTest') {
          const r = await llmApi('POST', '/api/llm-calls/models/test', { key, ...body });
          setResult(r.ok ? `✓ ${key} answered in ${llmMs(r.ms)}${r.tool_call ? ' with a tool call' : ' in text (no tool call)'}${r.answered_by ? ` · model ${r.answered_by}` : ''}`
            : `✗ ${r.error}`, r.ok ? 'ok' : 'bad');
        } else {
          const r = await llmApi('PUT', `/api/llm-calls/models/${encodeURIComponent(key)}`, body);
          await llmReload(seq);
          llmFillForm(null, 'Add a model');
          setResult(`✓ saved ${key} (answered in ${llmMs(r.check.ms)}) — pick it for a call under Call models`, 'ok');
        }
      } catch (e) {
        setResult('⚠ ' + e.message, 'bad');
      } finally { btns.forEach(b => { if (b) b.disabled = false; }); }
    } else if (t.id === 'llmClearRecent') {
      try { await llmApi('DELETE', '/api/llm-calls/recent'); await llmReload(seq); } catch (e) { alert(e.message); }
    }
  });

  clearInterval(testPollTimer);
  testPollTimer = setInterval(() => {  // route() clears it when the page is left
    if (seq !== routeSeq || document.hidden) return;
    llmReload(seq).catch(() => {});
  }, 4000);
}
