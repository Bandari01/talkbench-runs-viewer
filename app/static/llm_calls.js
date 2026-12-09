/* LLM calls page (#/llm): every LLM call of the local AI Agent Platform, the model each one goes to,
   runtime models, recent calls, and the talk-bench tests of the local platform with the LLM setup
   they ran on. Backend: app/llm_calls.py → the platform's dev API /dev/llm-calls.
   Loaded before index.html's main script; it uses that script's globals (esc, setView, ICONS,
   routeSeq, testPollTimer, fmtWhen, fmtElapsed, jobStatusHTML, jobResultHTML) only at call time. */

const LLM_GROUPS = [
  ['agent', 'Agent turns'], ['voice', 'Voice'], ['context', 'Context & summaries'],
  ['overwatch', 'Overwatch'], ['design', 'Agent builder'], ['simulator', 'Simulator'], ['other', 'Other (seen at runtime)'],
];
const LLM_EFFORTS = ['', 'minimal', 'low', 'medium', 'high'];
const llmState = { data: null, editing: null, status: '' };

(function llmStyles() {
  const css = `
  .llm-sel { padding: 4px 8px; border: 1px solid var(--border); border-radius: 7px; background: var(--surface); color: var(--fg); font: inherit; font-size: 12.5px; max-width: 260px; }
  .llm-sel.changed { border-color: var(--focus); box-shadow: 0 0 0 3px var(--ring); }
  .llm-grp td { background: var(--surface-2); font-size: 11.5px; font-weight: 600; letter-spacing: .02em; color: var(--muted); text-transform: uppercase; padding-top: 6px; padding-bottom: 6px; }
  .llm-num { text-align: right; font-variant-numeric: tabular-nums; }
  .llm-desc { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .llm-opts { font-size: 11.5px; color: var(--muted); line-height: 1.5; }
  .llm-setup { font-size: 11.5px; line-height: 1.5; max-width: 340px; white-space: normal; }
  .llm-err { color: var(--fail); font-size: 11.5px; max-width: 360px; white-space: normal; }
  #llmPage table td, #llmPage table th { vertical-align: top; }
  #llmPage .table-wrap { overflow-x: auto; }
  .llm-head-facts { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12.5px; color: var(--muted); margin-top: 6px; }`;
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
const llmMs = ms => ms >= 10000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms) + ' ms';

function llmModelLabel(m) {
  const where = m.base_url ? (m.provider_type || 'own endpoint') : 'shared Azure';
  return `${m.key}${m.runtime ? ' ★' : ''} — ${where}`;
}

function llmCallSelectHTML(c, d) {
  const follow = c.config_model ? `config: ${c.config_model}` : `default: ${d.overview.default_model}`;
  const opts = [`<option value="">${esc(follow)}</option>`]
    .concat(d.overview.models.map(m => `<option value="${esc(m.key)}"${c.runtime_model === m.key ? ' selected' : ''}>${esc(llmModelLabel(m))}</option>`));
  return `<select class="llm-sel" data-llm-call="${esc(c.prompt_name)}" aria-label="Model of ${esc(c.prompt_name)}"${d.calls_editable === false ? ' disabled' : ''}>${opts.join('')}</select>`;
}

function llmSourceBadge(c) {
  if (c.source === 'runtime') return '<span class="badge warn" title="Chosen on this page; kept across restarts in the runtime file">page</span>';
  if (c.source === 'config') return '<span class="badge na" title="llm.call-models / LLM_CALL_MODELS">config</span>';
  return '<span class="badge na" title="The session\'s model profile, else azure.openai.llm.deployment.name">default</span>';
}

function llmCallsRowsHTML(d) {
  const byGroup = {};
  for (const c of d.overview.calls) (byGroup[c.group] ||= []).push(c);
  return LLM_GROUPS.filter(([g]) => byGroup[g]).map(([g, label]) => `<tr class="llm-grp"><td colspan="7">${esc(label)}</td></tr>` +
    byGroup[g].map(c => `<tr>
      <td><span class="mono">${esc(c.prompt_name)}</span>${c.description ? `<div class="llm-desc">${esc(c.description)}</div>` : ''}</td>
      <td class="nowrap">${llmCallSelectHTML(c, d)}</td>
      <td class="nowrap">${llmSourceBadge(c)}</td>
      <td class="llm-num">${c.count || '<span class="muted">0</span>'}</td>
      <td class="llm-num">${c.errors ? `<span class="badge fail">${c.errors}</span>` : '<span class="muted">0</span>'}</td>
      <td class="llm-num">${c.count ? llmMs(c.avg_ms) : '—'}</td>
      <td class="nowrap"><span class="mono muted">${esc(llmWhen(c.last_at))}</span>${c.last_model ? `<div class="subscore">${esc(c.last_model)}</div>` : ''}${
        c.last_error ? `<div class="llm-err" title="${esc(c.last_error)}">${esc(c.last_error.slice(0, 90))}</div>` : ''}</td>
    </tr>`).join('')).join('');
}

function llmModelOptsHTML(m) {
  const o = [];
  if (m.model_name) o.push(`sends model <span class="mono">${esc(m.model_name)}</span>`);
  if (m.fold_system_messages) o.push('folds system messages');
  if (m.extra_body) o.push(`extra body <span class="mono">${esc(m.extra_body)}</span>`);
  if (m.timeout_seconds) o.push(`timeout ${m.timeout_seconds} s`);
  if (m.max_completion_tokens) o.push(`max tokens ${m.max_completion_tokens}`);
  if (m.temperature != null) o.push(`temperature ${m.temperature}`);
  if (m.ignore_temperature) o.push('no temperature');
  if (m.reasoning_effort) o.push(`reasoning ${esc(m.reasoning_effort)}`);
  if (m.disable_thinking_mode) o.push('thinking off');
  return o.join(' · ') || '<span class="muted">defaults</span>';
}

function llmModelsRowsHTML(d) {
  const lock = d.local === false ? ' disabled' : '';
  return d.overview.models.map(m => `<tr>
    <td><b class="mono">${esc(m.key)}</b><div class="subscore">${m.runtime ? 'added on this page' : 'application.properties'}${m.key === d.overview.default_model ? ' · default' : ''}</div></td>
    <td>${m.base_url ? `<span class="mono">${esc(m.base_url)}</span><div class="subscore">${esc(m.provider_type || 'azure')} · ${m.via_proxy
      ? `<span title="Sent through the LLM proxy (${esc(d.proxy || '')}), so its calls show in each trial's LLM calls">recorded</span>`
      : `<span class="badge warn" title="Goes to this endpoint directly, past the LLM proxy: its calls are missing from the trials' LLM calls. Edit → Save model while the proxy runs.">not recorded</span>`}</div>` : '<span class="muted">shared Azure endpoint</span>'}</td>
    <td class="nowrap mono">${esc(m.api_key)}</td>
    <td class="llm-opts">${llmModelOptsHTML(m)}</td>
    <td class="llm-opts">${m.used_by.length ? m.used_by.map(esc).join('<br>') : '—'}</td>
    <td class="nowrap"><div class="job-actions">${m.runtime
      ? `<button class="navbtn" type="button" data-llm-edit="${esc(m.key)}"${lock}>Edit</button><button class="navbtn danger" type="button" data-llm-del="${esc(m.key)}"${lock}>Remove</button>`
      : `<button class="navbtn" type="button" data-llm-copy="${esc(m.key)}"${lock} title="Start a runtime model from these settings">Copy…</button>`}</div></td>
  </tr>`).join('');
}

function llmSetupHTML(s) {
  if (!s) return '<span class="muted">before this page tracked changes</span>';
  const calls = Object.entries(s.calls || {});
  const head = `default <span class="mono">${esc(s.default_model || '?')}</span>`;
  if (!calls.length) return `${head}<div class="muted">every call on the default / session model</div>`;
  return `${head}<div>${calls.map(([k, v]) => `<span class="mono">${esc(k.replace(/^ai_agent_|_prompt$/g, ''))}</span> → <span class="mono">${esc(v.model)}</span>`).join('<br>')}</div>`;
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
      ${j.run_path && j.in_archive !== false ? `<a class="navbtn" href="#/test?from=${encodeURIComponent(j.run_path)}" title="Load this run's agent.yaml and scenarios into Run test; it runs on the models set above">Run again…</a>` : ''}
      <a class="navbtn" href="#/test?job=${encodeURIComponent(j.id)}">Log</a></div></td>
  </tr>`).join('');
}

function llmRecentRowsHTML(d) {
  return d.overview.recent.map(r => `<tr>
    <td class="nowrap mono muted">${esc(llmWhen(r.at))}</td>
    <td class="mono">${esc(r.prompt_name)}</td>
    <td class="nowrap"><span class="mono">${esc(r.model)}</span><div class="subscore">${esc(r.source)}</div></td>
    <td class="llm-num">${llmMs(r.millis)}</td>
    <td>${r.ok ? '<span class="badge pass">ok</span>' : `<span class="badge fail">error</span><div class="llm-err">${esc((r.error || '').slice(0, 160))}</div>`}</td>
    <td class="nowrap mono muted" title="${esc(r.session_id || '')}">${esc(r.interaction_id || (r.session_id || '').slice(0, 8))}</td>
  </tr>`).join('');
}

function llmHistoryHTML(d) {
  if (!d.history.length) return '<div class="empty">No change made on this page yet.</div>';
  const what = e => e.action === 'call' ? `<span class="mono">${esc(e.target)}</span> → ${e.value ? `<span class="mono">${esc(e.value)}</span>` : 'back to config / default'}`
    : e.action === 'model' ? `model <span class="mono">${esc(e.target)}</span> saved`
    : e.action === 'model_removed' ? `model <span class="mono">${esc(e.target)}</span> removed` : esc(e.action);
  return `<div class="table-wrap"><table><tbody>${d.history.map(e =>
    `<tr><td class="nowrap mono muted">${esc(fmtWhen(e.at))}</td><td>${what(e)}</td></tr>`).join('')}</tbody></table></div>`;
}

function llmFormHTML(d) {
  const f = llmState.editing || {};
  const lock = d.local === false ? ' disabled' : '';
  const v = k => esc(f[k] ?? '');
  return `
    <div class="form-grid">
      <div class="field"><label for="lmKey">Model key</label><input id="lmKey" value="${v('key')}" placeholder="baseten-qwen" spellcheck="false"><span class="help">The name the calls table offers; not one from application.properties.</span></div>
      <div class="field"><label for="lmName">Model name sent</label><input id="lmName" value="${v('model_name')}" placeholder="Qwen/Qwen3-32B (empty: the key)" spellcheck="false"></div>
      <div class="field wide"><label for="lmUrl">Base URL</label><input id="lmUrl" value="${v('base_url')}" placeholder="https://model-xxxx.api.baseten.co/environments/production/sync/v1 (empty: shared Azure endpoint)" spellcheck="false"></div>
      <div class="field"><label for="lmProv">Provider type</label><select id="lmProv">${['', 'openai_compatible', 'azure'].map(p =>
        `<option value="${p}"${(f.provider_type || '') === p ? ' selected' : ''}>${p || '(platform default)'}</option>`).join('')}</select></div>
      <div class="field"><label for="lmKeyEnv">API key variable</label><input id="lmKeyEnv" value="${v('api_key_env')}" placeholder="BASETEN_API_KEY" spellcheck="false"><span class="help">Name of an env var / .env entry of ai-agent-system. The key itself never leaves the platform.</span></div>
      <div class="field"><label for="lmTimeout">Timeout (s)</label><input id="lmTimeout" type="number" min="1" value="${v('timeout_seconds')}"></div>
      <div class="field"><label for="lmMax">Max completion tokens</label><input id="lmMax" type="number" min="1" value="${v('max_completion_tokens')}"></div>
      <div class="field"><label for="lmTemp">Temperature</label><input id="lmTemp" type="number" step="0.05" min="0" max="2" value="${v('temperature')}"></div>
      <div class="field"><label for="lmEffort">Reasoning effort</label><select id="lmEffort">${LLM_EFFORTS.map(e =>
        `<option value="${e}"${(f.reasoning_effort || '') === e ? ' selected' : ''}>${e || '(none)'}</option>`).join('')}</select></div>
      <div class="field"><label>Options</label>
        <label class="check"><input type="checkbox" id="lmFold"${f.fold_system_messages ? ' checked' : ''}> fold system messages (models that take one system message)</label>
        <label class="check"><input type="checkbox" id="lmNoTemp"${f.ignore_temperature ? ' checked' : ''}> don't send temperature</label>
        <label class="check"><input type="checkbox" id="lmNoThink"${f.disable_thinking_mode ? ' checked' : ''}> disable thinking mode</label></div>
      <div class="field wide"><label for="lmExtra">Extra request body (JSON object)</label><textarea id="lmExtra" rows="3" style="min-height:60px" spellcheck="false" placeholder='{"chat_template_kwargs": {"enable_thinking": false}}'>${v('extra_body')}</textarea></div>
    </div>
    <div class="actions-row"><button class="btn primary" type="button" id="lmSave"${lock}>Save model</button>
      <button class="navbtn" type="button" id="lmClear">Clear form</button>
      <span class="muted" style="font-size:12.5px;white-space:pre-wrap" id="lmStatus"></span></div>`;
}

function llmFormValue() {
  const val = id => document.getElementById(id).value.trim();
  const num = id => val(id) === '' ? null : Number(val(id));
  const chk = id => document.getElementById(id).checked;
  return {
    key: val('lmKey'),
    body: {
      model_name: val('lmName') || null, base_url: val('lmUrl') || null, provider_type: val('lmProv') || null,
      api_key_env: val('lmKeyEnv') || null, timeout_seconds: num('lmTimeout'), max_completion_tokens: num('lmMax'),
      temperature: num('lmTemp'), reasoning_effort: val('lmEffort') || null, fold_system_messages: chk('lmFold'),
      ignore_temperature: chk('lmNoTemp'), disable_thinking_mode: chk('lmNoThink'), extra_body: val('lmExtra') || null,
    },
  };
}

function llmPageHTML(d) {
  const o = d.overview;
  const running = d.jobs.filter(j => jobRunning(j));
  const overridden = o.calls.filter(c => c.model).length;
  return `<div id="llmPage">
    <div class="page-head"><h2>LLM calls</h2>
      <div class="muted" style="font-size:13px;margin-top:4px">Every LLM call the local AI Agent Platform makes, keyed by its prompt name. Pick a model per call (it applies to the next call, no restart), add models with their own endpoint, then run talk-bench against the local platform.</div>
      <div class="llm-head-facts"><span>platform <span class="mono">${esc(d.platform)}</span></span><span>provider <span class="mono">${esc(o.model_provider)}</span></span>
        <span>default model <span class="mono">${esc(o.default_model)}</span></span><span>${overridden} of ${o.calls.length} calls on a chosen model</span>
        <span title="Page choices are kept here and applied again when the platform starts">saved in <span class="mono">${esc(o.runtime_file)}</span></span></div></div>
    ${d.local === false ? '<div class="notice" style="margin:0 0 14px">Pick a model for any call below. Adding, editing or removing a model (its endpoint and key) works only in the viewer opened at localhost.</div>' : ''}
    ${o.ai_platform ? '<div class="notice warn" style="margin:0 0 14px">The platform sends LLM calls through the AI Platform: per-call models are ignored until it calls OpenAI directly.</div>' : ''}
    <div id="llmRunning">${running.length ? `<div class="notice warn" style="margin:0 0 14px">${running.length} talk-bench test${running.length === 1 ? ' is' : 's are'} running on this platform — a model change applies to its next LLM calls, so its scenarios would mix two setups.</div>` : ''}</div>
    <div class="card table-card">
      <div class="list-meta"><span class="count">Calls</span><span class="hint" id="llmCallStatus">Totals since the platform started · “page” choices beat application.properties</span></div>
      <div class="table-wrap"><table style="min-width:900px"><thead><tr><th>Call</th><th>Model</th><th>From</th><th class="llm-num">Calls</th><th class="llm-num">Errors</th><th class="llm-num">Avg</th><th>Last</th></tr></thead>
        <tbody id="llmCallRows">${llmCallsRowsHTML(d)}</tbody></table></div>
    </div>
    <div class="card">
      <h3 class="step-h"><span class="step-n">${ICONS.play}</span>Run talk-bench on this setup</h3>
      <p class="muted" style="font-size:12.5px;margin:6px 0 12px">Tests of the local platform (agent configs whose <span class="mono">api_base_url</span> is localhost), with the call models they started on. “Run again…” opens Run test with that run's agent.yaml and scenarios; the test uses the models set above.</p>
      <div class="actions-row" style="margin:0 0 12px"><a class="btn primary" href="#/test">${ICONS.play} New test…</a></div>
      <div class="table-wrap jobs-wrap"><table style="min-width:900px"><thead><tr><th>Status</th><th>Agent / domain</th><th>Started (Beijing)</th><th>Result</th><th>LLM setup</th><th></th></tr></thead>
        <tbody id="llmJobRows">${llmJobsRowsHTML(d)}</tbody></table></div>
      <div class="empty" id="llmJobEmpty"${d.jobs.length ? ' hidden' : ''}>No test of the local platform yet.</div>
    </div>
    <div class="card table-card">
      <div class="list-meta"><span class="count">Models</span><span class="hint">★ added on this page · keys are never shown, only where they come from</span></div>
      <div class="table-wrap"><table style="min-width:900px"><thead><tr><th>Key</th><th>Endpoint</th><th>API key</th><th>Settings</th><th>Chosen for</th><th></th></tr></thead>
        <tbody id="llmModelRows">${llmModelsRowsHTML(d)}</tbody></table></div>
    </div>
    <div class="card" id="llmFormCard">
      <h3 class="step-h"><span class="step-n">+</span><span id="llmFormTitle">Add a model</span></h3>
      <div id="llmForm">${llmFormHTML(d)}</div>
    </div>
    <div class="card table-card">
      <div class="list-meta"><span class="count">Recent calls</span><span class="hint">newest first, refreshed every 4 s</span>
        <button class="navbtn" type="button" id="llmClearRecent"${d.local === false ? ' disabled' : ''}>Clear</button></div>
      <div class="table-wrap"><table style="min-width:900px"><thead><tr><th>At (Beijing)</th><th>Call</th><th>Model</th><th class="llm-num">Took</th><th>Result</th><th>Interaction</th></tr></thead>
        <tbody id="llmRecentRows">${llmRecentRowsHTML(d)}</tbody></table></div>
      <div class="empty" id="llmRecentEmpty"${o.recent.length ? ' hidden' : ''}>No LLM call since the platform started (or the last clear).</div>
    </div>
    <div class="card"><details><summary style="cursor:pointer;font-weight:500">Change history</summary><div id="llmHistory" style="margin-top:10px">${llmHistoryHTML(d)}</div></details></div>
  </div>`;
}

function llmRefreshParts(d) {
  const set = (id, html) => { const el = document.getElementById(id); if (el && el._html !== html) { el.innerHTML = html; el._html = html; } };
  const focused = document.activeElement?.dataset?.llmCall;  // never rebuild a select the user is using
  if (!focused) set('llmCallRows', llmCallsRowsHTML(d));
  set('llmModelRows', llmModelsRowsHTML(d));
  set('llmJobRows', llmJobsRowsHTML(d));
  set('llmRecentRows', llmRecentRowsHTML(d));
  set('llmHistory', llmHistoryHTML(d));
  const running = d.jobs.filter(j => jobRunning(j)).length;
  set('llmRunning', running ? `<div class="notice warn" style="margin:0 0 14px">${running} talk-bench test${running === 1 ? ' is' : 's are'} running on this platform — a model change applies to its next LLM calls, so its scenarios would mix two setups.</div>` : '');
  document.getElementById('llmJobEmpty').hidden = d.jobs.length > 0;
  document.getElementById('llmRecentEmpty').hidden = d.overview.recent.length > 0;
}

async function llmReload(seq) {
  const d = await llmApi('GET', '/api/llm-calls?recent=100');
  if (seq !== routeSeq) return null;
  llmState.data = d;
  llmRefreshParts(d);
  return d;
}

function llmFillForm(entry, title) {
  llmState.editing = entry;
  document.getElementById('llmForm').innerHTML = llmFormHTML(llmState.data);
  document.getElementById('llmFormTitle').textContent = title;
  document.getElementById('llmFormCard').scrollIntoView({ behavior: smoothScroll(), block: 'start' });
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
  llmState.data = d;
  llmState.editing = null;
  setView(llmPageHTML(d));
  const page = document.getElementById('llmPage');
  const note = (id, msg) => { const el = document.getElementById(id); if (el) el.textContent = msg; };

  page.addEventListener('change', async ev => {
    const sel = ev.target.closest('select[data-llm-call]');
    if (!sel) return;
    const call = sel.dataset.llmCall, model = sel.value || null;
    sel.disabled = true;
    note('llmCallStatus', `setting ${call}…`);
    try {
      await llmApi('PUT', `/api/llm-calls/calls/${encodeURIComponent(call)}`, { model });
      note('llmCallStatus', `${call} → ${model || 'config / default'} (applies to its next call)`);
      sel.classList.add('changed');
      sel.blur();
      await llmReload(seq);
    } catch (e) {
      note('llmCallStatus', '⚠ ' + e.message);
      sel.disabled = false;
    }
  });

  page.addEventListener('click', async ev => {
    const t = ev.target.closest('button');
    if (!t) return;
    const models = llmState.data.overview.models;
    if (t.dataset.llmEdit || t.dataset.llmCopy) {
      const m = models.find(x => x.key === (t.dataset.llmEdit || t.dataset.llmCopy));
      if (!m) return;
      llmFillForm({ ...m, key: t.dataset.llmEdit ? m.key : m.key + '-copy' }, t.dataset.llmEdit ? `Edit ${m.key}` : `Add a model (copy of ${m.key})`);
    } else if (t.dataset.llmDel) {
      if (!confirm(`Remove runtime model ${t.dataset.llmDel}?`)) return;
      try {
        await llmApi('DELETE', `/api/llm-calls/models/${encodeURIComponent(t.dataset.llmDel)}`);
        await llmReload(seq);
      } catch (e) { alert(e.message); }
    } else if (t.id === 'lmClear') {
      llmFillForm(null, 'Add a model');
    } else if (t.id === 'lmSave') {
      const { key, body } = llmFormValue();
      if (!key) { note('lmStatus', '⚠ a model key is required'); return; }
      if (body.extra_body) {
        try { if (typeof JSON.parse(body.extra_body) !== 'object' || Array.isArray(JSON.parse(body.extra_body))) throw new Error(); }
        catch (_) { note('lmStatus', '⚠ extra request body must be a JSON object'); return; }
      }
      t.disabled = true;
      note('lmStatus', 'saving…');
      try {
        await llmApi('PUT', `/api/llm-calls/models/${encodeURIComponent(key)}`, body);
        await llmReload(seq);
        llmFillForm(null, 'Add a model');
        note('lmStatus', `saved ${key} — pick it for a call in the table above`);
      } catch (e) {
        note('lmStatus', '⚠ ' + e.message);
      } finally { t.disabled = false; }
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
