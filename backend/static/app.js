const state = {
  token: localStorage.getItem('guardiao_parent_token') || '',
  dashboard: null,
  selectedChildId: Number(localStorage.getItem('guardiao_selected_child') || 0),
  activeTab: 'proofs',
  pollTimer: null,
  isDefaultPin: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showToast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add('hidden'), 3200);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.token) headers['X-Parent-Token'] = state.token;
  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(options.body);
  }
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    logoutLocal();
    throw new Error('Sessão expirada. Faça login novamente.');
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || 'Erro na requisição');
  }
  return data;
}

function logoutLocal() {
  state.token = '';
  localStorage.removeItem('guardiao_parent_token');
  clearInterval(state.pollTimer);
  $('#app-view').classList.add('hidden');
  $('#login-view').classList.remove('hidden');
}

function formatDuration(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m`;
  return `${String(m).padStart(2, '0')}m ${String(sec).padStart(2, '0')}s`;
}

function formatDateTime(iso) {
  if (!iso) return 'nunca';
  try {
    return new Date(iso).toLocaleString('pt-BR', {
      day: '2-digit',
      month: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

function isOnline(lastSeenIso) {
  if (!lastSeenIso) return false;
  return Date.now() - new Date(lastSeenIso).getTime() < 90_000;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function getSelectedChild() {
  if (!state.dashboard || !state.dashboard.children.length) return null;
  let child = state.dashboard.children.find((c) => c.id === state.selectedChildId);
  if (!child) {
    child = state.dashboard.children[0];
    state.selectedChildId = child.id;
    localStorage.setItem('guardiao_selected_child', String(child.id));
  }
  return child;
}

async function refreshDashboard(silent = false) {
  try {
    state.dashboard = await api('/api/parent/dashboard');
    render();
  } catch (err) {
    if (!silent) showToast(err.message);
  }
}

function render() {
  const data = state.dashboard;
  if (!data) return;

  $('#parent-title').textContent = `Guardião Kids — ${data.parent_name}`;
  $('#emergency-pin-show').textContent = data.emergency_pin || '----';
  $('#default-pin-banner').classList.toggle('hidden', !state.isDefaultPin);

  const tabsEl = $('#children-tabs');
  tabsEl.innerHTML = '';

  if (!data.children.length) {
    $('#empty-state').classList.remove('hidden');
    $('#child-dashboard').classList.add('hidden');
    return;
  }

  $('#empty-state').classList.add('hidden');
  $('#child-dashboard').classList.remove('hidden');

  const selected = getSelectedChild();

  data.children.forEach((child) => {
    const btn = document.createElement('button');
    btn.className = `child-chip ${child.id === selected.id ? 'active' : ''}`;
    const online = isOnline(child.last_seen_at);
    const dotClass = child.is_punished ? 'dot-red' : online ? 'dot-green' : 'dot-gray';
    btn.innerHTML = `<span class="dot ${dotClass}"></span>${escapeHtml(child.name)}${child.is_punished ? ' 🔒' : ''}`;
    btn.onclick = () => {
      state.selectedChildId = child.id;
      localStorage.setItem('guardiao_selected_child', String(child.id));
      render();
      syncFilterInputs(child);
    };
    tabsEl.appendChild(btn);
  });

  renderHero(selected);
  renderProofs(selected);
  renderAiSection(selected);
  renderTasks(selected);
  renderLogs(selected);
  if (!document.activeElement || !$('#tab-filters').contains(document.activeElement)) {
    syncFilterInputs(selected);
  }
}

function renderHero(child) {
  const online = isOnline(child.last_seen_at);
  $('#hero-card').classList.toggle('punished', child.is_punished);
  $('#child-name-display').textContent = child.name;

  const badge = $('#online-badge');
  if (child.is_punished) {
    badge.className = 'badge badge-danger';
    badge.textContent = 'DE CASTIGO';
  } else if (online) {
    badge.className = 'badge badge-online';
    badge.textContent = 'Online';
  } else {
    badge.className = 'badge badge-muted';
    badge.textContent = child.is_paired ? 'Offline' : 'Não pareado';
  }

  const metaParts = [];
  if (child.is_paired) {
    metaParts.push(child.device_model || 'Android');
    if (child.battery_level !== null && child.battery_level !== undefined) {
      metaParts.push(`🔋 ${child.battery_level}%`);
    }
    if (child.current_app) {
      metaParts.push(`App: ${child.current_app}`);
    }
    metaParts.push(`Visto: ${formatDateTime(child.last_seen_at)}`);
  } else {
    metaParts.push('Digite o código ao lado no app Guardião instalado no celular do filho.');
  }
  $('#child-meta-line').textContent = metaParts.join(' • ');
  $('#pair-code-display').textContent = child.pair_code;

  const setPill = (el, label, ok) => {
    el.textContent = `${label}: ${ok ? 'ATIVO' : 'INATIVO'}`;
    el.className = `shield-pill ${ok ? 'ok' : 'warn'}`;
  };
  setPill($('#pill-owner'), 'Device Owner', child.is_device_owner);
  setPill($('#pill-access'), 'Acessibilidade (Shorts)', child.accessibility_enabled);
  setPill($('#pill-vpn'), 'Filtro DNS/VPN (+18)', child.vpn_enabled);

  const timer = $('#time-display');
  timer.textContent = formatDuration(child.remaining_seconds);
  timer.classList.toggle('zero', child.remaining_seconds <= 0);

  const punishPanel = $('#punish-panel');
  const punishBtn = $('#btn-toggle-punish');
  const punishText = $('#punish-status-text');
  const reasonInput = $('#punish-reason-input');

  punishPanel.classList.toggle('active', child.is_punished);
  if (child.is_punished) {
    punishText.textContent = `Bloqueio total ativo${child.punishment_reason ? `: "${child.punishment_reason}"` : '.'}`;
    punishBtn.className = 'btn btn-success btn-lg btn-full';
    punishBtn.textContent = '🔓 LIBERAR DO CASTIGO';
    if (document.activeElement !== reasonInput) reasonInput.value = child.punishment_reason || '';
  } else {
    punishText.textContent = child.remaining_seconds > 0
      ? 'Celular liberado enquanto houver tempo restante.'
      : 'Sem saldo de tempo (celular travado até completar tarefas ou ganhar tempo).';
    punishBtn.className = 'btn btn-danger btn-lg btn-full';
    punishBtn.textContent = '🔒 BLOQUEAR TOTAL (CASTIGO)';
  }
}

function renderProofs(child) {
  const allSubs = state.dashboard.submissions.filter((s) => s.child_id === child.id);
  const pendingCount = allSubs.filter((s) => s.status === 'pending').length;

  const badge = $('#pending-badge');
  badge.textContent = String(pendingCount);
  badge.classList.toggle('hidden', pendingCount === 0);

  const container = $('#proofs-list');
  if (!allSubs.length) {
    container.innerHTML = `<div class="card"><p class="meta-line">Nenhuma prova enviada por ${escapeHtml(child.name)} ainda. Quando ele completar uma tarefa e mandar foto, ela aparece aqui.</p></div>`;
    return;
  }

  container.innerHTML = allSubs.map((s) => {
    const statusBadge =
      s.status === 'pending'
        ? '<span class="badge badge-warn">Aguardando aprovação</span>'
        : s.status === 'approved'
        ? `<span class="badge badge-online">Aprovada (+${s.awarded_minutes} min)</span>`
        : '<span class="badge badge-danger">Recusada</span>';

    const photoHtml = s.photo_url
      ? `<img class="proof-photo" src="${s.photo_url}" alt="Foto prova" data-zoom="${s.photo_url}" />`
      : '<p class="hint-text">Sem foto anexada.</p>';

    const reviewArea =
      s.status === 'pending'
        ? `
          <div class="review-controls">
            <input type="number" min="0" max="600" value="${s.requested_minutes}" id="award-min-${s.id}" title="Minutos a dar" />
            <input type="text" placeholder="Mensagem para o filho (opcional)" id="feedback-${s.id}" />
          </div>
          <div class="review-buttons">
            <button class="btn btn-success" data-review="approve" data-id="${s.id}">✅ Aprovar e Dar Tempo</button>
            <button class="btn btn-danger-soft" data-review="reject" data-id="${s.id}">✕ Recusar</button>
          </div>
        `
        : s.parent_feedback
        ? `<p class="hint-text">Seu retorno: "${escapeHtml(s.parent_feedback)}"</p>`
        : '';

    return `
      <div class="proof-item">
        <div class="proof-top">
          <div>
            <strong>${escapeHtml(s.task_title)}</strong>
            <div class="meta-line">Enviada em ${formatDateTime(s.submitted_at)}${s.child_note ? ` • Filho escreveu: "${escapeHtml(s.child_note)}"` : ''}</div>
          </div>
          ${statusBadge}
        </div>
        ${photoHtml}
        ${reviewArea}
      </div>
    `;
  }).join('');
}

function renderAiSection(child) {
  const aiCfg = state.dashboard.ai_settings || {};
  const providerLabels = {
    auto: 'Automático (Gemini → Ollama → OpenAI/Groq → Offline)',
    gemini: 'Google Gemini API',
    ollama: `Ollama Local (${aiCfg.ollama_model || 'llama3.2'})`,
    openai_compat: `OpenAI/Groq (${aiCfg.openai_model || ''})`,
    offline: 'Modo Offline Inteligente',
  };
  const banner = $('#ai-engine-banner');
  if (banner) {
    banner.textContent = `Motor configurado: ${providerLabels[aiCfg.provider] || 'Automático'}${aiCfg.has_gemini_key ? ' • Gemini conectado' : ''}`;
  }

  const attempts = (state.dashboard.quiz_attempts || []).filter((a) => a.child_id === child.id);
  const pendingAi = attempts.filter((a) => a.status === 'pending_review').length;
  const aiBadge = $('#ai-pending-badge');
  if (aiBadge) {
    aiBadge.textContent = String(pendingAi);
    aiBadge.classList.toggle('hidden', pendingAi === 0);
  }

  const attContainer = $('#ai-attempts-list');
  if (!attempts.length) {
    attContainer.innerHTML = `<div class="card"><p class="meta-line">Nenhuma atividade de estudo respondida por ${escapeHtml(child.name)} ainda. Gere uma atividade acima ou teste em <strong>📱 Tela Filho</strong>.</p></div>`;
  } else {
    attContainer.innerHTML = attempts.map((a) => {
      const pct = Math.round(a.accuracy_pct || 0);
      const accClass = pct >= (a.quiz_min_accuracy || 70) ? 'acc-good' : pct >= 50 ? 'acc-mid' : 'acc-low';
      const fillColor = pct >= (a.quiz_min_accuracy || 70) ? '#22c55e' : pct >= 50 ? '#f59e0b' : '#ef4444';
      const statusBadge =
        a.status === 'pending_review'
          ? '<span class="badge badge-warn">Aguardando sua aprovação</span>'
          : a.status === 'approved'
          ? `<span class="badge badge-online">Aprovada (+${a.awarded_minutes} min)</span>`
          : '<span class="badge badge-danger">Devolvida p/ refazer</span>';

      const gradingRows = (a.grading || []).map((g) => `
        <div class="grade-row ${g.is_correct ? 'ok' : 'err'}">
          <div><strong>Q${g.question_id} (${escapeHtml(g.skill_tag || g.type)}):</strong> ${escapeHtml(g.prompt)}</div>
          <div class="meta-line">
            Resposta do filho: <strong>${escapeHtml(g.child_answer)}</strong>
            ${g.is_correct ? ' ✅' : ` ❌ • Correta: <strong>${escapeHtml(g.correct_answer)}</strong>`}
          </div>
          <div class="hint-text" style="margin-top:4px;">${escapeHtml(g.feedback)}</div>
        </div>
      `).join('');

      const reviewBlock = a.status === 'pending_review'
        ? `
          <div class="review-controls">
            <input type="number" min="0" max="600" value="${a.requested_minutes}" id="quiz-award-${a.id}" title="Minutos a liberar" />
            <input type="text" placeholder="Recado para o filho (opcional)" id="quiz-fb-${a.id}" />
          </div>
          <div class="review-buttons">
            <button class="btn btn-success" data-review-quiz="approve" data-id="${a.id}">✅ Aprovar e Liberar Tempo</button>
            <button class="btn btn-danger-soft" data-review-quiz="reject" data-id="${a.id}">🔄 Pedir para Refazer</button>
          </div>
        `
        : a.parent_feedback
        ? `<p class="hint-text">Seu recado: "${escapeHtml(a.parent_feedback)}"</p>`
        : '';

      return `
        <div class="proof-item">
          <div class="proof-top">
            <div>
              <strong>${escapeHtml(a.quiz_title)}</strong>
              <div class="meta-line">${escapeHtml(a.quiz_subject)} • ${escapeHtml(a.quiz_grade)} • Corrigido por IA (${escapeHtml(a.ai_grader_used)}) em ${formatDateTime(a.submitted_at)}</div>
            </div>
            ${statusBadge}
          </div>

          <div class="accuracy-box">
            <div class="accuracy-pct ${accClass}">${pct}%</div>
            <div style="flex:1;">
              <strong>Taxa de acerto: ${a.correct_count} de ${a.total_count} questões corretas</strong>
              <div class="meta-line">Meta orientativa: ${a.quiz_min_accuracy || 70}% • Tempo sugerido: +${a.requested_minutes} min</div>
              <div class="progress-track">
                <div class="progress-fill" style="width:${pct}%; background:${fillColor};"></div>
              </div>
            </div>
          </div>

          <div class="ai-summary-box">🤖 <strong>Análise da IA:</strong> ${escapeHtml(a.ai_summary)}</div>

          <details class="grading-details">
            <summary>📋 Ver correção completa (${a.total_count} questões)</summary>
            ${gradingRows}
          </details>

          ${reviewBlock}
        </div>
      `;
    }).join('');
  }

  const quizzes = (state.dashboard.quizzes || []).filter((q) => q.child_id === child.id);
  const quizContainer = $('#ai-quizzes-list');
  if (!quizzes.length) {
    quizContainer.innerHTML = '<div class="card"><p class="meta-line">Nenhuma atividade criada pela IA ainda. Use o formulário acima para gerar 15 questões de Matemática ou Português!</p></div>';
  } else {
    quizContainer.innerHTML = quizzes.map((q) => {
      const qListHtml = (q.questions || []).map((item) => `
        <div class="grade-row">
          <div><strong>Q${item.id} [${item.type === 'mc' ? 'Múltipla escolha' : 'Aberta'}]:</strong> ${escapeHtml(item.prompt)}</div>
          ${item.options && item.options.length ? `<div class="meta-line">${item.options.map(escapeHtml).join(' | ')}</div>` : ''}
          <div class="hint-text" style="margin-top:4px;color:#86efac;">Gabarito: ${escapeHtml(item.correct_display || item.correct_answer)}</div>
        </div>
      `).join('');

      return `
        <div class="task-item" style="${q.is_active ? '' : 'opacity:0.55;'}">
          <div class="task-item-top">
            <div>
              <strong>${escapeHtml(q.title)}</strong>
              <div class="meta-line">
                ${escapeHtml(q.subject)} • ${escapeHtml(q.grade_level)} • ${q.question_count} questões •
                Motor: ${escapeHtml(q.ai_provider_used)} • ${q.is_active ? 'Ativa' : 'Pausada'}
              </div>
            </div>
            <span class="reward-pill">+${q.reward_minutes} min</span>
          </div>
          <details class="grading-details" style="margin-top:8px;">
            <summary>👁 Ver questões e gabarito</summary>
            ${qListHtml}
          </details>
          <div class="task-actions">
            <button class="btn btn-sm btn-ghost" data-edit-quiz="${q.id}">✏ Editar Tempo / Título</button>
            <button class="btn btn-sm btn-danger-soft" data-delete-quiz="${q.id}">🗑 Excluir</button>
          </div>
        </div>
      `;
    }).join('');
  }
}

function renderTasks(child) {
  const tasks = state.dashboard.tasks.filter((t) => t.child_id === child.id);
  const container = $('#tasks-list');
  if (!tasks.length) {
    container.innerHTML = '<div class="card"><p class="meta-line">Nenhuma tarefa cadastrada para este filho.</p></div>';
    return;
  }

  container.innerHTML = tasks.map((t) => `
    <div class="task-item" style="${t.is_active ? '' : 'opacity:0.55;'}">
      <div class="task-item-top">
        <div>
          <strong>${escapeHtml(t.title)}</strong>
          <div class="meta-line">
            ${t.require_photo ? '📸 Exige foto' : 'Sem foto'} •
            ${t.is_repeatable ? '🔁 Diária/Repetível' : '1x Única'} •
            ${t.is_active ? 'Ativa' : 'Pausada'}
          </div>
        </div>
        <span class="reward-pill">+${t.reward_minutes} min</span>
      </div>
      ${t.description ? `<p class="task-desc">${escapeHtml(t.description)}</p>` : ''}
      <div class="task-actions">
        <button class="btn btn-sm btn-ghost" data-edit-task="${t.id}">✏ Editar Tempo / Tarefa</button>
        <button class="btn btn-sm btn-danger-soft" data-delete-task="${t.id}">🗑 Excluir</button>
      </div>
    </div>
  `).join('');
}

function syncFilterInputs(child) {
  $('#chk-adult').checked = !!child.block_adult_sites;
  $('#chk-yt18').checked = !!child.block_youtube_18;
  $('#chk-shorts').checked = !!child.block_youtube_shorts;
  $('#chk-extra-shorts').checked = !!child.block_short_videos_extra;
  $('#txt-blocked-domains').value = child.custom_blocked_domains || '';
  $('#txt-allowed-packages').value = child.allowed_packages || '';
}

function renderLogs(child) {
  const logs = state.dashboard.logs.filter((l) => l.child_id === child.id);
  const container = $('#logs-list');
  if (!logs.length) {
    container.innerHTML = '<p class="meta-line">Sem registros ainda.</p>';
    return;
  }
  container.innerHTML = logs.map((l) => `
    <div class="log-row">
      <span>${escapeHtml(l.details || l.event_type)}</span>
      <span class="log-time">${formatDateTime(l.created_at)}</span>
    </div>
  `).join('');
}

// -------------------- Event Handlers --------------------

$('#login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('#login-error').classList.add('hidden');
  try {
    const res = await api('/api/parent/login', {
      method: 'POST',
      body: { pin: $('#pin-input').value.trim() },
    });
    state.token = res.token;
    state.isDefaultPin = !!res.is_default_pin;
    localStorage.setItem('guardiao_parent_token', res.token);
    $('#pin-input').value = '';
    enterApp();
  } catch (err) {
    $('#login-error').textContent = err.message;
    $('#login-error').classList.remove('hidden');
  }
});

$('#btn-logout').addEventListener('click', async () => {
  try { await api('/api/parent/logout', { method: 'POST' }); } catch {}
  logoutLocal();
});

// Modais
function openModal(id) { $(id).classList.remove('hidden'); }
function closeAllModals() { $$('.modal').forEach((m) => m.classList.add('hidden')); }

$$('[data-close-modal]').forEach((btn) => btn.addEventListener('click', closeAllModals));
$$('.modal').forEach((m) => {
  m.addEventListener('click', (e) => { if (e.target === m) closeAllModals(); });
});

$('#btn-add-child').addEventListener('click', () => openModal('#modal-child'));
$('#btn-empty-add').addEventListener('click', () => openModal('#modal-child'));

async function openAiSettingsModal() {
  try {
    const cfg = await api('/api/parent/ai/settings');
    $('#cfg-ai-provider').value = cfg.provider || 'auto';
    $('#cfg-gemini-key').value = '';
    $('#cfg-gemini-model').value = cfg.gemini_model || 'gemini-2.5-flash';
    $('#cfg-gemini-status').textContent = cfg.has_gemini_key ? 'Chave salva ✅' : 'Não definida';
    $('#cfg-gemini-status').className = `badge ${cfg.has_gemini_key ? 'badge-online' : 'badge-muted'}`;
    $('#cfg-ollama-url').value = cfg.ollama_url || 'http://127.0.0.1:11434';
    $('#cfg-ollama-model').value = cfg.ollama_model || 'llama3.2';
    $('#cfg-ollama-detected').textContent = cfg.ollama_models && cfg.ollama_models.length
      ? `(detectados: ${cfg.ollama_models.join(', ')})`
      : '(Ollama fechado ou sem modelos baixados)';
    $('#cfg-openai-url').value = cfg.openai_base_url || 'https://api.groq.com/openai/v1';
    $('#cfg-openai-key').value = '';
    $('#cfg-openai-model').value = cfg.openai_model || 'llama-3.3-70b-versatile';
    $('#cfg-openai-status').textContent = cfg.has_openai_key ? 'Chave salva ✅' : 'Não definida';
    $('#cfg-openai-status').className = `badge ${cfg.has_openai_key ? 'badge-online' : 'badge-muted'}`;
    $('#ai-test-result').classList.add('hidden');
    openModal('#modal-ai-settings');
  } catch (err) {
    showToast(err.message);
  }
}

$('#btn-ai-config').addEventListener('click', openAiSettingsModal);
$('#btn-open-ai-settings-inline').addEventListener('click', openAiSettingsModal);

$('#ai-subject').addEventListener('change', () => {
  $('#ai-custom-subject-wrap').classList.toggle('hidden', $('#ai-subject').value !== 'Personalizada');
});

$('#ai-settings-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    await api('/api/parent/ai/settings', {
      method: 'PUT',
      body: {
        provider: $('#cfg-ai-provider').value,
        gemini_api_key: $('#cfg-gemini-key').value.trim() || null,
        gemini_model: $('#cfg-gemini-model').value.trim(),
        ollama_url: $('#cfg-ollama-url').value.trim(),
        ollama_model: $('#cfg-ollama-model').value.trim(),
        openai_base_url: $('#cfg-openai-url').value.trim(),
        openai_api_key: $('#cfg-openai-key').value.trim() || null,
        openai_model: $('#cfg-openai-model').value.trim(),
      },
    });
    showToast('Configurações de IA salvas!');
    closeAllModals();
    await refreshDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

$('#btn-test-ai').addEventListener('click', async () => {
  const resEl = $('#ai-test-result');
  resEl.textContent = 'Testando conexão com o motor de IA...';
  resEl.classList.remove('hidden');
  try {
    // Salva antes de testar para usar os campos recém-digitados
    await api('/api/parent/ai/settings', {
      method: 'PUT',
      body: {
        provider: $('#cfg-ai-provider').value,
        gemini_api_key: $('#cfg-gemini-key').value.trim() || null,
        gemini_model: $('#cfg-gemini-model').value.trim(),
        ollama_url: $('#cfg-ollama-url').value.trim(),
        ollama_model: $('#cfg-ollama-model').value.trim(),
        openai_base_url: $('#cfg-openai-url').value.trim(),
        openai_api_key: $('#cfg-openai-key').value.trim() || null,
        openai_model: $('#cfg-openai-model').value.trim(),
      },
    });
    const r = await api('/api/parent/ai/test', { method: 'POST' });
    resEl.textContent = `${r.ok ? '✅' : '⚠'} ${r.message}`;
  } catch (err) {
    resEl.textContent = `❌ ${err.message}`;
  }
});

$('#generate-quiz-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const child = getSelectedChild();
  if (!child) return;
  const subjSelect = $('#ai-subject').value;
  const subject = subjSelect === 'Personalizada' ? $('#ai-custom-subject').value.trim() : subjSelect;
  if (!subject) {
    showToast('Digite o nome da matéria.');
    return;
  }

  const btn = $('#btn-generate-quiz');
  btn.disabled = true;
  btn.textContent = '🤖 Agente IA elaborando questões... aguarde';
  try {
    const created = await api('/api/parent/ai/generate-quiz', {
      method: 'POST',
      body: {
        child_id: child.id,
        subject,
        grade_level: $('#ai-grade').value,
        topic: $('#ai-topic').value.trim(),
        question_count: Number($('#ai-count').value || 15),
        question_format: $('#ai-format').value,
        reward_minutes: Number($('#ai-reward').value || 40),
        min_accuracy_pct: Number($('#ai-min-acc').value || 70),
      },
    });
    $('#ai-topic').value = '';
    showToast(`✨ ${created.question_count} questões de ${created.subject} criadas (${created.ai_provider_used})!`);
    await refreshDashboard();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '✨ Gerar Questões com Agente IA e Enviar ao Filho';
  }
});

$('#edit-quiz-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const id = Number($('#edit-quiz-id').value);
  try {
    await api(`/api/parent/quizzes/${id}`, {
      method: 'PUT',
      body: {
        title: $('#edit-quiz-title').value.trim(),
        reward_minutes: Number($('#edit-quiz-reward').value),
        min_accuracy_pct: Number($('#edit-quiz-min-acc').value),
        is_active: $('#edit-quiz-active').checked,
      },
    });
    closeAllModals();
    showToast('Atividade atualizada!');
    await refreshDashboard();
  } catch (err) {
    showToast(err.message);
  }
});
$('#btn-settings').addEventListener('click', () => {
  $('#pin-parent-name').value = state.dashboard?.parent_name || '';
  $('#pin-current').value = '';
  $('#pin-new').value = '';
  openModal('#modal-pin');
});

$('#create-child-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    const child = await api('/api/parent/children', {
      method: 'POST',
      body: {
        name: $('#new-child-name').value.trim(),
        initial_minutes: Number($('#new-child-minutes').value || 60),
      },
    });
    state.selectedChildId = child.id;
    localStorage.setItem('guardiao_selected_child', String(child.id));
    $('#new-child-name').value = '';
    closeAllModals();
    showToast(`Perfil de ${child.name} criado! Código: ${child.pair_code}`);
    await refreshDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

$('#change-pin-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    await api('/api/parent/settings/pin', {
      method: 'POST',
      body: {
        parent_name: $('#pin-parent-name').value.trim(),
        current_pin: $('#pin-current').value.trim(),
        new_pin: $('#pin-new').value.trim(),
      },
    });
    state.isDefaultPin = false;
    closeAllModals();
    showToast('PIN atualizado com sucesso!');
    await refreshDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

// Ajuste de tempo rápido
$$('[data-delta]').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const child = getSelectedChild();
    if (!child) return;
    const delta = Number(btn.dataset.delta);
    try {
      await api(`/api/parent/children/${child.id}/time`, {
        method: 'POST',
        body: { delta_minutes: delta, reason: delta > 0 ? `Bônus +${delta} min` : `Penalidade ${delta} min` },
      });
      showToast(`${delta > 0 ? '+' : ''}${delta} min aplicado para ${child.name}`);
      await refreshDashboard();
    } catch (err) { showToast(err.message); }
  });
});

$('#btn-zero-time').addEventListener('click', async () => {
  const child = getSelectedChild();
  if (!child) return;
  try {
    await api(`/api/parent/children/${child.id}/time`, {
      method: 'POST',
      body: { set_minutes: 0, reason: 'Tempo zerado pelo responsável' },
    });
    showToast(`Tempo de ${child.name} zerado.`);
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

$('#btn-apply-delta').addEventListener('click', async () => {
  const child = getSelectedChild();
  const val = Number($('#custom-minutes-input').value);
  if (!child || !val) return;
  try {
    await api(`/api/parent/children/${child.id}/time`, {
      method: 'POST',
      body: { delta_minutes: val, reason: `Ajuste manual (${val > 0 ? '+' : ''}${val} min)` },
    });
    $('#custom-minutes-input').value = '';
    showToast('Saldo atualizado!');
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

$('#btn-apply-set').addEventListener('click', async () => {
  const child = getSelectedChild();
  const val = Number($('#custom-minutes-input').value);
  if (!child || Number.isNaN(val) || val < 0) return;
  try {
    await api(`/api/parent/children/${child.id}/time`, {
      method: 'POST',
      body: { set_minutes: val, reason: `Tempo definido para ${val} min` },
    });
    $('#custom-minutes-input').value = '';
    showToast(`Tempo definido para ${val} min.`);
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

// Modo Castigo Total
$('#btn-toggle-punish').addEventListener('click', async () => {
  const child = getSelectedChild();
  if (!child) return;
  const nextState = !child.is_punished;
  try {
    await api(`/api/parent/children/${child.id}/punishment`, {
      method: 'POST',
      body: {
        is_punished: nextState,
        reason: $('#punish-reason-input').value.trim(),
      },
    });
    showToast(nextState ? `🔒 ${child.name} bloqueado em Modo Castigo!` : `🔓 Castigo de ${child.name} encerrado!`);
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

$('#btn-regen-code').addEventListener('click', async () => {
  const child = getSelectedChild();
  if (!child) return;
  if (!confirm('Gerar um novo código desconecta o celular atual até parear de novo. Continuar?')) return;
  try {
    const updated = await api(`/api/parent/children/${child.id}/regenerate-code`, { method: 'POST' });
    showToast(`Novo código: ${updated.pair_code}`);
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

$('#btn-delete-child').addEventListener('click', async () => {
  const child = getSelectedChild();
  if (!child) return;
  if (!confirm(`Remover o perfil de ${child.name} e todas as tarefas/provas?`)) return;
  try {
    await api(`/api/parent/children/${child.id}`, { method: 'DELETE' });
    state.selectedChildId = 0;
    showToast('Perfil removido.');
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

// Abas
$$('.subtab').forEach((tab) => {
  tab.addEventListener('click', () => {
    state.activeTab = tab.dataset.tab;
    $$('.subtab').forEach((t) => t.classList.toggle('active', t === tab));
    $$('.tab-content').forEach((c) => c.classList.add('hidden'));
    $(`#tab-${state.activeTab}`).classList.remove('hidden');
  });
});

// Criar Tarefa
$('#create-task-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const child = getSelectedChild();
  if (!child) return;
  try {
    await api('/api/parent/tasks', {
      method: 'POST',
      body: {
        child_id: child.id,
        title: $('#task-title').value.trim(),
        description: $('#task-desc').value.trim(),
        reward_minutes: Number($('#task-reward').value),
        require_photo: $('#task-require-photo').checked,
        is_repeatable: $('#task-repeatable').checked,
      },
    });
    $('#task-title').value = '';
    $('#task-desc').value = '';
    showToast('Tarefa adicionada!');
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

// Delegação de cliques em Tarefas e Provas
document.addEventListener('click', async (e) => {
  const zoomImg = e.target.closest('[data-zoom]');
  if (zoomImg) {
    $('#zoom-photo-img').src = zoomImg.dataset.zoom;
    openModal('#modal-photo');
    return;
  }

  const reviewBtn = e.target.closest('[data-review]');
  if (reviewBtn) {
    const id = Number(reviewBtn.dataset.id);
    const action = reviewBtn.dataset.review;
    const awardInput = $(`#award-min-${id}`);
    const fbInput = $(`#feedback-${id}`);
    try {
      await api(`/api/parent/submissions/${id}/review`, {
        method: 'POST',
        body: {
          action,
          awarded_minutes: action === 'approve' && awardInput ? Number(awardInput.value) : 0,
          feedback: fbInput ? fbInput.value.trim() : '',
        },
      });
      showToast(action === 'approve' ? '✅ Prova aprovada e tempo creditado!' : 'Prova recusada.');
      await refreshDashboard();
    } catch (err) { showToast(err.message); }
    return;
  }

  const reviewQuizBtn = e.target.closest('[data-review-quiz]');
  if (reviewQuizBtn) {
    const id = Number(reviewQuizBtn.dataset.id);
    const action = reviewQuizBtn.dataset.reviewQuiz;
    const awardInput = $(`#quiz-award-${id}`);
    const fbInput = $(`#quiz-fb-${id}`);
    try {
      await api(`/api/parent/quiz-attempts/${id}/review`, {
        method: 'POST',
        body: {
          action,
          awarded_minutes: action === 'approve' && awardInput ? Number(awardInput.value) : 0,
          feedback: fbInput ? fbInput.value.trim() : '',
        },
      });
      showToast(action === 'approve' ? '✅ Atividade aprovada e tempo creditado!' : 'Atividade devolvida para refazer.');
      await refreshDashboard();
    } catch (err) { showToast(err.message); }
    return;
  }

  const editQuizBtn = e.target.closest('[data-edit-quiz]');
  if (editQuizBtn) {
    const qId = Number(editQuizBtn.dataset.editQuiz);
    const quiz = (state.dashboard?.quizzes || []).find((q) => q.id === qId);
    if (!quiz) return;
    $('#edit-quiz-id').value = quiz.id;
    $('#edit-quiz-title').value = quiz.title;
    $('#edit-quiz-reward').value = quiz.reward_minutes;
    $('#edit-quiz-min-acc').value = quiz.min_accuracy_pct;
    $('#edit-quiz-active').checked = quiz.is_active;
    openModal('#modal-edit-quiz');
    return;
  }

  const delQuizBtn = e.target.closest('[data-delete-quiz]');
  if (delQuizBtn) {
    const qId = Number(delQuizBtn.dataset.deleteQuiz);
    if (!confirm('Excluir esta atividade da IA?')) return;
    try {
      await api(`/api/parent/quizzes/${qId}`, { method: 'DELETE' });
      showToast('Atividade excluída.');
      await refreshDashboard();
    } catch (err) { showToast(err.message); }
    return;
  }

  const editTaskBtn = e.target.closest('[data-edit-task]');
  if (editTaskBtn) {
    const taskId = Number(editTaskBtn.dataset.editTask);
    const task = state.dashboard?.tasks.find((t) => t.id === taskId);
    if (!task) return;
    $('#edit-task-id').value = task.id;
    $('#edit-task-title').value = task.title;
    $('#edit-task-desc').value = task.description;
    $('#edit-task-reward').value = task.reward_minutes;
    $('#edit-task-photo').checked = task.require_photo;
    $('#edit-task-repeat').checked = task.is_repeatable;
    $('#edit-task-active').checked = task.is_active;
    openModal('#modal-edit-task');
    return;
  }

  const delTaskBtn = e.target.closest('[data-delete-task]');
  if (delTaskBtn) {
    const taskId = Number(delTaskBtn.dataset.deleteTask);
    if (!confirm('Excluir esta tarefa?')) return;
    try {
      await api(`/api/parent/tasks/${taskId}`, { method: 'DELETE' });
      showToast('Tarefa excluída.');
      await refreshDashboard();
    } catch (err) { showToast(err.message); }
  }
});

$('#edit-task-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const id = Number($('#edit-task-id').value);
  try {
    await api(`/api/parent/tasks/${id}`, {
      method: 'PUT',
      body: {
        title: $('#edit-task-title').value.trim(),
        description: $('#edit-task-desc').value.trim(),
        reward_minutes: Number($('#edit-task-reward').value),
        require_photo: $('#edit-task-photo').checked,
        is_repeatable: $('#edit-task-repeat').checked,
        is_active: $('#edit-task-active').checked,
      },
    });
    closeAllModals();
    showToast('Tarefa e tempo atualizados!');
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

// Salvar Filtros +18 / YouTube / Shorts
$('#btn-save-filters').addEventListener('click', async () => {
  const child = getSelectedChild();
  if (!child) return;
  try {
    await api(`/api/parent/children/${child.id}/controls`, {
      method: 'PUT',
      body: {
        block_adult_sites: $('#chk-adult').checked,
        block_youtube_18: $('#chk-yt18').checked,
        block_youtube_shorts: $('#chk-shorts').checked,
        block_short_videos_extra: $('#chk-extra-shorts').checked,
        custom_blocked_domains: $('#txt-blocked-domains').value,
        allowed_packages: $('#txt-allowed-packages').value,
      },
    });
    showToast('Bloqueios salvos e enviados ao celular do filho!');
    await refreshDashboard();
  } catch (err) { showToast(err.message); }
});

function enterApp() {
  $('#login-view').classList.add('hidden');
  $('#app-view').classList.remove('hidden');
  refreshDashboard();
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(() => refreshDashboard(true), 5000);
}

if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}

if (state.token) {
  enterApp();
}
