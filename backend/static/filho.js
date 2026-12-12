const cstate = {
  token: localStorage.getItem('guardiao_child_token') || '',
  name: localStorage.getItem('guardiao_child_name') || 'Filho',
  quizzes: [],
  attempts: [],
  tasks: [],
  submissions: [],
  activeQuiz: null,
  answers: {},
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function showToast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add('hidden'), 3200);
}

function formatDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h}h ${String(m).padStart(2, '0')}m` : `${m} min`;
}

async function childApi(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (cstate.token) headers['X-Device-Token'] = cstate.token;
  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(options.body);
  }
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    disconnectChild();
    throw new Error('Código desconectado. Conecte novamente.');
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || 'Erro na requisição');
  return data;
}

function disconnectChild() {
  cstate.token = '';
  localStorage.removeItem('guardiao_child_token');
  $('#child-view').classList.add('hidden');
  $('#pair-view').classList.remove('hidden');
}

async function loadChildData() {
  try {
    const [hb, qData, tData] = await Promise.all([
      childApi('/api/child/heartbeat', {
        method: 'POST',
        body: { consumed_seconds: 0, current_app: 'Portal Web Filho' },
      }),
      childApi('/api/child/quizzes'),
      childApi('/api/child/tasks'),
    ]);

    cstate.name = hb.child_name;
    localStorage.setItem('guardiao_child_name', hb.child_name);
    cstate.quizzes = qData.quizzes || [];
    cstate.attempts = qData.attempts || [];
    cstate.tasks = tData.tasks || [];
    cstate.submissions = tData.submissions || [];

    $('#child-hello').textContent = `Olá, ${hb.child_name}!`;
    $('#child-time-badge').textContent = `⏱ Tempo restante: ${formatDuration(hb.remaining_seconds)}`;

    const castigo = $('#child-castigo-banner');
    castigo.classList.toggle('hidden', !hb.is_punished);
    if (hb.is_punished) {
      $('#child-castigo-reason').textContent = hb.punishment_reason || 'Bloqueio total ativado pelos seus pais.';
    }

    renderQuizzesList();
    renderTasksList();
    renderResultsList();
  } catch (err) {
    showToast(err.message);
  }
}

function renderQuizzesList() {
  const el = $('#ctab-quizzes');
  if (!cstate.quizzes.length) {
    el.innerHTML = '<div class="card"><p class="meta-line">Nenhuma atividade da IA disponível agora. Peça aos seus pais para criar uma no Painel!</p></div>';
    return;
  }
  el.innerHTML = cstate.quizzes.map((q) => `
    <div class="task-item">
      <div class="task-item-top">
        <div>
          <strong>${escapeHtml(q.title)}</strong>
          <div class="meta-line">${escapeHtml(q.subject)} • ${escapeHtml(q.grade_level)} • ${q.question_count} questões • Meta: ${q.min_accuracy_pct}%</div>
        </div>
        <span class="reward-pill">+${q.reward_minutes} min</span>
      </div>
      <button class="btn btn-primary btn-full" data-start-quiz="${q.id}">▶ Começar Atividade (${q.question_count} questões)</button>
    </div>
  `).join('');
}

function renderTasksList() {
  const el = $('#ctab-tasks');
  if (!cstate.tasks.length) {
    el.innerHTML = '<div class="card"><p class="meta-line">Nenhuma tarefa com foto cadastrada.</p></div>';
    return;
  }
  el.innerHTML = cstate.tasks.map((t) => `
    <div class="task-item">
      <div class="task-item-top">
        <div>
          <strong>${escapeHtml(t.title)}</strong>
          <div class="meta-line">${escapeHtml(t.description || 'Envie a foto comprovando que fez')}</div>
        </div>
        <span class="reward-pill">+${t.reward_minutes} min</span>
      </div>
      <div style="margin-top:10px;">
        <input type="file" accept="image/*" capture="environment" id="task-file-${t.id}" style="margin-bottom:8px;" />
        <input type="text" id="task-note-${t.id}" placeholder="Observação (opcional)" style="margin-bottom:8px;" />
        <button class="btn btn-success btn-full" data-send-task="${t.id}">📸 Enviar Prova para os Pais</button>
      </div>
    </div>
  `).join('');
}

function renderResultsList() {
  const el = $('#ctab-results');
  if (!cstate.attempts.length) {
    el.innerHTML = '<div class="card"><p class="meta-line">Você ainda não finalizou nenhuma atividade da IA.</p></div>';
    return;
  }
  el.innerHTML = cstate.attempts.map((a) => {
    const pct = Math.round(a.accuracy_pct || 0);
    const statusTxt =
      a.status === 'approved'
        ? `<span class="badge badge-online">Aprovada (+${a.awarded_minutes} min!)</span>`
        : a.status === 'rejected'
        ? '<span class="badge badge-danger">Refazer atividade</span>'
        : '<span class="badge badge-warn">Aguardando aprovação dos pais</span>';
    return `
      <div class="proof-item">
        <div class="proof-top">
          <div>
            <strong>${escapeHtml(a.quiz_title)}</strong>
            <div class="meta-line">Acertos: ${a.correct_count}/${a.total_count} (${pct}%)</div>
          </div>
          ${statusTxt}
        </div>
        <div class="ai-summary-box" style="margin-top:10px;">🤖 ${escapeHtml(a.ai_summary)}</div>
        ${a.parent_feedback ? `<p class="hint-text">Recado dos pais: "${escapeHtml(a.parent_feedback)}"</p>` : ''}
      </div>
    `;
  }).join('');
}

function openQuizRunner(quizId) {
  const quiz = cstate.quizzes.find((q) => q.id === quizId);
  if (!quiz) return;
  cstate.activeQuiz = quiz;
  cstate.answers = {};

  $('#home-section').classList.add('hidden');
  $('#quiz-result-section').classList.add('hidden');
  $('#quiz-runner-section').classList.remove('hidden');

  $('#runner-title').textContent = quiz.title;
  $('#runner-subtitle').textContent = `${quiz.subject} • ${quiz.grade_level} • Vale até +${quiz.reward_minutes} min após aprovação`;

  const container = $('#runner-questions');
  container.innerHTML = quiz.questions.map((q, idx) => {
    if (q.type === 'mc') {
      const opts = (q.options || []).map((opt) => {
        const letter = opt.trim().slice(0, 1).toUpperCase();
        return `<button type="button" class="quiz-option" data-qid="${q.id}" data-val="${letter}">${escapeHtml(opt)}</button>`;
      }).join('');
      return `
        <div class="question-card">
          <div class="q-header">
            <span>Questão ${idx + 1} de ${quiz.questions.length} • Múltipla escolha</span>
            <span>${escapeHtml(q.skill_tag || '')}</span>
          </div>
          <div class="q-prompt">${escapeHtml(q.prompt)}</div>
          ${opts}
        </div>
      `;
    }
    return `
      <div class="question-card">
        <div class="q-header">
          <span>Questão ${idx + 1} de ${quiz.questions.length} • Resposta aberta</span>
          <span>${escapeHtml(q.skill_tag || '')}</span>
        </div>
        <div class="q-prompt">${escapeHtml(q.prompt)}</div>
        <input type="text" data-open-qid="${q.id}" placeholder="Digite sua resposta aqui..." />
      </div>
    `;
  }).join('');

  updateRunnerProgress();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function updateRunnerProgress() {
  const total = cstate.activeQuiz?.questions?.length || 1;
  const answered = Object.values(cstate.answers).filter((v) => String(v || '').trim().length > 0).length;
  const pct = Math.round((answered / total) * 100);
  $('#runner-progress-fill').style.width = `${pct}%`;
  $('#runner-progress-text').textContent = `${answered} de ${total} questões respondidas`;
}

function showQuizResult(attempt) {
  $('#quiz-runner-section').classList.add('hidden');
  $('#quiz-result-section').classList.remove('hidden');

  const pct = Math.round(attempt.accuracy_pct || 0);
  const accClass = pct >= 70 ? 'acc-good' : pct >= 50 ? 'acc-mid' : 'acc-low';
  const fillColor = pct >= 70 ? '#22c55e' : pct >= 50 ? '#f59e0b' : '#ef4444';

  $('#result-summary-wrap').innerHTML = `
    <div class="accuracy-box">
      <div class="accuracy-pct ${accClass}">${pct}%</div>
      <div style="flex:1;">
        <strong>Você acertou ${attempt.correct_count} de ${attempt.total_count} questões!</strong>
        <div class="meta-line">Resultado enviado para seus pais aprovarem seus minutos.</div>
        <div class="progress-track"><div class="progress-fill" style="width:${pct}%;background:${fillColor};"></div></div>
      </div>
    </div>
    <div class="ai-summary-box">🤖 ${escapeHtml(attempt.ai_summary)}</div>
  `;

  $('#result-details-wrap').innerHTML = (attempt.grading || []).map((g) => `
    <div class="grade-row ${g.is_correct ? 'ok' : 'err'}">
      <div><strong>Q${g.question_id}:</strong> ${escapeHtml(g.prompt)}</div>
      <div class="meta-line">
        Sua resposta: <strong>${escapeHtml(g.child_answer)}</strong>
        ${g.is_correct ? ' ✅ Acertou!' : ` ❌ • Resposta certa: <strong>${escapeHtml(g.correct_answer)}</strong>`}
      </div>
      <div class="hint-text" style="margin-top:4px;">${escapeHtml(g.feedback)}</div>
    </div>
  `).join('');

  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// -------------------- Eventos --------------------

$('#pair-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  $('#pair-error').classList.add('hidden');
  try {
    const res = await childApi('/api/child/pair', {
      method: 'POST',
      body: {
        pair_code: $('#pair-code-input').value.trim().toUpperCase(),
        device_model: 'Navegador Web (Portal Filho)',
      },
    });
    cstate.token = res.device_token;
    localStorage.setItem('guardiao_child_token', res.device_token);
    $('#pair-view').classList.add('hidden');
    $('#child-view').classList.remove('hidden');
    await loadChildData();
  } catch (err) {
    $('#pair-error').textContent = err.message;
    $('#pair-error').classList.remove('hidden');
  }
});

$('#btn-child-refresh').addEventListener('click', loadChildData);
$('#btn-child-disconnect').addEventListener('click', disconnectChild);

$$('[data-ctab]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.ctab;
    $$('[data-ctab]').forEach((b) => b.classList.toggle('active', b === btn));
    ['quizzes', 'tasks', 'results'].forEach((k) => $(`#ctab-${k}`).classList.toggle('hidden', k !== t));
  });
});

document.addEventListener('click', async (e) => {
  const startBtn = e.target.closest('[data-start-quiz]');
  if (startBtn) {
    openQuizRunner(Number(startBtn.dataset.startQuiz));
    return;
  }

  const optBtn = e.target.closest('.quiz-option');
  if (optBtn) {
    const qid = optBtn.dataset.qid;
    const val = optBtn.dataset.val;
    cstate.answers[qid] = val;
    optBtn.parentElement.querySelectorAll('.quiz-option').forEach((b) => b.classList.remove('selected'));
    optBtn.classList.add('selected');
    updateRunnerProgress();
    return;
  }

  const sendTaskBtn = e.target.closest('[data-send-task]');
  if (sendTaskBtn) {
    const taskId = Number(sendTaskBtn.dataset.sendTask);
    const fileInput = $(`#task-file-${taskId}`);
    const noteInput = $(`#task-note-${taskId}`);
    const fd = new FormData();
    fd.append('note', noteInput ? noteInput.value.trim() : '');
    if (fileInput?.files?.[0]) fd.append('photo', fileInput.files[0]);
    try {
      await childApi(`/api/child/tasks/${taskId}/submit`, { method: 'POST', body: fd });
      showToast('Prova enviada para os pais!');
      await loadChildData();
    } catch (err) {
      showToast(err.message);
    }
  }
});

document.addEventListener('input', (e) => {
  const openInput = e.target.closest('[data-open-qid]');
  if (openInput) {
    cstate.answers[openInput.dataset.openQid] = openInput.value;
    updateRunnerProgress();
  }
});

$('#btn-cancel-quiz').addEventListener('click', () => {
  $('#quiz-runner-section').classList.add('hidden');
  $('#home-section').classList.remove('hidden');
});

$('#btn-back-from-result').addEventListener('click', async () => {
  $('#quiz-result-section').classList.add('hidden');
  $('#home-section').classList.remove('hidden');
  await loadChildData();
});

$('#btn-submit-quiz').addEventListener('click', async () => {
  if (!cstate.activeQuiz) return;
  const total = cstate.activeQuiz.questions.length;
  const answered = Object.values(cstate.answers).filter((v) => String(v || '').trim().length > 0).length;
  if (answered < total && !confirm(`Você respondeu ${answered} de ${total} questões. Enviar mesmo assim?`)) {
    return;
  }
  const btn = $('#btn-submit-quiz');
  btn.disabled = true;
  btn.textContent = '🤖 Agente IA corrigindo suas respostas...';
  try {
    const result = await childApi(`/api/child/quizzes/${cstate.activeQuiz.id}/submit`, {
      method: 'POST',
      body: { answers: cstate.answers },
    });
    showQuizResult(result);
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🚀 FINALIZAR E CORRIGIR COM IA';
  }
});

if (cstate.token) {
  $('#pair-view').classList.add('hidden');
  $('#child-view').classList.remove('hidden');
  loadChildData();
}
