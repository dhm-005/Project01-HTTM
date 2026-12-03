const STORAGE_KEY = 'diabetes_chat_sessions_v1';
const WELCOME_MSG = 'Xin chào! Hãy nhập tuổi, số lần mang thai, Glucose, huyết áp tâm trương và BMI để sàng lọc nguy cơ, hoặc đặt câu hỏi về chế độ ăn uống, vận động. Kết quả chỉ mang tính tham khảo và không thay thế chẩn đoán của bác sĩ.';

let sessions = [];
let activeSessionId = null;
let currentThreadId = null;
let activeInterruptFormId = null;
let activeInterruptFields = [];

function generateUUID() {
    return 'thread_' + Date.now() + '_' + Math.random().toString(36).slice(2, 9);
}

function loadSessions() {
    try {
        sessions = JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
    } catch {
        sessions = [];
    }
    if (sessions.length === 0) {
        createNewSession(false);
    } else {
        switchSession(sessions[0].id);
    }
}

function saveSessions() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    renderSessionList();
}

function getActiveSession() {
    return sessions.find(s => s.id === activeSessionId);
}

function createNewSession(shouldRender = true) {
    const newThread = generateUUID();
    const session = {
        id: newThread,
        thread_id: newThread,
        title: 'Cuộc trò chuyện mới',
        messages: [{ role: 'bot', text: WELCOME_MSG }],
        summary: '',
        risk: null,
        evidence: [],
        strategy: {}
    };
    sessions.unshift(session);
    activeSessionId = session.id;
    currentThreadId = session.thread_id;
    saveSessions();
    if (shouldRender) renderActiveSession();
}

function switchSession(sessionId) {
    const target = sessions.find(s => s.id === sessionId);
    if (!target) return;
    activeSessionId = target.id;
    currentThreadId = target.thread_id;
    renderSessionList();
    renderActiveSession();
}

function deleteSession(sessionId, event) {
    event.stopPropagation();
    sessions = sessions.filter(s => s.id !== sessionId);
    if (sessions.length === 0) {
        createNewSession(true);
        return;
    }
    if (activeSessionId === sessionId) {
        switchSession(sessions[0].id);
    } else {
        saveSessions();
    }
}

function renderSessionList() {
    const listEl = document.getElementById('sessionList');
    if (!listEl) return;
    listEl.innerHTML = sessions.map(s => `
        <div class="session-item ${s.id === activeSessionId ? 'active' : ''}" onclick="switchSession('${s.id}')">
            <span class="session-title" title="${s.title}">${s.title}</span>
            <button type="button" class="session-del-btn" onclick="deleteSession('${s.id}', event)" title="Xóa đoạn chat">✕</button>
        </div>
    `).join('');
}

function renderActiveSession() {
    const session = getActiveSession();
    if (!session) return;

    const box = document.getElementById('chatBox');
    box.innerHTML = '';
    activeInterruptFormId = null;

    session.messages.forEach(m => {
        box.appendChild(renderMessageElement(m.text, m.role, m.citations || []));
    });
    box.scrollTop = box.scrollHeight;

    document.getElementById('traceBadges').innerHTML = '';
    document.getElementById('stepLogs').innerHTML = '';
    renderRiskTab(session.risk);
    renderGraphAndEvidence(session.evidence, session.strategy);
}

function appendMsg(text, role, citations = []) {
    const box = document.getElementById('chatBox');
    const div = renderMessageElement(text, role, citations);
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;

    const session = getActiveSession();
    if (session) {
        session.messages.push({ role, text, citations });
        if (role === 'user' && session.title === 'Cuộc trò chuyện mới') {
            session.title = text.length > 34 ? text.slice(0, 34) + '...' : text;
        }
        saveSessions();
    }
    return div;
}

function disableActiveInterruptForm() {
    if (!activeInterruptFormId) return;
    const card = document.getElementById(activeInterruptFormId);
    if (card) {
        card.querySelectorAll('input, button').forEach(el => {
            el.disabled = true;
        });
    }
    activeInterruptFormId = null;
    activeInterruptFields = [];
}

async function sendMessage(resumeData = null) {
    const input = document.getElementById('questionInput');
    const question = input.value.trim();
    if (!question && !resumeData) return;

    // Nếu người dùng nhập tay trong lúc đang có form interrupt mở, vô hiệu hóa form cũ và gửi thẳng text
    if (!resumeData) {
        disableActiveInterruptForm();
        appendMsg(question, 'user');
        input.value = '';
        document.getElementById('traceBadges').innerHTML = '';
        document.getElementById('stepLogs').innerHTML = '';
    }

    document.getElementById('sendBtn').disabled = true;

    const payload = {
        question: question || 'Bổ sung thông tin',
        model_id: document.getElementById('modelSelect').value,
        thread_id: currentThreadId,
        resume_data: resumeData
    };

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const evt = JSON.parse(line.slice(6));

                if (evt.event === 'start') {
                    currentThreadId = evt.thread_id;
                } else if (evt.event === 'step') {
                    const badge = document.createElement('span');
                    badge.className = 'badge';
                    badge.textContent = evt.round
                        ? `${evt.node.toUpperCase()} · VÒNG ${evt.round}`
                        : evt.node.toUpperCase();
                    document.getElementById('traceBadges').appendChild(badge);

                    const li = document.createElement('li');
                    li.textContent = `[${evt.node}] hoàn tất cập nhật trạng thái.`;
                    document.getElementById('stepLogs').appendChild(li);
                } else if (evt.event === 'interrupt') {
                    currentThreadId = evt.thread_id;
                    showInlineInterruptForm(evt.details || {});
                } else if (evt.event === 'done') {
                    const st = evt.state || {};
                    const res = evt.result || {};
                    const reply = res.answer || st.final_answer || st.advice_draft || 'Đã hoàn tất xử lý.';
                    const citations = st.citations || res.citations || [];
                    appendMsg(reply, 'bot', citations);

                    renderRiskTab(st.risk);
                    const evidence = st.evidence || res.evidence || [];
                    const strategy = st.knowledge_strategy || {};
                    const session = getActiveSession();
                    if (session) {
                        session.evidence = evidence;
                        session.strategy = strategy;
                        saveSessions();
                    }
                    renderGraphAndEvidence(evidence, strategy);
                } else if (evt.event === 'error') {
                    appendMsg('Lỗi hệ thống: ' + evt.message, 'bot');
                }
            }
        }
    } catch (err) {
        appendMsg('Không thể kết nối tới máy chủ FastAPI: ' + err.message, 'bot');
    } finally {
        document.getElementById('sendBtn').disabled = false;
    }
}

function showInlineInterruptForm(details = {}) {
    disableActiveInterruptForm();

    const allFields = [
        { key: 'Pregnancies', label: 'Số lần mang thai' },
        { key: 'Glucose', label: 'Glucose (mg/dL)' },
        { key: 'BloodPressure', label: 'Huyết áp (mmHg)' },
        { key: 'BMI', label: 'Chỉ số BMI' },
        { key: 'Age', label: 'Tuổi' }
    ];

    const missing = details.missing_fields || allFields.map(f => f.key);
    activeInterruptFields = allFields.filter(f => missing.includes(f.key));

    const formId = `interrupt_card_${Date.now()}`;
    activeInterruptFormId = formId;

    const box = document.getElementById('chatBox');
    const card = document.createElement('div');
    card.className = 'msg bot inline-interrupt-card';
    card.id = formId;

    const msgText = document.createElement('div');
    msgText.textContent = details.message || 'Vui lòng bổ sung các chỉ số còn thiếu để tiếp tục:';
    card.appendChild(msgText);

    const grid = document.createElement('div');
    grid.className = 'inline-interrupt-grid';

    activeInterruptFields.forEach(field => {
        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.id = `${formId}_${field.key}`;
        input.placeholder = (details.field_labels || {})[field.key] || field.label;

        const current = (details.current_patient || {})[field.key];
        if (current !== undefined && current !== null) {
            input.value = current;
        }
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') submitInlineResume(formId);
        });
        grid.appendChild(input);
    });

    card.appendChild(grid);

    const actions = document.createElement('div');
    actions.className = 'inline-interrupt-actions';

    const hint = document.createElement('span');
    hint.className = 'inline-interrupt-hint';
    hint.textContent = 'Điền trực tiếp vào ô trên hoặc gõ câu trả lời ở khung chat bên dưới.';

    const submitBtn = document.createElement('button');
    submitBtn.type = 'button';
    submitBtn.className = 'inline-submit-btn';
    submitBtn.textContent = 'Gửi bổ sung & Tiếp tục';
    submitBtn.onclick = () => submitInlineResume(formId);

    actions.appendChild(hint);
    actions.appendChild(submitBtn);
    card.appendChild(actions);

    box.appendChild(card);
    box.scrollTop = box.scrollHeight;
}

function submitInlineResume(formId) {
    const resumeData = {};
    const summaryParts = [];

    const unitMap = {
        Pregnancies: 'lần',
        Glucose: 'mg/dL',
        BloodPressure: 'mmHg',
        BMI: 'kg/m²',
        Age: 'tuổi'
    };

    const nameMap = {
        Pregnancies: 'Mang thai',
        Glucose: 'Glucose',
        BloodPressure: 'Huyết áp',
        BMI: 'BMI',
        Age: 'Tuổi'
    };

    activeInterruptFields.forEach(field => {
        const inputEl = document.getElementById(`${formId}_${field.key}`);
        if (!inputEl) return;
        const val = inputEl.value;
        if (val !== '') {
            const num = parseFloat(val);
            resumeData[field.key] = num;
            summaryParts.push(`${nameMap[field.key]}: ${num} ${unitMap[field.key]}`);
        }
    });

    if (summaryParts.length === 0) return;

    disableActiveInterruptForm();
    appendMsg(`Bổ sung hồ sơ — ${summaryParts.join(', ')}`, 'user');
    sendMessage(resumeData);
}

function renderMessageElement(text, role, citations = []) {
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    div.textContent = text;

    if (role === 'bot' && Array.isArray(citations) && citations.length > 0) {
        const refBox = document.createElement('div');
        refBox.className = 'msg-citations';
        refBox.innerHTML = '<div class="citation-title">Nguồn trích dẫn:</div>';

        citations.forEach(c => {
            if (!c.url) return;
            const a = document.createElement('a');
            a.href = c.url;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            a.className = 'source-link';
            a.textContent = `• ${c.nguon || 'Tài liệu'}: ${c.tieu_de || c.url}`;
            refBox.appendChild(a);
        });

        div.appendChild(refBox);
    }
    return div;
}

function renderRiskTab(risk) {
    const el = document.getElementById('tabRisk');
    if (!risk || Object.keys(risk).length === 0) return;

    const pct = (risk.probability * 100).toFixed(1);
    let html = `<h3>Kết quả: ${risk.risk_group} (${pct}%)</h3>
                <p>Mô hình: <strong>${risk.model_label}</strong></p>
                <p>${risk.disclaimer || ''}</p>`;

    if (risk.imputed_features?.length) {
        html += `<p>Các trường thiếu được điền bằng trung vị của tập huấn luyện: ${risk.imputed_features.join(', ')}</p>`;
    }
    if (Object.keys(risk.feature_impacts || {}).length) {
        html += '<h4>Mức đóng góp toàn cục của đặc trưng (không phải giải thích riêng cho cá nhân):</h4>';
    }
    for (const [k, v] of Object.entries(risk.feature_impacts || {})) {
        const width = Math.min(Math.abs(v) * 100, 100);
        html += `<div class="bar-row">
          <div><strong>${k}</strong>: ${v >= 0 ? '+' : ''}${v}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
        </div>`;
    }
    el.innerHTML = html;
}

function renderGraphAndEvidence(evidence, strategy) {
    const evEl = document.getElementById('tabEvidence');
    const grEl = document.getElementById('tabGraph');
    const items = Array.isArray(evidence) ? evidence : [];
    const roundLabel = strategy.round ? `Vòng ${strategy.round}` : 'Knowledge';
    const limitLabel = strategy.top_k ? ` / tối đa ${strategy.top_k}` : '';

    evEl.replaceChildren();
    const summary = document.createElement('p');
    summary.textContent = `${roundLabel}: ${items.length}${limitLabel} đoạn bằng chứng.`;
    evEl.appendChild(summary);

    if (items.length === 0) {
        const emptyMessage = document.createElement('p');
        emptyMessage.className = 'muted';
        emptyMessage.textContent = 'Không tìm thấy đoạn trích bằng chứng phù hợp trong Neo4j.';
        evEl.appendChild(emptyMessage);
        grEl.replaceChildren();
        const graphEmptyMessage = document.createElement('p');
        graphEmptyMessage.className = 'muted';
        graphEmptyMessage.textContent = 'Không có bộ ba quan hệ nào được truy xuất.';
        grEl.appendChild(graphEmptyMessage);
        return;
    }

    for (const item of items) {
        const card = document.createElement('div');
        card.className = 'ev-card';

        const heading = document.createElement('div');
        const source = document.createElement('strong');
        source.textContent = item.source || item.publisher || 'Tài liệu y khoa';
        heading.appendChild(source);
        const score = typeof item.score === 'number' ? item.score.toFixed(3) : '0.500';
        heading.append(` (Độ khớp: ${score})`);
        card.appendChild(heading);

        const content = document.createElement('p');
        content.style.margin = '6px 0';
        content.textContent = item.content || '';
        card.appendChild(content);

        if (typeof item.url === 'string' && /^https?:\/\//i.test(item.url)) {
            const link = document.createElement('a');
            link.href = item.url;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            link.className = 'source-link';
            link.textContent = 'Xem bài viết gốc';
            card.appendChild(link);
        }
        evEl.appendChild(card);
    }

    const edges = (strategy && strategy.graph_edges) || [];
    grEl.replaceChildren();
    if (edges.length === 0) {
        const graphEmptyMessage = document.createElement('p');
        graphEmptyMessage.className = 'muted';
        graphEmptyMessage.textContent = 'Chưa có bộ ba quan hệ đồ thị cho truy vấn này.';
        grEl.appendChild(graphEmptyMessage);
        return;
    }

    const graphHeading = document.createElement('h4');
    graphHeading.textContent = 'Các bộ ba quan hệ truy xuất từ Neo4j:';
    grEl.appendChild(graphHeading);
    for (const edge of edges) {
        const card = document.createElement('div');
        card.className = 'ev-card';
        const code = document.createElement('code');
        code.textContent = `(${edge.from}) —[:${edge.relation}]→ (${edge.to}) —[:TRICH_TU]→ (${edge.source_node})`;
        card.appendChild(code);
        grEl.appendChild(card);
    }
}




document.addEventListener('DOMContentLoaded', () => {
    loadSessions();
});