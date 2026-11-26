let currentThreadId = null;

function switchTab(tabId, btn) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.add('hidden'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(tabId).classList.remove('hidden');
    btn.classList.add('active');
}

function appendMsg(text, role) {
    const box = document.getElementById('chatBox');
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    div.textContent = text;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
}

async function sendMessage(resumeData = null) {
    const input = document.getElementById('questionInput');
    const question = input.value.trim();
    if (!question && !resumeData) return;

    if (!resumeData) {
        appendMsg(question, 'user');
        input.value = '';
        document.getElementById('traceBadges').innerHTML = '';
        document.getElementById('stepLogs').innerHTML = '';
    }
    document.getElementById('interruptContainer').classList.add('hidden');
    document.getElementById('sendBtn').disabled = true;

    const payload = {
        question: question || "Bổ sung thông tin",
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
                    badge.textContent = evt.node.toUpperCase();
                    document.getElementById('traceBadges').appendChild(badge);

                    const li = document.createElement('li');
                    li.textContent = `[${evt.node}] hoàn tất cập nhật trạng thái.`;
                    document.getElementById('stepLogs').appendChild(li);
                } else if (evt.event === 'interrupt') {
                    currentThreadId = evt.thread_id;
                    showInterruptForm(evt.details || {});
                } else if (evt.event === 'done') {
                    const st = evt.state || {};
                    const res = evt.result || {};
                    const reply = res.answer || st.advice_draft || st.final_answer || 'Đã hoàn tất xử lý.';
                    appendMsg(reply, 'bot');
                    renderRiskTab(st.risk);
                    renderGraphAndEvidence(
                        st.evidence || res.evidence || [], 
                        st.knowledge_strategy || {}
                    );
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

let activeInterruptFields = [];

function showInterruptForm(details = {}) {
    const container = document.getElementById('interruptContainer');
    const grid = document.getElementById('interruptInputs');
    const allFields = [
        { key: 'Pregnancies', label: 'Số lần mang thai' },
        { key: 'Glucose', label: 'Glucose (mg/dL)' },
        { key: 'BloodPressure', label: 'Huyết áp (mmHg)' },
        { key: 'BMI', label: 'Chỉ số BMI' },
        { key: 'Age', label: 'Tuổi' }
    ];
    const missing = details.missing_fields || allFields.map(f => f.key);
    activeInterruptFields = allFields.filter(f => missing.includes(f.key));
    grid.replaceChildren();
    activeInterruptFields.forEach(field => {
        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.id = `resume_${field.key}`;
        input.placeholder = (details.field_labels || {})[field.key] || field.label;
        const current = (details.current_patient || {})[field.key];
        if (current !== undefined && current !== null) input.value = current;
        grid.appendChild(input);
    });
    container.classList.remove('hidden');

    document.getElementById('interruptMsg').textContent = 'Vui lòng bổ sung các chỉ số còn thiếu:';
    appendMsg(details.message || 'Hệ thống cần bổ sung thêm các chỉ số còn thiếu ở khung bên dưới để tiếp tục.', 'bot');
}

function submitResume() {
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
        const val = document.getElementById(`resume_${field.key}`).value;
        if (val !== '') {
            const num = parseFloat(val);
            resumeData[field.key] = num;
            summaryParts.push(`${nameMap[field.key]}: ${num} ${unitMap[field.key]}`);
        }
    });

    if (summaryParts.length === 0) return;

    appendMsg(`Bổ sung hồ sơ — ${summaryParts.join(', ')}`, 'user');
    sendMessage(resumeData);
}

function renderRiskTab(risk) {
    const el = document.getElementById('tabRisk');
    if (!risk) return;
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

    if (!evidence || evidence.length === 0) {
        evEl.innerHTML = '<p style="color:var(--muted)">Không tìm thấy đoạn trích bằng chứng phù hợp trong Neo4j.</p>';
        grEl.innerHTML = '<p style="color:var(--muted)">Không có bộ ba quan hệ nào được truy xuất.</p>';
        return;
    }

    evEl.innerHTML = evidence.map(e => `
        <div class="ev-card">
          <div><strong>${e.source || 'Tài liệu y khoa'}</strong> (Độ khớp: ${typeof e.score === 'number' ? e.score.toFixed(3) : '0.500'})</div>
          <p style="margin:6px 0;">${e.content || ''}</p>
          ${e.url ? `<a href="${e.url}" target="_blank" style="color:var(--primary)">Xem bài viết gốc</a>` : ''}
        </div>
      `).join('');

    const edges = (strategy && strategy.graph_edges) || [];
    if (edges.length === 0) {
        grEl.innerHTML = '<p style="color:var(--muted)">Chưa có bộ ba quan hệ đồ thị cho truy vấn này.</p>';
        return;
    }

    grEl.innerHTML = `<h4>Các bộ ba quan hệ truy xuất từ Neo4j:</h4>` + edges.map(ed => `
        <div class="ev-card">
          <code>(${ed.from}) —[:${ed.relation}]→ (${ed.to}) —[:TRICH_TU]→ (${ed.source_node})</code>
        </div>
      `).join('');
}