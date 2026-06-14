/**
 * CyberGuard AI — Frontend Logic
 * Handles: API calls, chart rendering, result display, sample loading
 * Technologies: Vanilla JavaScript, Chart.js for ROC Curve
 */

// ═══════════════════════════════════════
// Global State
// ═══════════════════════════════════════
let metricsData = null;
let samplesData = null;
let rocChartInstance = null;
let datasetChartInstance = null;

// ═══════════════════════════════════════
// Initialize on Page Load
// ═══════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    loadMetrics();
    loadSamples();
    setupNavScroll();
});

// ═══════════════════════════════════════
// API: Load Model Metrics
// ═══════════════════════════════════════
async function loadMetrics() {
    try {
        const res = await fetch('/api/metrics');
        if (!res.ok) throw new Error('Metrics not available');
        metricsData = await res.json();
        renderMetrics(metricsData);
    } catch (err) {
        console.error('Failed to load metrics:', err);
    }
}

// ═══════════════════════════════════════
// API: Load Sample Messages
// ═══════════════════════════════════════
async function loadSamples() {
    try {
        const res = await fetch('/api/samples');
        samplesData = await res.json();
        renderSamples(samplesData);
    } catch (err) {
        console.error('Failed to load samples:', err);
    }
}

// ═══════════════════════════════════════
// CORE: Analyze Message (Predict)
// ═══════════════════════════════════════
async function analyzeMessage() {
    const input = document.getElementById('messageInput');
    const message = input.value.trim();
    if (!message) {
        input.focus();
        input.style.borderColor = 'var(--accent-red)';
        setTimeout(() => input.style.borderColor = '', 1500);
        return;
    }

    const model = document.getElementById('modelSelect').value;
    const btn = document.getElementById('analyzeBtn');
    const btnText = document.getElementById('analyzeBtnText');
    const spinner = document.getElementById('analyzeSpinner');

    // Loading state
    btn.disabled = true;
    btnText.textContent = 'Analyzing...';
    spinner.style.display = 'block';

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, model })
        });

        if (!res.ok) throw new Error('Prediction failed');
        const data = await res.json();
        renderResult(data);

    } catch (err) {
        console.error('Analysis failed:', err);
        alert('Analysis failed. Please check if the server is running.');
    } finally {
        btn.disabled = false;
        btnText.textContent = '🔍 Analyze Threat';
        spinner.style.display = 'none';
    }
}

// ═══════════════════════════════════════
// RENDER: Prediction Result
// ═══════════════════════════════════════
function renderResult(data) {
    const container = document.getElementById('resultContainer');
    const header = document.getElementById('resultHeader');
    const label = document.getElementById('resultLabel');
    const confidence = document.getElementById('resultConfidence');
    const threat = document.getElementById('resultThreat');
    const spamProb = document.getElementById('resultSpamProb');
    const prediction = document.getElementById('resultPrediction');
    const preprocessed = document.getElementById('resultPreprocessed');
    const modelUsed = document.getElementById('resultModel');
    const threatFill = document.getElementById('threatBarFill');
    const wordImpacts = document.getElementById('wordImpacts');

    // Determine style
    const isSpam = data.prediction === 'spam';
    const spamP = data.spam_probability;
    let headerClass, barClass;

    if (spamP >= 60) {
        headerClass = 'danger';
        barClass = 'danger';
    } else if (spamP >= 30) {
        headerClass = 'warning';
        barClass = 'warning';
    } else {
        headerClass = 'safe';
        barClass = 'safe';
    }

    // Set header
    header.className = 'result-header ' + headerClass;
    label.textContent = data.label;
    confidence.textContent = `Confidence: ${data.confidence}%`;
    modelUsed.textContent = `Model: ${data.model_used}`;

    // Set threat bar
    threatFill.className = 'threat-bar-fill ' + barClass;
    setTimeout(() => {
        threatFill.style.width = spamP + '%';
    }, 100);

    // Set details
    threat.textContent = data.threat_level;
    threat.style.color = spamP >= 60 ? 'var(--accent-red)' : spamP >= 30 ? 'var(--accent-amber)' : 'var(--accent-green)';
    spamProb.textContent = spamP + '%';
    prediction.textContent = isSpam ? 'SPAM / PHISHING' : 'SAFE / HAM';
    preprocessed.textContent = data.preprocessed_text || '—';

    // Word impacts
    let html = '<div style="font-size:0.75rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">Key Word Impacts</div>';
    if (data.word_impacts && data.word_impacts.length > 0) {
        data.word_impacts.forEach(w => {
            html += `<span class="word-tag ${w.type}" title="Impact: ${w.impact}">${w.word} (${w.impact > 0 ? '+' : ''}${w.impact})</span>`;
        });
    } else {
        html += '<span style="font-size:0.8rem; color:var(--text-muted);">No significant word impacts detected</span>';
    }
    wordImpacts.innerHTML = html;

    // Show container
    container.classList.add('visible');
    container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ═══════════════════════════════════════
// RENDER: Metrics Dashboard
// ═══════════════════════════════════════
function renderMetrics(data) {
    const nb = data.naive_bayes;
    const svm = data.svm;

    // Stat cards (default to NB)
    animateValue('statAccuracy', nb.accuracy, '%');
    animateValue('statPrecision', nb.precision, '%');
    animateValue('statRecall', nb.recall, '%');
    animateValue('statF1', nb.f1_score, '%');

    // Confusion Matrix (NB)
    const cm = nb.confusion_matrix;
    document.getElementById('cmTN').innerHTML = cm[0][0] + '<span class="cm-cell-label">True Negative</span>';
    document.getElementById('cmFP').innerHTML = cm[0][1] + '<span class="cm-cell-label">False Positive</span>';
    document.getElementById('cmFN').innerHTML = cm[1][0] + '<span class="cm-cell-label">False Negative</span>';
    document.getElementById('cmTP').innerHTML = cm[1][1] + '<span class="cm-cell-label">True Positive</span>';

    // Comparison table
    const metrics = ['Overall Accuracy', 'Threat Accuracy (Precision)', 'Catch Rate (Recall)', 'Balance Score (F1)', 'Separation Score (AUC)'];
    const nbVals = [nb.accuracy, nb.precision, nb.recall, nb.f1_score, (nb.auc * 100).toFixed(2)];
    const svmVals = [svm.accuracy, svm.precision, svm.recall, svm.f1_score, (svm.auc * 100).toFixed(2)];

    const tbody = document.getElementById('comparisonBody');
    tbody.innerHTML = '';
    metrics.forEach((m, i) => {
        const nbV = parseFloat(nbVals[i]);
        const svmV = parseFloat(svmVals[i]);
        const nbBest = nbV >= svmV;
        tbody.innerHTML += `
            <tr>
                <td style="font-family:var(--font-sans); font-weight:600; text-align:left;">${m}</td>
                <td>${nbV}% ${nbBest ? '<span class="badge best">BEST</span>' : ''}</td>
                <td>${svmV}% ${!nbBest ? '<span class="badge best">BEST</span>' : ''}</td>
            </tr>
        `;
    });

    // ROC Curve
    renderROCChart(data);

    // Top words
    renderWordBars('spamWords', data.top_spam_words, 'spam');
    renderWordBars('safeWords', data.top_safe_words, 'safe');

    // Dataset stats
    const ds = data.dataset;
    document.getElementById('dataTotal').textContent = ds.total_messages.toLocaleString();
    document.getElementById('dataTrain').textContent = ds.train_size.toLocaleString();
    document.getElementById('dataTest').textContent = ds.test_size.toLocaleString();

    // Dataset distribution chart
    renderDatasetChart(ds);
}

// ═══════════════════════════════════════
// RENDER: ROC Curve (Chart.js)
// ═══════════════════════════════════════
function renderROCChart(data) {
    const ctx = document.getElementById('rocChart').getContext('2d');
    if (rocChartInstance) rocChartInstance.destroy();

    const nb = data.naive_bayes;
    const svm = data.svm;

    // Build point arrays
    const nbPoints = nb.roc_fpr.map((fpr, i) => ({ x: fpr, y: nb.roc_tpr[i] }));
    const svmPoints = svm.roc_fpr.map((fpr, i) => ({ x: fpr, y: svm.roc_tpr[i] }));

    rocChartInstance = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: `Standard AI (AUC: ${nb.auc})`,
                    data: nbPoints,
                    showLine: true,
                    borderColor: '#06b6d4',
                    backgroundColor: 'rgba(6, 182, 212, 0.1)',
                    fill: true,
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.3,
                },
                {
                    label: `Advanced AI (AUC: ${svm.auc})`,
                    data: svmPoints,
                    showLine: true,
                    borderColor: '#8b5cf6',
                    backgroundColor: 'rgba(139, 92, 246, 0.05)',
                    fill: false,
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.3,
                },
                {
                    label: 'Random (AUC: 0.50)',
                    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                    showLine: true,
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderDash: [5, 5],
                    borderWidth: 1,
                    pointRadius: 0,
                    fill: false,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#94a3b8',
                        font: { family: "'Inter', sans-serif", size: 11 },
                        usePointStyle: true,
                        pointStyle: 'line'
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'False Positive Rate', color: '#64748b', font: { size: 11 } },
                    min: 0, max: 1,
                    ticks: { color: '#64748b', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.05)' }
                },
                y: {
                    title: { display: true, text: 'True Positive Rate', color: '#64748b', font: { size: 11 } },
                    min: 0, max: 1,
                    ticks: { color: '#64748b', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.05)' }
                }
            }
        }
    });
}

// ═══════════════════════════════════════
// RENDER: Dataset Distribution (Chart.js)
// ═══════════════════════════════════════
function renderDatasetChart(ds) {
    const ctx = document.getElementById('datasetChart').getContext('2d');
    if (datasetChartInstance) datasetChartInstance.destroy();

    datasetChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Normal (Safe)', 'Malicious (Scam/Spam)'],
            datasets: [{
                data: [ds.ham_count, ds.spam_count],
                backgroundColor: ['rgba(16, 185, 129, 0.7)', 'rgba(239, 68, 68, 0.7)'],
                borderColor: ['rgba(16, 185, 129, 1)', 'rgba(239, 68, 68, 1)'],
                borderWidth: 2,
                hoverOffset: 8,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '65%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#94a3b8',
                        font: { family: "'Inter', sans-serif", size: 12 },
                        padding: 16,
                        usePointStyle: true,
                    }
                }
            }
        }
    });
}

// ═══════════════════════════════════════
// RENDER: Word Bar Charts
// ═══════════════════════════════════════
function renderWordBars(containerId, words, type) {
    const container = document.getElementById(containerId);
    if (!words || words.length === 0) {
        container.innerHTML = '<p style="color:var(--text-muted); font-size:0.85rem;">No data available</p>';
        return;
    }

    const maxScore = Math.max(...words.map(w => Math.abs(w.score)));
    let html = '';

    words.slice(0, 10).forEach((w, i) => {
        const pct = Math.min((Math.abs(w.score) / maxScore) * 100, 100);
        html += `
            <div class="word-bar" style="animation: fadeIn 0.3s ease ${i * 0.05}s both;">
                <span class="word-bar-label">${w.word}</span>
                <div class="word-bar-track">
                    <div class="word-bar-fill ${type}" style="width: ${pct}%;">${w.score}</div>
                </div>
            </div>
        `;
    });

    container.innerHTML = html;
}

// ═══════════════════════════════════════
// RENDER: Sample Messages
// ═══════════════════════════════════════
function renderSamples(data) {
    const phishingDiv = document.getElementById('phishingSamples');
    const safeDiv = document.getElementById('safeSamples');

    let pHtml = '<h4>⚠️ Phishing / Spam Samples</h4>';
    data.phishing.forEach(msg => {
        pHtml += `<div class="sample-msg" onclick="loadSample(this)">${escapeHtml(msg)}</div>`;
    });
    phishingDiv.innerHTML = pHtml;

    let sHtml = '<h4>✅ Safe Message Samples</h4>';
    data.safe.forEach(msg => {
        sHtml += `<div class="sample-msg" onclick="loadSample(this)">${escapeHtml(msg)}</div>`;
    });
    safeDiv.innerHTML = sHtml;
}

// ═══════════════════════════════════════
// UTIL: Load Sample into Input
// ═══════════════════════════════════════
function loadSample(el) {
    const input = document.getElementById('messageInput');
    input.value = el.textContent;
    input.focus();
    input.scrollIntoView({ behavior: 'smooth', block: 'center' });

    // Visual feedback
    el.style.borderColor = 'var(--accent-cyan)';
    el.style.background = 'rgba(6, 182, 212, 0.1)';
    setTimeout(() => {
        el.style.borderColor = '';
        el.style.background = '';
    }, 800);
}

function loadRandomSample() {
    if (!samplesData) return;
    const allSamples = [...samplesData.phishing, ...samplesData.safe];
    const random = allSamples[Math.floor(Math.random() * allSamples.length)];
    document.getElementById('messageInput').value = random;
}

// ═══════════════════════════════════════
// UTIL: Clear Result
// ═══════════════════════════════════════
function clearResult() {
    document.getElementById('messageInput').value = '';
    document.getElementById('resultContainer').classList.remove('visible');
    document.getElementById('threatBarFill').style.width = '0%';
}

// ═══════════════════════════════════════
// UTIL: Animate Number Value
// ═══════════════════════════════════════
function animateValue(elementId, target, suffix = '') {
    const el = document.getElementById(elementId);
    const duration = 1200;
    const start = 0;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = start + (target - start) * eased;
        el.textContent = current.toFixed(1) + suffix;

        if (progress < 1) {
            requestAnimationFrame(update);
        } else {
            el.textContent = target + suffix;
        }
    }

    requestAnimationFrame(update);
}

// ═══════════════════════════════════════
// UTIL: HTML Escape
// ═══════════════════════════════════════
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ═══════════════════════════════════════
// UTIL: Nav Scroll Highlight
// ═══════════════════════════════════════
function setupNavScroll() {
    const links = document.querySelectorAll('.navbar-nav a');
    links.forEach(link => {
        link.addEventListener('click', (e) => {
            links.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
        });
    });

    // Keyboard shortcut: Ctrl+Enter to analyze
    document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            analyzeMessage();
        }
    });
}
