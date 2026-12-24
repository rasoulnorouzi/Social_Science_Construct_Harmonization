import { pipeline, env, AutoTokenizer, AutoModelForSequenceClassification } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.1';
import { l2Normalize, buildSimMatrix, scorePairs, clusterHDBSCAN } from './clustering.js';

env.allowLocalModels = false;

// ─── Large-dataset thresholds ─────────────────────────────────────────────────
const LABEL_THRESHOLD  = 80;   // hide text labels above this many concepts
const MATRIX_THRESHOLD = 300;  // skip matrix render above this
const WEBGL_THRESHOLD  = 200;  // switch to scattergl above this

// ─── Model registry (mirrors config.py MODELS) ───────────────────────────────
// threshold = BEST_PAIRWISE_THRESHOLDS in config.py (calibrated on the ELSST calibration split).
// MPNet-Personality (dwulff/mpnet-personality) is not offered: it has no ONNX weights, which
// transformers.js needs, and base MPNet is not a substitute for it.
// quantized: false → full-precision weights, as evaluated in the paper.
// quantized: true  → compressed 8-bit weights, not evaluated. They start at the threshold of
//                    the full model, because no threshold was calibrated for them.
const MODEL_MAP = {
    'Xenova/all-mpnet-base-v2': {
        repo: 'Xenova/all-mpnet-base-v2',
        quantized: false,
        size: '440 MB',
        displayName: 'All-MPNet-Base-v2',
        hint: 'General-purpose sentence embeddings · config: all-mpnet-base-v2',
        threshold: 0.74
    },
    'Xenova/bert-base-uncased': {
        repo: 'Xenova/bert-base-uncased',
        quantized: false,
        size: '440 MB',
        displayName: 'BERT Base Uncased',
        hint: 'Token embeddings, mean pooling · config: bert-base-uncased',
        threshold: 0.91
    },
    'Xenova/all-mpnet-base-v2#small': {
        repo: 'Xenova/all-mpnet-base-v2',
        quantized: true,
        size: '110 MB',
        displayName: 'All-MPNet-Base-v2 (compressed, 8-bit)',
        hint: 'Smaller download (110 MB). Compressed version, not evaluated in the paper. Results can differ from the full model.',
        threshold: 0.74
    },
    'Xenova/bert-base-uncased#small': {
        repo: 'Xenova/bert-base-uncased',
        quantized: true,
        size: '110 MB',
        displayName: 'BERT Base Uncased (compressed, 8-bit)',
        hint: 'Smaller download (110 MB). Compressed version, not evaluated in the paper. Results can differ from the full model.',
        threshold: 0.91
    }
};

// ─── UI refs ─────────────────────────────────────────────────────────────────
const modelSelect   = document.getElementById('model-select');
const modelHint     = document.getElementById('model-hint');
const methodBtns    = document.querySelectorAll('.method-btn');
const pParamsEl     = document.getElementById('params-pairwise');
const hParamsEl     = document.getElementById('params-hdbscan');
const eParamsEl     = document.getElementById('params-elsst');
const conceptsInput = document.getElementById('concepts-input');
const conceptsSect  = document.getElementById('concepts-section');
const conceptCount  = document.getElementById('concept-count');
const processBtn    = document.getElementById('process-btn');
const elsstBtn      = document.getElementById('elsst-btn');
const progressWrap  = document.getElementById('progress-wrap');
const progressFill  = document.getElementById('progress-fill');
const statusEl      = document.getElementById('status');
const statusIdle    = document.getElementById('status-idle');
const exportBtn     = document.getElementById('export-btn');
const tabBtns       = document.querySelectorAll('.tab-btn[data-target]');
const tabContents   = document.querySelectorAll('.tab-content');
const matrixWarn    = document.getElementById('matrix-warn');
const elsstQuery    = document.getElementById('elsst-query');
const elsstCacheSt  = document.getElementById('elsst-cache-status');
const elsstResults  = document.getElementById('elsst-results');
const elsstModelSel = document.getElementById('elsst-model-select');
const elsstStratSel = document.getElementById('elsst-strategy-select');
const strategyHint  = document.getElementById('strategy-hint');

const rerankToggle  = document.getElementById('rerank-toggle');
const rerankPoolRow = document.getElementById('rerank-pool-row');

// Show / hide Stage-1 pool slider when re-ranking toggle changes
// Initialise to match the default checked state in HTML
rerankPoolRow.style.display = rerankToggle.checked ? '' : 'none';
rerankToggle.addEventListener('change', () => {
    rerankPoolRow.style.display = rerankToggle.checked ? '' : 'none';
});
syncSlider('pool-input', 'v-pool', v => v);

document.getElementById('topk-input').addEventListener('input', (e) => {
    const topK = parseInt(e.target.value, 10);
    const poolInput = document.getElementById('pool-input');
    if (parseInt(poolInput.value, 10) < topK) {
        poolInput.value = topK;
        document.getElementById('v-pool').textContent = topK;
    }
});

document.getElementById('pool-input').addEventListener('input', (e) => {
    const pool = parseInt(e.target.value, 10);
    const topkInput = document.getElementById('topk-input');
    if (parseInt(topkInput.value, 10) > pool) {
        topkInput.value = pool;
        document.getElementById('v-topk').textContent = pool;
    }
});

// Auto-resize ELSST query textarea as user types
function autoResizeQuery() {
    elsstQuery.style.height = 'auto';
    elsstQuery.style.height = Math.max(72, elsstQuery.scrollHeight) + 'px';
}
elsstQuery.addEventListener('input', autoResizeQuery);

// ─── Slider sync helper ───────────────────────────────────────────────────────
function syncSlider(inputId, valueId, transform = v => v) {
    const input = document.getElementById(inputId);
    const span  = document.getElementById(valueId);
    if (!input || !span) return;
    span.textContent = transform(input.value);
    input.addEventListener('input', () => { span.textContent = transform(input.value); });
}
syncSlider('threshold-input', 'v-threshold', v => (+v).toFixed(2));
syncSlider('umap-nn',         'v-umap-nn',   v => v);
syncSlider('umap-md',         'v-umap-md',   v => (+v).toFixed(2));
syncSlider('eps-input',       'v-eps',       v => (+v).toFixed(2));
syncSlider('mcs-input',       'v-mcs',       v => v);
syncSlider('ms-input',        'v-ms',        v => v);
syncSlider('topk-input',      'v-topk',      v => v);

document.getElementById('umap-nc').addEventListener('change', e => {
    document.getElementById('v-umap-nc').textContent = (+e.target.value === 0) ? 'None' : e.target.value;
});

// Model hint and the model's calibrated pairwise threshold as default
function applyModelDefaults() {
    const info = MODEL_MAP[modelSelect.value];
    modelHint.textContent = info?.hint ?? '';
    if (info?.threshold !== undefined) {
        document.getElementById('threshold-input').value = info.threshold;
        document.getElementById('v-threshold').textContent = info.threshold.toFixed(2);
    }
    document.getElementById('threshold-hint').textContent = info.quantized
        ? 'The default was calibrated for the full model, not for this compressed one.'
        : 'The default is the threshold calibrated for the selected model.';
}
modelSelect.addEventListener('change', applyModelDefaults);
applyModelDefaults();

// Concept counter
function updateCount() {
    const n = conceptsInput.value.split('\n').map(l => l.trim()).filter(Boolean).length;
    conceptCount.textContent = n;
}
conceptsInput.addEventListener('input', updateCount);
updateCount();

// Method toggle
let currentMethod = 'pairwise';
methodBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        methodBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentMethod = btn.dataset.method;
        pParamsEl.style.display = currentMethod === 'pairwise' ? '' : 'none';
        hParamsEl.style.display = currentMethod === 'hdbscan'  ? '' : 'none';
        eParamsEl.style.display = currentMethod === 'elsst'    ? '' : 'none';
        // Show/hide concepts textarea vs ELSST query input
        conceptsSect.style.display = currentMethod === 'elsst' ? 'none' : '';
        processBtn.style.display   = currentMethod === 'elsst' ? 'none' : '';
        elsstBtn.style.display     = currentMethod === 'elsst' ? ''     : 'none';
        // Auto-select model for ELSST mode
        if (currentMethod === 'elsst') {
            loadElsstCache();  // preload cache for selected model
        }
    });
});

// Tab switching
tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        tabBtns.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(btn.dataset.target).classList.add('active');
    });
});

// ─── Progress helpers ─────────────────────────────────────────────────────────
function setProgress(pct, msg) {
    progressFill.style.width = `${pct}%`;
    statusEl.textContent = msg;
}
function showProgress(msg = '') {
    statusIdle.style.display = 'none';
    progressWrap.style.display = '';
    setProgress(0, msg);
}
function hideProgress(msg = 'Done.') {
    setProgress(100, msg);
    setTimeout(() => {
        progressWrap.style.display = 'none';
        statusIdle.style.display   = '';
        statusIdle.textContent     = msg;
    }, 600);
}

// ─── Seeded PRNG (mulberry32) — matches project SEED = 42 ────────────────────
// UMAP is stochastic by default; without a fixed seed every run gives different
// layouts and therefore different HDBSCAN distances → non-reproducible clusters.
function seededRandom(seed = 42) {
    let s = seed >>> 0;
    return function () {
        s += 0x6D2B79F5;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// ─── UMAP wrapper ─────────────────────────────────────────────────────────────
function runUMAPSync(embeddings, nComponents, nNeighbors, minDist) {
    if (embeddings.length <= 2) {
        return embeddings.map((_, i) => [Math.cos(i * Math.PI), Math.sin(i * Math.PI)]);
    }
    const UMAPClass = typeof UMAP !== 'undefined' ? UMAP : null;
    if (!UMAPClass) throw new Error('UMAP library not loaded');
    const umap = new UMAPClass({
        nComponents,
        nNeighbors: Math.min(nNeighbors, embeddings.length - 1),
        minDist,
        random: seededRandom(42)   // fixed seed → reproducible layout every run
    });
    return umap.fit(embeddings);
}

// ─── Visualization (WebGL + scalable) ────────────────────────────────────────
// Pairwise scoring: one point per concept and one line per matching pair, no groups.
function renderPairPlot(concepts, xy, pairs, params) {
    const n          = concepts.length;
    const showLabels = n <= LABEL_THRESHOLD;
    const type       = n > WEBGL_THRESHOLD ? 'scattergl' : 'scatter';
    const position   = new Map(concepts.map((c, i) => [c, xy[i]]));
    const matched    = new Set(pairs.flatMap(p => [p.concept1, p.concept2]));

    const lineX = [], lineY = [];
    pairs.forEach(p => {
        const a = position.get(p.concept1), b = position.get(p.concept2);
        lineX.push(a[0], b[0], null);
        lineY.push(a[1], b[1], null);
    });
    const points = (list, name, color) => ({
        x: list.map(c => position.get(c)[0]),
        y: list.map(c => position.get(c)[1]),
        text: list, customdata: list, name, type,
        mode: showLabels ? 'markers+text' : 'markers',
        textposition: 'top center',
        textfont: { size: 10 },
        hovertemplate: '<b>%{customdata}</b><extra></extra>',
        marker: { size: n > 500 ? 5 : 9, color, opacity: 0.85 }
    });
    Plotly.newPlot('plot-container', [
        { x: lineX, y: lineY, type, mode: 'lines', name: `Matching pairs (${pairs.length})`,
          line: { color: '#94a3b8', width: 1.5 }, hoverinfo: 'skip' },
        points(concepts.filter(c => matched.has(c)), 'In at least one pair', '#2563eb'),
        points(concepts.filter(c => !matched.has(c)), 'No match', '#cbd5e1')
    ], { ...buildLayout('pairwise', params, n), showlegend: true }, { responsive: true });
}

function renderVisualization(concepts, xy, clusters, pairs, method, params) {
    if (method === 'pairwise') { renderPairPlot(concepts, xy, pairs, params); return; }
    const n          = concepts.length;
    const showLabels = n <= LABEL_THRESHOLD;
    const useWebGL   = n > WEBGL_THRESHOLD;
    const traceType  = useWebGL ? 'scattergl' : 'scatter';

    // cluster id per concept (-1 = noise)
    const conceptCluster = new Map();
    let realCnt = 0;
    clusters.forEach(cl => {
        const isNoise = cl.length === 1;
        cl.forEach(c => conceptCluster.set(c, isNoise ? -1 : realCnt));
        if (!isNoise) realCnt++;
    });

    // Large datasets → single colorscale trace (much faster Plotly render)
    if (useWebGL || realCnt > 30) {
        const x = [], y = [], text = [], color = [], customdata = [];
        concepts.forEach((c, i) => {
            x.push(xy[i][0]); y.push(xy[i][1]);
            text.push(showLabels ? c : '');
            customdata.push(c);
            color.push(conceptCluster.get(c));
        });
        Plotly.newPlot('plot-container', [{
            x, y, text, customdata,
            mode: showLabels ? 'markers+text' : 'markers',
            type: traceType,
            textposition: 'top center',
            textfont: { size: 10 },
            hovertemplate: '<b>%{customdata}</b><br>cluster id: %{marker.color}<extra></extra>',
            marker: {
                size: n > 500 ? 5 : n > 200 ? 7 : 9,
                color,
                colorscale: 'Rainbow',
                showscale: true,
                colorbar: { title: 'Cluster ID', thickness: 14, len: 0.7 },
                opacity: 0.85,
                line: { width: 0 }
            }
        }], buildLayout(method, params, n), { responsive: true });
    } else {
        // Per-cluster named traces (rich legend for small-medium datasets)
        const traces = [];
        let clNum = 0;
        clusters.forEach(cl => {
            const isNoise = cl.length === 1;
            const x = [], y = [], text = [], cd = [];
            cl.forEach(c => {
                const i = concepts.indexOf(c);
                x.push(xy[i][0]); y.push(xy[i][1]);
                text.push(c); cd.push(c);
            });
            traces.push({
                x, y, text, customdata: cd,
                mode: showLabels ? 'markers+text' : 'markers',
                type: traceType,
                name: isNoise ? `Noise (${cl.length})` : `Cluster ${++clNum} · ${cl.length}`,
                textposition: 'top center',
                textfont: { size: 10 },
                hovertemplate: '<b>%{customdata}</b><extra>%{fullData.name}</extra>',
                marker: {
                    size: isNoise ? 7 : 11,
                    opacity: isNoise ? 0.4 : 0.9,
                    line: { width: isNoise ? 0 : 1, color: 'white' }
                }
            });
        });
        Plotly.newPlot('plot-container', traces, buildLayout(method, params, n), { responsive: true });
    }
}

function buildLayout(method, params, n) {
    const methodLabel = method === 'hdbscan' ? 'HDBSCAN' : 'Pairwise Threshold';
    const paramStr    = method === 'hdbscan'
        ? `ε=${params.eps}  min_cluster=${params.mcs}  min_samples=${params.ms}  umap_nn=${params.nn}  min_dist=${params.md}`
        : `threshold=${params.threshold}`;
    return {
        title: {
            text: `UMAP 2D · ${methodLabel} · ${n} concepts<br><sub>${paramStr}</sub>`,
            font: { size: 14 }
        },
        hovermode: 'closest',
        showlegend: n <= 200,
        legend: { orientation: 'h', y: -0.15, font: { size: 11 } },
        xaxis: { title: 'UMAP 1', zeroline: false, showgrid: false },
        yaxis: { title: 'UMAP 2', zeroline: false, showgrid: false },
        margin: { t: 75, l: 45, r: 20, b: n > 30 ? 90 : 40 },
        paper_bgcolor: '#f8fafc',
        plot_bgcolor:  '#f8fafc'
    };
}

// ─── Similarity Matrix ────────────────────────────────────────────────────────
function renderMatrix(concepts, simMatrix) {
    const n = concepts.length;
    matrixWarn.style.display = 'none';
    document.getElementById('matrix-container').innerHTML = '';

    if (n > MATRIX_THRESHOLD) {
        matrixWarn.style.display = '';
        matrixWarn.innerHTML = `<p>&#9888; Matrix hidden for <strong>${n}</strong> concepts (limit: ${MATRIX_THRESHOLD}). Too large to render interactively — export the JSON report instead.</p>`;
        return;
    }

    const z = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (__, j) => +simMatrix[i][j].toFixed(3))
    );
    const tickfont = { size: n > 80 ? 7 : n > 40 ? 9 : 11 };
    const lMargin  = Math.min(220, 8 * Math.max(...concepts.map(c => c.length)));

    Plotly.newPlot('matrix-container', [{
        z, x: concepts, y: concepts,
        type: 'heatmap',
        colorscale: 'RdYlGn',
        zmin: -1, zmax: 1,
        hovertemplate: '%{y} ↔ %{x}<br>similarity: %{z:.3f}<extra></extra>'
    }], {
        title: `Cosine Similarity Matrix (${n}×${n})`,
        margin: { t: 50, l: lMargin, r: 20, b: 160 },
        xaxis: { tickangle: -50, tickfont },
        yaxis: { autorange: 'reversed', tickfont },
        paper_bgcolor: '#f8fafc'
    }, { responsive: true });
}

// ─── Data Report ──────────────────────────────────────────────────────────────
let _lastReport = null;

function renderReport(concepts, clusters, pairs, method, modelName, params) {
    const clustersDiv = document.getElementById('clusters-report');
    const pairsDiv    = document.getElementById('pairs-report');
    const matched = new Set(pairs.flatMap(p => [p.concept1, p.concept2]));
    const real  = clusters ? clusters.filter(c => c.length > 1) : [];
    const noise = clusters ? clusters.filter(c => c.length === 1).map(c => c[0]) : concepts.filter(c => !matched.has(c));

    const paramStr = method === 'hdbscan'
        ? `min_cluster_size = ${params.mcs}  ·  min_samples = ${params.ms}  ·  sel_eps = ${params.eps}  ·  umap_n_neighbors = ${params.nn}  ·  umap_min_dist = ${params.md}  ·  umap_n_components = ${params.nc}`
        : `similarity threshold = ${params.threshold}`;

    let html = `<div class="report-section">
        <h3>${clusters ? 'Clusters' : 'Pairwise scoring'} &nbsp;<small>${clusters ? 'HDBSCAN &middot; ' : ''}${modelName}</small></h3>
        <div class="param-pill">${paramStr}</div>
        <div class="cluster-summary">
            ${clusters
                ? `<span class="sum-badge">${real.length} cluster${real.length !== 1 ? 's' : ''}</span>
                   <span class="sum-badge">${real.reduce((s, c) => s + c.length, 0)} clustered</span>`
                : `<span class="sum-badge">${pairs.length} matching pair${pairs.length !== 1 ? 's' : ''}</span>`}
            <span class="sum-badge muted">${noise.length} ${clusters ? 'unclustered' : 'without a match'}</span>
        </div>`;
    if (!clusters) {
        html += '<p class="hint">Each pair is scored on its own. If A matches B and B matches C, A and C are a match only when they are listed as a pair.</p>';
    }

    real.forEach((cluster, i) => {
        html += `<div class="cluster-item">
            <div class="cluster-header">
                <span class="cluster-badge">C${i + 1}</span>
                <strong>${cluster.length} concept${cluster.length !== 1 ? 's' : ''}</strong>
            </div>
            <div class="concept-tags">${cluster.map(c => `<span class="concept-tag">${c}</span>`).join('')}</div>
        </div>`;
    });

    if (noise.length) {
        html += `<details class="noise-details">
            <summary>${clusters ? 'Unclustered / Noise' : 'Without a match'} (${noise.length})</summary>
            <div class="concept-tags">${noise.map(c => `<span class="concept-tag muted">${c}</span>`).join('')}</div>
        </details>`;
    }
    html += '</div>';
    clustersDiv.innerHTML = html;

    // Pairs (virtual list capped at 500 for performance)
    const MAX_SHOWN = 500;
    let pHtml = `<div class="report-section">
        <h3>${clusters ? 'Pairs in the Same Cluster' : 'Pairs Above Threshold'} &nbsp;<small>${pairs.length} total</small></h3>`;
    if (pairs.length === 0) {
        pHtml += `<p class="hint">No pairs found.${clusters ? '' : ' A lower threshold returns more pairs, but it is no longer the calibrated one.'}</p>`;
    } else {
        pHtml += '<div class="pairs-list">';
        pairs.slice(0, MAX_SHOWN).forEach(p => {
            const bar = Math.round(Math.max(0, p.similarity) * 100);
            pHtml += `<div class="pair-item">
                <span class="pair-names">${p.concept1} &harr; ${p.concept2}</span>
                <div class="sim-bar-wrap">
                    <div class="sim-bar" style="width:${bar}%"></div>
                    <span class="similarity-score">${p.similarity.toFixed(3)}</span>
                </div>
            </div>`;
        });
        pHtml += '</div>';
        if (pairs.length > MAX_SHOWN) {
            pHtml += `<p class="hint">Showing top ${MAX_SHOWN} of ${pairs.length}. Export JSON for the full list.</p>`;
        }
    }
    pHtml += '</div>';
    pairsDiv.innerHTML = pHtml;

    _lastReport = {
        method, model: modelName, params,
        ...(clusters
            ? { clusters: clusters.map((c, i) => ({ id: c.length > 1 ? `C${i + 1}` : 'noise', concepts: c })) }
            : { unmatched: noise }),
        pairs: pairs.map(p => ({ ...p, similarity: +p.similarity.toFixed(4) }))
    };
    exportBtn.style.display = '';
}

// ─── Export ───────────────────────────────────────────────────────────────────
exportBtn.addEventListener('click', () => {
    if (!_lastReport) return;
    const blob = new Blob([JSON.stringify(_lastReport, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `concept_clustering_${Date.now()}.json`;
    a.click();
});

// ─── Main pipeline ────────────────────────────────────────────────────────────
async function processConcepts() {
    const rawConcepts = conceptsInput.value.split('\n').map(c => c.trim()).filter(Boolean);
    if (rawConcepts.length < 2) { alert('Please enter at least 2 concepts.'); return; }

    const concepts  = [...new Set(rawConcepts)];
    const n         = concepts.length;
    const modelKey  = modelSelect.value;
    const modelInfo = MODEL_MAP[modelKey];
    const method    = currentMethod;

    // Read all hyperparameters
    const threshold = parseFloat(document.getElementById('threshold-input').value);
    const umapNN    = parseInt(document.getElementById('umap-nn').value, 10);
    const umapMD    = parseFloat(document.getElementById('umap-md').value);
    const umapNCraw = parseInt(document.getElementById('umap-nc').value, 10);
    const umapNC    = umapNCraw === 0 ? null : umapNCraw;
    const eps       = parseFloat(document.getElementById('eps-input').value);
    const mcs       = parseInt(document.getElementById('mcs-input').value, 10);
    const ms        = parseInt(document.getElementById('ms-input').value, 10);

    const paramSummary = method === 'hdbscan'
        ? { eps, mcs, ms, nn: umapNN, md: umapMD, nc: umapNC ?? 'None' }
        : { threshold };

    try {
        processBtn.disabled = true;
        showProgress(`Loading ${modelInfo.displayName}…`);

        // 1. Load embedding model
        setProgress(3, `Loading ${modelInfo.displayName}… (first run downloads about ${modelInfo.size})`);
        const extractor = await pipeline('feature-extraction', modelInfo.repo, { quantized: modelInfo.quantized });

        // 2. Embed all concepts with progress reporting
        const embeddings = [];
        for (let i = 0; i < n; i++) {
            setProgress(3 + Math.round((i / n) * 45), `Embedding ${i + 1}/${n}: "${concepts[i]}"`);
            const out = await extractor(concepts[i], { pooling: 'mean', normalize: false });
            embeddings.push(l2Normalize(Array.from(out.data)));
        }

        // 3. Build pairwise similarity matrix
        setProgress(48, `Building similarity matrix (${n}×${n})…`);
        const simMatrix = buildSimMatrix(embeddings, pct =>
            setProgress(48 + Math.round(pct * 12), `Similarity matrix ${Math.round(pct * 100)}%…`)
        );

        // 4. Cluster
        setProgress(62, 'Comparing concepts…');
        let clusters, pairs, preEmbeddings = null;

        if (method === 'hdbscan') {
            // Optional UMAP pre-reduction. Off by default: the calibrated setting uses the raw embeddings.
            if (umapNC && umapNC < embeddings[0].length) {
                setProgress(64, `UMAP pre-reduction → ${umapNC}D (nn=${umapNN}, min_dist=${umapMD})…`);
                try {
                    preEmbeddings = runUMAPSync(embeddings, umapNC, umapNN, umapMD);
                } catch (e) {
                    console.warn('UMAP pre-reduction failed, falling back to raw embeddings:', e);
                }
            }
            setProgress(70, `HDBSCAN (min_cluster=${mcs}, min_samples=${ms}, sel_eps=${eps})…`);
            ({ clusters, pairs } = clusterHDBSCAN(concepts, simMatrix, mcs, ms, eps, preEmbeddings));
        } else {
            setProgress(70, `Pairwise threshold (τ=${threshold})…`);
            pairs = scorePairs(concepts, simMatrix, threshold);
            clusters = null;   // pairwise scoring decides on pairs and forms no groups
        }

        // 5. UMAP 2D for visualization (always 2 components for display)
        setProgress(80, `UMAP 2D projection (${n} concepts)…`);
        let xy;
        try {
            xy = runUMAPSync(embeddings, 2, Math.min(umapNN, n - 1), umapMD);
        } catch (e) {
            console.warn('UMAP viz failed, using first 2 dims:', e);
            xy = embeddings.map(e => [e[0] ?? 0, e[1] ?? 0]);
        }

        // 6. Render all panels
        setProgress(92, 'Rendering…');
        renderVisualization(concepts, xy, clusters, pairs, method, paramSummary);
        renderMatrix(concepts, simMatrix);
        renderReport(concepts, clusters, pairs, method, modelInfo.displayName, paramSummary);

        const nReal = clusters ? clusters.filter(c => c.length > 1).length : 0;
        const clusterText = clusters ? `${nReal} cluster${nReal !== 1 ? 's' : ''} · ` : '';
        hideProgress(`Done · ${clusterText}${pairs.length} pair${pairs.length !== 1 ? 's' : ''} · ${n} concepts`);
    } catch (err) {
        console.error(err);
        hideProgress(`Error: ${err.message}`);
    } finally {
        processBtn.disabled = false;
    }
}

// ─── ELSST Hierarchy Lookup ────────────────────────────────────────────────────
// Pre-computed caches per model:
//   elsst_paths.json                      (shared metadata, original-case)
//   elsst_embeddings_<key>.bin            (raw Float32)
//   elsst_embeddings_<key>_l2.bin         (L2-normalized Float32)
//
// ELSST model registry — maps model keys to their Xenova browser models.
// dynamic: false → loads a pre-built .bin file
// dynamic: true  → computes embeddings in the browser, caches in IndexedDB
const ELSST_MODELS = {
    'allmpnet': { browser: 'Xenova/all-mpnet-base-v2', display: 'All-MPNet-Base-v2 (768d)', dynamic: false },
    'bge_base': { browser: 'Xenova/bge-base-en-v1.5',  display: 'BGE-Base-EN v1.5 (768d)', dynamic: false },
};

const ELSST_STRATEGIES = {
    'leaf':     { display: 'Leaf Only',     hint: 'Embeds only the leaf concept name — direct semantic match.' },
    'anchor':   { display: 'Leaf-Anchored', hint: 'Leaf prepended to the full path ("C: A > B > C") — emphasises leaf + hierarchy.' },
    'context':  { display: 'Contextual',    hint: 'Natural-language framing ("C is related to B, A") — good for free-text queries.' },
    'bracket':  { display: 'Bracketed',     hint: 'Leaf with parents in brackets ("C (B, A)") — disambiguation-focused.' },
    'enriched': { display: 'Enriched ★',    hint: 'Leaf + alternative labels + scope note + path — best semantic coverage for free-text queries.' },
};

// ─── Strategy text builder (mirrors Python build_elsst_cache.strategy_text) ──
// Produces the same text that was embedded when building a pre-computed .bin.
function getStrategyText(entry, stratKey) {
    const leaf      = entry.leaf.toLowerCase();
    const pathLower = entry.path.toLowerCase();
    const parts     = pathLower.split('>').map(p => p.trim());
    const parents   = parts.slice(0, -1);   // everything except the leaf
    const alts      = (entry.alt_labels || []).map(a => a.toLowerCase());
    const scope     = (entry.scope_note || '').trim().toLowerCase();
    switch (stratKey) {
        case 'leaf':     return leaf;
        case 'anchor':   return `${leaf}: ${pathLower}`;
        case 'context':  return parents.length
            ? `${leaf} is related to ${[...parents].reverse().join(', ')}`
            : leaf;
        case 'bracket':  return parents.length
            ? `${leaf} (${[...parents].reverse().join(', ')})`
            : leaf;
        case 'enriched': {
            const outParts = [leaf];
            if (alts.length)  outParts.push(alts.join('; '));
            if (scope)        outParts.push(scope);
            outParts.push(pathLower);
            return outParts.join('. ');
        }
        default:         return pathLower;
    }
}

// ─── IndexedDB helpers for dynamic model caching ──────────────────────────────
function _openElsstDB() {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open('ElsstEmbeddingsDB', 1);
        req.onupgradeneeded = e => e.target.result.createObjectStore('caches', { keyPath: 'key' });
        req.onsuccess  = e  => resolve(e.target.result);
        req.onerror    = () => reject(req.error);
    });
}
async function _idbGet(key) {
    const db = await _openElsstDB();
    return new Promise((resolve, reject) => {
        const req = db.transaction('caches', 'readonly').objectStore('caches').get(key);
        req.onsuccess = () => resolve(req.result?.data ?? null);
        req.onerror   = () => reject(req.error);
    });
}
async function _idbSet(key, data) {
    const db = await _openElsstDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction('caches', 'readwrite');
        tx.objectStore('caches').put({ key, data });
        tx.oncomplete = resolve;
        tx.onerror    = () => reject(tx.error);
    });
}

// Cache store: { '<key>_raw': ..., '<key>_l2': ..., paths: [...] }
const elsstCacheStore = { paths: null };
let elsstPathsLoaded = false;

async function loadElsstCache() {
    const modelKey  = elsstModelSel.value;
    const stratKey  = elsstStratSel.value;
    const modelInfo = ELSST_MODELS[modelKey];
    const cacheKey  = `${modelKey}_${stratKey}_l2`;

    // Update strategy hint
    if (strategyHint && ELSST_STRATEGIES[stratKey]) {
        strategyHint.textContent = ELSST_STRATEGIES[stratKey].hint;
    }

    // Already in memory?
    if (elsstCacheStore[cacheKey] && elsstPathsLoaded) {
        const c = elsstCacheStore[cacheKey];
        elsstCacheSt.textContent = `Cache ready: ${c.n} paths · ${modelInfo.display} · ${ELSST_STRATEGIES[stratKey].display} · L2-normalized`;
        return;
    }

    elsstCacheSt.textContent = 'Loading ELSST paths…';
    try {
        // Load shared paths JSON once
        if (!elsstPathsLoaded) {
            const jsonResp = await fetch('elsst_paths.json');
            if (!jsonResp.ok) throw new Error('elsst_paths.json not found. Run build_elsst_cache.py first.');
            elsstCacheStore.paths = await jsonResp.json();
            elsstPathsLoaded = true;
        }
        const paths = elsstCacheStore.paths;

        if (!modelInfo.dynamic) {
            // ── Static pre-built .bin file ────────────────────────────────────
            const binFile = `elsst_embeddings_${modelKey}_${stratKey}_l2.bin`;
            elsstCacheSt.textContent = `Loading ${binFile}…`;
            const binResp = await fetch(binFile);
            if (!binResp.ok) throw new Error(`${binFile} not found. Run build_elsst_cache.py first.`);

            const buf  = await binResp.arrayBuffer();
            const hdr  = new Uint32Array(buf, 0, 2);
            const n    = hdr[0];
            const dim  = hdr[1];
            const raw  = new Float32Array(buf, 8);
            const embeddings = [];
            for (let i = 0; i < n; i++) embeddings.push(raw.subarray(i * dim, (i + 1) * dim));

            elsstCacheStore[cacheKey] = { embeddings, dim, n };
            elsstCacheSt.textContent = `Cache ready: ${n} paths · ${modelInfo.display} · ${ELSST_STRATEGIES[stratKey].display} · L2-normalized`;

        } else {
            // ── Dynamic: check IndexedDB first, else compute in browser ──────
            const idbKey = `elsst_${cacheKey}`;
            elsstCacheSt.textContent = `Checking local IndexedDB for ${modelInfo.display}…`;

            const stored = await _idbGet(idbKey);
            if (stored) {
                const { n, dim, buffer } = stored;
                const embeddings = [];
                for (let i = 0; i < n; i++) embeddings.push(buffer.subarray(i * dim, (i + 1) * dim));
                elsstCacheStore[cacheKey] = { embeddings, dim, n };
                elsstCacheSt.textContent = `Cache ready (cached locally): ${n} paths · ${modelInfo.display} · ${ELSST_STRATEGIES[stratKey].display}`;
                return;
            }

            // Nothing cached — compute now (first use only)
            elsstCacheSt.textContent = `Loading ${modelInfo.display} — first use builds an embedding cache (~${paths.length} paths). This may take several minutes…`;
            const extractor = await pipeline('feature-extraction', modelInfo.browser);

            const n = paths.length;
            let dim = null;
            const flat = [];   // collect as regular arrays then pack into Float32Array

            for (let i = 0; i < n; i++) {
                if (i % 50 === 0) {
                    elsstCacheSt.textContent = `Building cache: ${i}/${n} paths · ${modelInfo.display} (${ELSST_STRATEGIES[stratKey].display})…`;
                }
                const text = getStrategyText(paths[i], stratKey);
                const out  = await extractor(text, { pooling: 'mean', normalize: false });
                const emb  = l2Normalize(Array.from(out.data));
                if (dim === null) dim = emb.length;
                for (const v of emb) flat.push(v);
            }

            // Store as flat Float32Array in IndexedDB
            const buffer = new Float32Array(flat);
            await _idbSet(idbKey, { n, dim, buffer });

            // Also keep in memory as subarray refs
            const embeddings = [];
            for (let i = 0; i < n; i++) embeddings.push(buffer.subarray(i * dim, (i + 1) * dim));
            elsstCacheStore[cacheKey] = { embeddings, dim, n };
            elsstCacheSt.textContent = `Cache ready (built & saved): ${n} paths · ${modelInfo.display} · ${ELSST_STRATEGIES[stratKey].display}`;
        }
    } catch (err) {
        elsstCacheSt.textContent = `Error: ${err.message}`;
        console.error('ELSST cache load error:', err);
    }
}

// Reload cache when model or strategy changes
elsstModelSel.addEventListener('change', () => loadElsstCache());
elsstStratSel.addEventListener('change', () => loadElsstCache());

// ─── Query preprocessing ──────────────────────────────────────────────────────
// Remove functional / grammar words that add no semantic value when matching
// against taxonomy-style concept labels, while PRESERVING:
//   • polarity words (not, no, never, decline, loss, …)
//   • degree modifiers (very, sharply, highly, …)
//   • content nouns, verbs, adjectives
const ELSST_STOPWORDS = new Set([
    // articles
    'a', 'an', 'the',
    // pronouns
    'i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves',
    'you', 'your', 'yours', 'yourself', 'yourselves',
    'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
    'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
    // copulas / light auxiliaries
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
    'has', 'have', 'had', 'having',
    'do', 'does', 'did',
    'will', 'shall', 'would', 'should', 'could', 'might', 'may', 'can',
    // prepositions / conjunctions
    'of', 'in', 'to', 'for', 'with', 'on', 'at', 'from', 'by', 'about',
    'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'between', 'under', 'along', 'until', 'upon', 'toward', 'towards',
    'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either', 'neither',
    // demonstratives / existentials
    'this', 'that', 'these', 'those', 'there', 'here',
    // relative / interrogative
    'who', 'whom', 'whose', 'which', 'what', 'where', 'when', 'how',
    // misc function words
    'also', 'just', 'then', 'than', 'such', 'own', 'same',
    'each', 'every', 'any', 'some', 'other', 'another',
    // contractions (after lowercasing the apostrophe often stays)
    "'s", "'re", "'ve", "'ll", "'d", "'m",
]);

// Words we explicitly KEEP even if they look short / common.
// Covers polarity, negation, intensity, and direction.
const PRESERVE_WORDS = new Set([
    'not', 'no', 'nor', 'never', 'none', 'nothing', 'nowhere', 'neither',
    'without', 'against', 'lack', 'loss', 'fail', 'failed', 'failure',
    'decline', 'declined', 'declining', 'decrease', 'decreased',
    'drop', 'dropped', 'fall', 'fell', 'fallen', 'reduce', 'reduced',
    'low', 'lower', 'lowest', 'less', 'fewer', 'poor', 'poorly', 'weak',
    'negative', 'negatively', 'bad', 'badly', 'worse', 'worst',
    'high', 'higher', 'highest', 'increase', 'increased', 'rise', 'risen',
    'more', 'most', 'better', 'best', 'good', 'well', 'strong', 'strongly',
    'positive', 'positively',
    'very', 'sharply', 'rapidly', 'significantly', 'extremely', 'highly',
    'slightly', 'gradually', 'steadily', 'dramatically', 'severely',
]);

function preprocessQuery(raw) {
    // 1. Lowercase
    let text = raw.toLowerCase();
    // 2. Remove possessive 's and common contractions
    text = text.replace(/\b(\w+)'s\b/g, '$1');
    text = text.replace(/n't\b/g, ' not');
    text = text.replace(/['\u2018\u2019\u2032]/g, "'");
    // 3. Strip non-alpha chars (keep spaces and hyphens)
    text = text.replace(/[^a-z\s-]/g, ' ');
    // 4. Tokenize
    const tokens = text.split(/\s+/).filter(Boolean);
    // 5. Remove stopwords, but preserve polarity / semantic words
    const cleaned = tokens.filter(t =>
        PRESERVE_WORDS.has(t) || !ELSST_STOPWORDS.has(t)
    );
    // 6. If everything was stripped, fall back to original tokens
    return cleaned.length > 0 ? cleaned.join(' ') : tokens.join(' ');
}

function elsstDotProduct(a, b) {
    let d = 0;
    for (let i = 0; i < a.length; i++) d += a[i] * b[i];
    return d;
}

function elsstCosineSim(a, b) {
    let dot = 0, normA = 0, normB = 0;
    for (let i = 0; i < a.length; i++) {
        dot   += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    return dot / (Math.sqrt(normA) * Math.sqrt(normB) + 1e-10);
}

async function searchELSST() {
    const rawQuery = elsstQuery.value.trim();
    if (!rawQuery) { alert('Please enter a query term.'); return; }
    const queryRaw = rawQuery.toLowerCase();       // original for cross-encoder
    const query  = preprocessQuery(rawQuery);     // stopword-cleaned for bi-encoder (leaf/anchor/context/bracket)
    // For 'enriched' strategy the corpus has long rich text; use raw query for better asymmetric retrieval.
    const biencQuery = elsstStratSel.value === 'enriched' ? queryRaw : query;
    console.log(`[ELSST] raw: "${queryRaw}"  cleaned: "${query}"  bienc: "${biencQuery}"`);
    const topK   = parseInt(document.getElementById('topk-input').value, 10);
    const modelKey = elsstModelSel.value;
    const stratKey = elsstStratSel.value;
    const suffix = '_l2';
    const cacheKey = `${modelKey}_${stratKey}${suffix}`;

    try {
        elsstBtn.disabled = true;
        showProgress('Loading ELSST cache…');
        await loadElsstCache();
        const cache = elsstCacheStore[cacheKey];
        if (!cache) throw new Error('ELSST cache not available.');
        const paths = elsstCacheStore.paths;

        // Embed query using the same browser model as the cache expects
        const browserModel = ELSST_MODELS[modelKey].browser;
        setProgress(20, `Loading ${ELSST_MODELS[modelKey].display}…`);
        const extractor = await pipeline('feature-extraction', browserModel);

        setProgress(40, `Embedding query: "${biencQuery}"…`);
        const out = await extractor(biencQuery, { pooling: 'mean', normalize: false });
        let queryEmb = l2Normalize(Array.from(out.data));

        const useRerank = rerankToggle.checked;
        // Enforce pool >= topK at search time (sliders also enforce this)
        const poolRaw = parseInt(document.getElementById('pool-input').value, 10);
        const poolSize = useRerank ? Math.max(poolRaw, topK) : topK;

        // Compute similarity against all cached path embeddings
        // Both query and cache are L2-normalized → dot product = cosine similarity
        setProgress(60, `Stage 1: comparing against ${cache.n} paths…`);
        const scores = [];
        for (let i = 0; i < cache.n; i++) {
            scores.push({
                idx: i,
                similarity: elsstDotProduct(queryEmb, cache.embeddings[i])
            });
        }

        // Sort descending
        scores.sort((a, b) => b.similarity - a.similarity);

        // ── Stage 1: Deduplicate by leaf, collect poolSize best bi-encoder hits ──
        const seenLeaves = new Set();
        let deduped = [];
        for (const s of scores) {
            const leaf = paths[s.idx].leaf;
            if (!seenLeaves.has(leaf)) {
                seenLeaves.add(leaf);
                deduped.push(s);
            }
            if (deduped.length >= poolSize) break;
        }

        // ── Stage 2: Cross-Encoder Re-ranking ────────────────────────────
        if (useRerank && deduped.length > 1) {
            setProgress(70, `Loading cross-encoder (${deduped.length} candidates)…`);
            if (!window._rerankTokenizer) {
                window._rerankTokenizer = await AutoTokenizer.from_pretrained('Xenova/ms-marco-MiniLM-L-6-v2');
                window._rerankModel     = await AutoModelForSequenceClassification.from_pretrained('Xenova/ms-marco-MiniLM-L-6-v2');
            }
            const rrTokenizer = window._rerankTokenizer;
            const rrModel     = window._rerankModel;

            setProgress(82, `Stage 2: re-ranking ${deduped.length} candidates…`);
            // Cross-encoder passage: use enriched text (leaf + altLabels + scopeNote + path)
            // so the model has maximum context to judge relevance, regardless of bi-encoder strategy.
            for (let pi = 0; pi < deduped.length; pi++) {
                const entry   = paths[deduped[pi].idx];
                // Build enriched passage text for cross-encoder
                const passageParts = [entry.leaf.toLowerCase()];
                const alts = (entry.alt_labels || []).filter(Boolean);
                if (alts.length) passageParts.push(alts.join('; ').toLowerCase());
                const sn = (entry.scope_note || '').trim();
                if (sn) passageParts.push(sn.toLowerCase());
                passageParts.push(entry.path.toLowerCase());
                const passage = passageParts.join('. ');
                const inputs  = rrTokenizer(queryRaw, {
                    text_pair:  passage,
                    padding:    true,
                    truncation: true,
                });
                const { logits } = await rrModel(inputs);
                const rawLogit = logits.data[0];
                deduped[pi].biencScore  = deduped[pi].similarity;
                deduped[pi].rerankLogit = rawLogit;              // raw logit for ranking
                deduped[pi].rerankScore = 1 / (1 + Math.exp(-rawLogit)); // sigmoid for display
            }
            console.log('[ELSST rerank]', deduped.map(r =>
                `${paths[r.idx].leaf}: logit=${r.rerankLogit.toFixed(3)} sig=${r.rerankScore.toFixed(4)} bienc=${r.biencScore.toFixed(4)}`
            ));
            // Re-order by raw logit (higher = more relevant)
            deduped.sort((a, b) => b.rerankLogit - a.rerankLogit);
        }

        // Slice to the final requested top-K
        deduped = deduped.slice(0, topK);

        setProgress(90, 'Rendering results…');
        renderElsstResults(rawQuery, biencQuery, deduped, topK, poolSize, modelKey, stratKey, useRerank, paths, cache.n);

        // Switch to ELSST tab
        tabBtns.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        const elsstTabBtn = document.querySelector('.tab-btn[data-target="tab-elsst"]');
        if (elsstTabBtn) elsstTabBtn.classList.add('active');
        document.getElementById('tab-elsst').classList.add('active');

        hideProgress(`Done · Top ${deduped.length} matches for "${rawQuery}"`);
    } catch (err) {
        console.error(err);
        hideProgress(`Error: ${err.message}`);
    } finally {
        elsstBtn.disabled = false;
    }
}

function renderElsstResults(query, cleanedQuery, topResults, topK, poolSize, modelKey, stratKey, useRerank, paths, nPaths) {
    const modelName  = ELSST_MODELS[modelKey].display;
    const stratName  = ELSST_STRATEGIES[stratKey].display;
    const normLabel  = 'L2-normalized (cosine)';
    const rerankBadge = useRerank
        ? ` · <span class="rerank-badge">&#x2605; Cross-Encoder Re-ranked (pool ${poolSize} → top ${topK})</span>`
        : '';
    const cleanedNote = (cleanedQuery !== query.toLowerCase())
        ? `<div class="param-pill" style="margin-top:4px">Cleaned query: <strong>"${cleanedQuery}"</strong> (stopwords removed; polarity preserved)</div>`
        : '';

    let html = `<div class="report-section">
        <h3>ELSST Hierarchy Lookup &nbsp;<small>Query: "${query}" · Top ${topK}</small></h3>
        <div class="param-pill">Model: ${modelName} · Strategy: ${stratName} · ${nPaths} root→leaf paths · ${normLabel} · duplicates collapsed${rerankBadge}</div>
        ${cleanedNote}
        <div class="elsst-results-list">`;

    // When re-ranking, the ms-marco cross-encoder produces very negative logits
    // for short taxonomy labels (trained on web passages, not thesaurus terms).
    // Absolute sigmoid values near 0 are expected — the RANKING is meaningful.
    // Use min-max normalisation of raw logits for the sim-bar so relative
    // differences are visible; display the raw logit as the primary score.
    let logitMin = 0, logitRange = 1;
    if (useRerank && topResults.length > 1) {
        logitMin = Math.min(...topResults.map(r => r.rerankLogit));
        const logitMax = Math.max(...topResults.map(r => r.rerankLogit));
        logitRange = (logitMax - logitMin) || 1;
    }

    topResults.forEach((r, rank) => {
        const entry = paths[r.idx];
        const pathParts = entry.path.split(' > ');
        const leaf = pathParts[pathParts.length - 1];
        const parents = pathParts.slice(0, -1);

        let simPct, primaryLabel, scoreDetail;
        if (useRerank) {
            // Bar reflects relative rank within this candidate set
            simPct = Math.round(((r.rerankLogit - logitMin) / logitRange) * 100);
            primaryLabel = `logit ${r.rerankLogit.toFixed(2)}`;
            scoreDetail = `<div class="score-detail">` +
                `Cross-encoder logit: <strong>${r.rerankLogit.toFixed(3)}</strong>` +
                ` &nbsp;<span style="opacity:.65">(sigmoid&nbsp;${r.rerankScore.toFixed(4)}, bar&nbsp;is&nbsp;relative)</span>` +
                ` &nbsp;|&nbsp; Bi-encoder: ${r.biencScore.toFixed(4)}</div>`;
        } else {
            simPct = Math.round(Math.max(0, r.similarity) * 100);
            primaryLabel = r.similarity.toFixed(4);
            scoreDetail = '';
        }

        html += `<div class="elsst-result-card">
            <div class="elsst-rank">#${rank + 1}</div>
            <div class="elsst-result-body">
                <div class="elsst-leaf-name">${leaf}</div>
                <div class="elsst-path-breadcrumb">
                    ${parents.map(p => `<span class="elsst-bc-parent">${p}</span>`).join('<span class="elsst-bc-sep">›</span>')}
                    ${parents.length ? '<span class="elsst-bc-sep">›</span>' : ''}
                    <span class="elsst-bc-leaf">${leaf}</span>
                </div>
                <div class="sim-bar-wrap">
                    <div class="sim-bar" style="width:${simPct}%"></div>
                    <span class="similarity-score">${primaryLabel}</span>
                </div>
                ${scoreDetail}
            </div>
        </div>`;
    });

    html += '</div></div>';
    elsstResults.innerHTML = html;
}

// ─── Boot ─────────────────────────────────────────────────────────────────────
processBtn.addEventListener('click', processConcepts);
elsstBtn.addEventListener('click', searchELSST);

// Enter submits; Shift+Enter inserts newline in the textarea
elsstQuery.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); searchELSST(); }
});
