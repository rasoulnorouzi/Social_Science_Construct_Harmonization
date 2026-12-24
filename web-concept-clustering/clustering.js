// Pairwise scoring and HDBSCAN, the two evaluated techniques that the app offers.
// No DOM access, so that tests/web_app/ can run this file in Node.

// ─── Math helpers ─────────────────────────────────────────────────────────────
export function l2Normalize(vec) {
    let norm = 0;
    for (const v of vec) norm += v * v;
    norm = Math.sqrt(norm);
    return norm === 0 ? vec.slice() : vec.map(v => v / norm);
}

export function dotProduct(a, b) {
    let d = 0;
    for (let i = 0; i < a.length; i++) d += a[i] * b[i];
    return d;
}

// Build similarity matrix (double precision, as HDBSCAN in the paper runs on float64)
export function buildSimMatrix(embeddings, onProgress) {
    const n = embeddings.length;
    const sim = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
        sim[i][i] = 1;
        for (let j = i + 1; j < n; j++) {
            const s = Math.max(-1, Math.min(1, dotProduct(embeddings[i], embeddings[j])));
            sim[i][j] = s;
            sim[j][i] = s;
        }
        if (onProgress && i % 50 === 0) onProgress(i / n);
    }
    return sim;
}

// ─── Pairwise scoring ─────────────────────────────────────────────────────────
// Each pair is decided on its own: a match when similarity > threshold, as in
// scripts/model_utils_pairwise.py. Pairs are not merged into groups, because
// A–B and B–C above the threshold do not make A–C a match.
export function scorePairs(concepts, simMatrix, threshold) {
    const n = concepts.length;
    const pairs = [];
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            const s = simMatrix[i][j];
            if (s > threshold) pairs.push({ concept1: concepts[i], concept2: concepts[j], similarity: s });
        }
    }
    pairs.sort((a, b) => b.similarity - a.similarity);
    return pairs;
}

// ─── True HDBSCAN ────────────────────────────────────────────────────────────
// Algorithm: mutual reachability distances → Prim MST → single-linkage
//            → condensed tree (minClusterSize) → EOM stability extraction
// Fully independent of pairwise parameters.
// Gives the same clusters as sklearn.cluster.HDBSCAN with its defaults (EOM,
// allow_single_cluster=False), which the paper evaluates. tests/web_app/ checks this.
// Parameters:
//   minSamples          = core distance neighbour count (sklearn convention)
//   minClusterSize      = smallest acceptable cluster in condensed tree
//   clusterSelectionEps = optional density floor for cluster selection (0 = pure EOM)
//   preEmbeddings       = optional UMAP-reduced coords (Euclidean dist); else cosine dist
export function clusterHDBSCAN(concepts, simMatrix, minClusterSize, minSamples, clusterSelectionEps, preEmbeddings) {
    const n = concepts.length;
    if (n < 2) return { clusters: concepts.map(c => [c]), pairs: [] };

    // ── Build pairwise distance matrix ────────────────────────────────────
    const dist = Array.from({ length: n }, (_, i) => {
        const row = new Float64Array(n);
        for (let j = 0; j < n; j++) {
            if (i === j) { row[j] = 0; continue; }
            if (preEmbeddings) {
                let d = 0;
                for (let k = 0; k < preEmbeddings[i].length; k++) {
                    const diff = preEmbeddings[i][k] - preEmbeddings[j][k];
                    d += diff * diff;
                }
                row[j] = Math.sqrt(d);
            } else {
                row[j] = Math.max(0, 1 - simMatrix[i][j]); // cosine distance [0,2]
            }
        }
        return row;
    });

    // ── 1. Core distances (sklearn convention: kth neighbor including self) ─
    // coreDist[i] = distance to the (minSamples-1)-th nearest non-self neighbor
    // i.e. sorted dist row (self=0 at index 0), coreDist = sorted[minSamples-1]
    const coreDist = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const sorted = Array.from(dist[i]).sort((a, b) => a - b);
        coreDist[i] = sorted[Math.min(minSamples - 1, n - 1)];
    }

    // ── 2. Minimum spanning tree on mutual reachability (Prim's O(n²)) ────
    // mrd(u,v) = max(coreDist[u], coreDist[v], dist[u][v])
    const inMST = new Uint8Array(n);
    const key   = new Float64Array(n).fill(Infinity);
    key[0] = 0;
    let prev = -1;
    const mstEdges = [];
    for (let iter = 0; iter < n; iter++) {
        let u = -1;
        for (let i = 0; i < n; i++) if (!inMST[i] && (u < 0 || key[i] < key[u])) u = i;
        inMST[u] = 1;
        // Link to the previously added node, as sklearn does. The components at every
        // distance are the same as with the true MST parent, and ties merge alike.
        if (prev >= 0) mstEdges.push({ u: prev, v: u, w: key[u] });
        prev = u;
        for (let v = 0; v < n; v++) {
            if (inMST[v]) continue;
            const mrd = Math.max(coreDist[u], coreDist[v], dist[u][v]);
            if (mrd < key[v]) key[v] = mrd;
        }
    }
    mstEdges.sort((a, b) => a.w - b.w); // ascending weight = increasing merge distance

    // ── 3. Single-linkage dendrogram via union-find ────────────────────────
    const uf = Array.from({ length: 2 * n }, (_, i) => i);
    const sz = new Int32Array(2 * n).fill(1);
    function find(x) { while (uf[x] !== x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; }
    let nextNode = n;
    const dendCh = new Map(); // dendNode → { left, right, lambda, szL, szR }
    for (const { u, v, w } of mstEdges) {
        const ru = find(u), rv = find(v);
        if (ru === rv) continue;
        const szL = sz[ru], szR = sz[rv];
        const nd  = nextNode++;
        sz[nd] = szL + szR;
        uf[ru] = nd; uf[rv] = nd;
        dendCh.set(nd, { left: ru, right: rv, lambda: w > 0 ? 1.0 / w : 1e9, szL, szR });
    }
    const dendRoot = nextNode - 1;
    if (dendRoot < n) return { clusters: concepts.map(c => [c]), pairs: [] };

    // ── 4. Condensed tree traversal ───────────────────────────────────────
    // KEY FIX: when only ONE side ≥ minClusterSize → same condensed cluster
    // CONTINUES (birth unchanged); do NOT create a new condensed node.
    // Only a REAL SPLIT (both ≥ minClusterSize) births two new clusters.
    // nodeCluster[i] for i < n tracks which condensed cluster leaf i belongs to.

    const nodeCluster = new Int32Array(n).fill(-1);  // leaf → condensed cluster id

    // Per-condensed-cluster tables
    const clStability = [];   // accumulated EOM stability
    const clBirth     = [];   // birth lambda of this condensed cluster
    const clParentCl  = [];   // parent condensed cluster index (-1 = none)
    const clChildCl   = [];   // child condensed cluster indices (only real splits)

    function newCluster(birth, parent) {
        const ci = clStability.length;
        clStability.push(0); clBirth.push(birth);
        clParentCl.push(parent); clChildCl.push([]);
        return ci;
    }

    // Iterative leaf collector (avoids call-stack overflow for large n)
    function getLeaves(dendNode) {
        if (dendNode < n) return [dendNode];
        const stack = [dendNode], result = [];
        while (stack.length) {
            const cur = stack.pop();
            if (cur < n) { result.push(cur); continue; }
            const m = dendCh.get(cur);
            if (m) { stack.push(m.left, m.right); }
        }
        return result;
    }

    // condenseFrom: dendNode ∈ single-linkage tree, ci = current condensed cluster,
    // clusterBirth = lambda at which ci was born (used for stability accumulation).
    function condenseFrom(dendNode, ci, clusterBirth) {
        if (dendNode < n) {
            // Raw leaf — permanently belongs to condensed cluster ci
            nodeCluster[dendNode] = ci;
            return;
        }
        const m = dendCh.get(dendNode);
        if (!m) { nodeCluster[dendNode] = ci; return; }
        const { left, right, lambda, szL, szR } = m;
        const leftBig  = szL >= minClusterSize;
        const rightBig = szR >= minClusterSize;

        if (leftBig && rightBig) {
            // ── Real split → two new condensed clusters born at this lambda ──
            // All points leave ci here, so they count towards its stability.
            clStability[ci] += (szL + szR) * (lambda - clusterBirth);
            const cL = newCluster(lambda, ci);
            const cR = newCluster(lambda, ci);
            clChildCl[ci].push(cL, cR);
            condenseFrom(left,  cL, lambda);
            condenseFrom(right, cR, lambda);

        } else if (leftBig) {
            // Right too small → right points fall OUT of ci at this lambda.
            // They are still members of ci (their fall-out lambda = lambda here).
            const fallen = getLeaves(right);
            clStability[ci] += fallen.length * (lambda - clusterBirth);
            for (const leaf of fallen) nodeCluster[leaf] = ci; // track membership
            // Left continues as THE SAME cluster ci (birth unchanged)
            condenseFrom(left, ci, clusterBirth);

        } else if (rightBig) {
            // Left too small → left points fall out
            const fallen = getLeaves(left);
            clStability[ci] += fallen.length * (lambda - clusterBirth);
            for (const leaf of fallen) nodeCluster[leaf] = ci; // track membership
            condenseFrom(right, ci, clusterBirth);

        } else {
            // Both too small → cluster ci ends here; all remaining points fall out
            const allLeaves = getLeaves(dendNode);
            clStability[ci] += allLeaves.length * (lambda - clusterBirth);
            for (const leaf of allLeaves) nodeCluster[leaf] = ci;
        }
    }

    const rootCl = newCluster(0, -1);
    condenseFrom(dendRoot, rootCl, 0);

    // ── 5. Excess-of-Mass cluster selection ──────────────────────────────
    const selectedCl = new Set();

    function selectEOM(ci) {
        if (clChildCl[ci].length === 0) {
            // Leaf condensed cluster (no further splits) → always candidate
            selectedCl.add(ci);
            return clStability[ci];
        }
        const childSum = clChildCl[ci].reduce((s, c) => s + selectEOM(c), 0);
        if (clStability[ci] >= childSum) {
            // This cluster beats its children → absorb them
            function deselAll(c) { selectedCl.delete(c); clChildCl[c].forEach(deselAll); }
            clChildCl[ci].forEach(deselAll);
            selectedCl.add(ci);
            return clStability[ci];
        }
        return childSum; // children win
    }
    // The root (all concepts in one cluster) is never a candidate: sklearn's
    // allow_single_cluster=False. Without a split, every concept is noise.
    clChildCl[rootCl].forEach(selectEOM);

    // Optional cluster_selection_epsilon: drop clusters born at too-low density
    if (clusterSelectionEps > 0) {
        const minLambda = 1.0 / clusterSelectionEps;
        for (const ci of [...selectedCl]) {
            if (clBirth[ci] < minLambda) selectedCl.delete(ci);
        }
    }

    // ── 6. Label leaf points ──────────────────────────────────────────────
    // Walk each leaf's condensed cluster ancestry to find the selected ancestor.
    // This correctly handles cases where a leaf's condensed cluster was not
    // selected but an ancestor was (e.g. root absorbs its children via EOM).
    function findSelected(ci) {
        let c = ci;
        while (c >= 0) { if (selectedCl.has(c)) return c; c = clParentCl[c]; }
        return -1;
    }

    const labels   = new Int32Array(n).fill(-1);
    const clIdxMap = new Map();   // selected condensed cluster → output integer label
    let   nextLabel = 0;

    for (let i = 0; i < n; i++) {
        const ci = nodeCluster[i];
        if (ci < 0) continue;
        const selCi = findSelected(ci);
        if (selCi < 0) continue;
        if (!clIdxMap.has(selCi)) clIdxMap.set(selCi, nextLabel++);
        labels[i] = clIdxMap.get(selCi);
    }

    // Enforce minClusterSize on final counts (safety net)
    const labelCounts = new Map();
    for (let i = 0; i < n; i++) if (labels[i] >= 0) labelCounts.set(labels[i], (labelCounts.get(labels[i]) || 0) + 1);
    for (let i = 0; i < n; i++) {
        if (labels[i] >= 0 && (labelCounts.get(labels[i]) || 0) < minClusterSize) labels[i] = -1;
    }

    // ── 7. Build output ───────────────────────────────────────────────────
    const clusterMap = new Map();
    for (let i = 0; i < n; i++) {
        const lbl = labels[i] >= 0 ? labels[i] : 'noise';
        if (!clusterMap.has(lbl)) clusterMap.set(lbl, []);
        clusterMap.get(lbl).push(concepts[i]);
    }
    const clusters = [];
    for (const [lbl, members] of clusterMap) { if (lbl !== 'noise') clusters.push(members); }
    const noise = clusterMap.get('noise') || [];
    for (const c of noise) clusters.push([c]);
    clusters.sort((a, b) => b.length - a.length);

    // Pairs: same-cluster concept pairs sorted by cosine similarity
    const pairs = [];
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            if (labels[i] >= 0 && labels[i] === labels[j]) {
                pairs.push({ concept1: concepts[i], concept2: concepts[j], similarity: simMatrix[i][j] });
            }
        }
    }
    pairs.sort((a, b) => b.similarity - a.similarity);
    return { clusters, pairs };
}
