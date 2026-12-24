// Runs the app's own pairwise and HDBSCAN code on embeddings from compare_with_python.py.
// Usage: node run_app_code.mjs <input.json> <output.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { l2Normalize, buildSimMatrix, scorePairs, clusterHDBSCAN } from '../../web-concept-clustering/clustering.js';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const toIndex = pairs => pairs.map(p => [p.concept1, p.concept2]);
const results = cases.map(({ embeddings, threshold, minClusterSize, minSamples }) => {
    const ids = embeddings.map((_, i) => i);
    const sim = buildSimMatrix(embeddings.map(l2Normalize));
    return {
        pairwise: toIndex(scorePairs(ids, sim, threshold)),
        hdbscan: toIndex(clusterHDBSCAN(ids, sim, minClusterSize, minSamples, 0, null).pairs)
    };
});
writeFileSync(process.argv[3], JSON.stringify(results));
