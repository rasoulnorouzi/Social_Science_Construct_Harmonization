"""
Check that the browser app gives the same pairs as the evaluated Python code.

Both sides get the same embeddings: the All-MPNet-Base-v2 vectors of the ELSST preferred
labels that ship with the app. Pairwise scoring is compared with above_threshold() and
clustering with run_hdbscan_clustering(), the functions behind the results in the paper.

Run from the repository root (needs Node 18 or newer):
    python tests/web_app/compare_with_python.py
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import model_utils_clustering as clustering
from scripts import model_utils_shared as shared
from scripts.config import BEST_CLUSTERING_PARAMS, BEST_PAIRWISE_THRESHOLDS, SEED

MODEL = "all-mpnet-base-v2"
LIST_SIZES = {5: 40, 10: 60, 30: 60, 100: 30, 300: 5}   # list length: number of random lists


def pairs_of(mask, idx1, idx2):
    mask = np.asarray(mask, dtype=bool)
    return set(zip(idx1[mask].tolist(), idx2[mask].tolist()))


def main():
    path = ROOT / "web-concept-clustering" / "elsst_embeddings_allmpnet_leaf_l2.bin"
    n_labels, dim = np.fromfile(path, "<u4", count=2)
    vectors = np.fromfile(path, "<f4", offset=8).reshape(n_labels, dim)

    threshold = BEST_PAIRWISE_THRESHOLDS[MODEL]
    params = BEST_CLUSTERING_PARAMS[MODEL]
    size, samples = params["min_cluster_size"], params["min_samples"]

    rng = random.Random(SEED)
    lists = [rng.sample(range(n_labels), n) for n, k in LIST_SIZES.items() for _ in range(k)]
    lists.append(list(range(n_labels)))                  # all labels at once
    repeated = rng.sample(range(n_labels), 20)
    lists.append(repeated + repeated[:5])                # identical vectors, distance 0

    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps([
            {"embeddings": vectors[ids].astype(float).tolist(), "threshold": threshold,
             "minClusterSize": size, "minSamples": samples} for ids in lists]))
        subprocess.run(["node", str(Path(__file__).with_name("run_app_code.mjs")), str(source), str(target)],
                       check=True)
        app = json.loads(target.read_text())

    failures = 0
    for ids, result in zip(lists, app):
        x = shared.normalize(vectors[ids], norm="l2", axis=1).astype(np.float64)
        idx1, idx2 = np.triu_indices(len(ids), k=1)
        similarity = shared.pair_values(shared.cosine_matrix(x), idx1, idx2)
        labels = clustering.run_hdbscan_clustering(x, size, samples)
        expected = {
            "pairwise": pairs_of(shared.above_threshold(similarity, threshold), idx1, idx2),
            "hdbscan": pairs_of(shared.same_cluster(labels, idx1, idx2), idx1, idx2),
        }
        for technique, pairs in expected.items():
            found = {tuple(p) for p in result[technique]}
            if found != pairs:
                failures += 1
                print(f"DIFFERENT {technique}, {len(ids)} labels: "
                      f"app {len(found)}, Python {len(pairs)}, both {len(found & pairs)}")
    print(f"{len(lists)} lists, 2 techniques, {failures} differences")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
