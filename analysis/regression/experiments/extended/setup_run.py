import os
import sys
import hashlib
from pathlib import Path

for variable in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "original"
sys.path.insert(0, str(PREV))
PROTOCOLS = {
    "bike": "year_pool",
    "wine": "red_to_white",
    "seoul": "winter_to_summer",
    "concrete": "young_to_old",
}


def target_pool(dataset, rep):
    from realdata import load, indices, rng_for

    features, labels, meta = load(dataset)
    protocol = PROTOCOLS[dataset]
    src, pool, test = indices(labels, meta, protocol, rng_for("E7", rep, dataset, protocol))
    assert len(np.unique(np.r_[src, pool, test])) == len(src) + len(pool) + len(test)
    checksum = hashlib.sha256(b"RF256_minleaf2_source_v1")
    for array in [features[src], labels[src], features[pool], features[test]]:
        checksum.update(str(array.shape).encode())
        checksum.update(np.ascontiguousarray(array).tobytes())
    checksum.update(str(rep + 739).encode())
    from realdata import source_predictions

    base, frozen = source_predictions(
        features[src], labels[src], features[pool], features[test], rep + 739
    )
    return (
        features[pool],
        labels[pool],
        base,
        features[test],
        labels[test],
        frozen,
        checksum.hexdigest(),
    )


def subset(data, budget):
    features, labels, base, xt, yt, frozen, checksum = data
    half = len(labels) // 2
    fit = half * budget // 100
    cal = (len(labels) - half) * budget // 100
    chosen = np.r_[:fit, half : half + cal]
    return features[chosen], labels[chosen], base[chosen], xt, yt, frozen, fit, checksum
