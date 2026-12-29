import json
import os
from pathlib import Path

import numpy as np

task = Path.cwd().name
records = json.loads((Path(os.environ["RAW_DIR"]) / (task + ".json")).read_text())
targets = np.load("labels.npy")
anchors = np.load("anchors.npy")
assert len(records["text"]) == len(targets) and len(targets) >= 900
assert np.load("mini.npy").shape == (len(targets), 384)
for seed in (17, 29, 43):
    values = np.full((len(targets), 5), np.nan)
    for shard in range({"yelp": 4, "yelp2": 3}.get(task, 1)):
        chunk = np.load(f"part_{seed}_{shard}.npz")
        rows = chunk["ids"]
        assert len(np.unique(rows)) == len(rows) and np.isnan(values[rows]).all()
        values[rows] = chunk["values"]
    assert np.isfinite(values).all() and (values >= 0).all()
    np.testing.assert_allclose(values.sum(1), 1, atol=2e-6)
    np.save(f"qwen_{seed}.npy", values)
    score = values @ anchors
    print(
        task,
        seed,
        "mean, SD, correlation:",
        score.mean(),
        score.std(),
        np.corrcoef(score, targets)[0, 1],
    )
