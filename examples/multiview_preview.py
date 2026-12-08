"""Portable synthetic demo: python multiview_preview.py."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl

from leadx import __version__
from leadx.preview import MultiViewBackbone


def main():
    rng = np.random.default_rng(907)
    a, b, c, d = rng.normal(size=(4, 600))
    df = pl.DataFrame({"a": a, "b": b, "c": c, "d": d})
    reference, pool = df[:500], df[500:]
    tasks = {"task_A": np.argsort(-a[:500])[:20], "task_B": np.argsort(-c[:500])[:20]}
    backbone = MultiViewBackbone(df.columns, [["a", "b"], ["c", "d"]]).fit(reference)
    codes = backbone.transform(pool)  # once for both tasks
    heads = {key: backbone.fit_task(indices) for key, indices in tasks.items()}
    with TemporaryDirectory() as td:
        path = Path(td) / "model"
        backbone.save(path)
        restored = MultiViewBackbone.load(path)
        restored_codes = restored.transform(pool)
        print(f"LeadX {__version__}: one backbone, two PU tasks, one candidate encoding")
        for key, head in heads.items():
            selected = head.shortlist(codes, 10)
            np.testing.assert_array_equal(selected, restored.fit_task(tasks[key]).shortlist(restored_codes, 10))
            print(f"{key}: {selected.tolist()} (candidate row offsets)")
        assert not np.array_equal(heads["task_A"].shortlist(codes, 10), heads["task_B"].shortlist(codes, 10))
    print("PASS: saved backbone reproduces both task shortlists")


if __name__ == "__main__":
    main()
