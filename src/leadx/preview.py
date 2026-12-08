"""Opt-in experimental multi-view PU ranking; the default estimator is unchanged."""
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .backbone import LeadXBackbone

_TABLES = (12, 6, 6)
_DEPTHS = (4, 6, 8, 10)
_STATES = (371, 971, 1771)
_WEIGHTS = np.array([.5, .25, .25])


def _names(names, label):
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise ValueError(f"{label} must be a sequence of column names")
    names = tuple(names)
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise ValueError(f"{label} must contain nonempty column names")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must not contain duplicate names")
    return names


@dataclass(frozen=True, eq=False)
class MultiViewCodes:
    """Opaque batch from one fitted instance. Do not mutate or persist it."""
    _arrays: tuple = field(repr=False)
    _owner: object = field(repr=False)


class MultiViewBackbone:
    """Fit 12 global RP trees and 6 trees for each of two feature groups.

    Groups must partition the declared feature-only columns without overlap.
    Frames must have exactly those columns in that order and matching dtypes.
    Use a new instance to fit on another reference population.
    """

    def __init__(self, columns, groups):
        self._columns = _names(columns, "columns")
        if not isinstance(groups, Sequence) or isinstance(groups, str) or len(groups) != 2:
            raise ValueError("groups must contain exactly two feature groups")
        self._groups = tuple(_names(g, "group") for g in groups)
        flat = self._groups[0] + self._groups[1]
        if len(flat) != len(self._columns) or set(flat) != set(self._columns):
            raise ValueError("groups must partition columns without overlap")
        self._owner = object()

    @property
    def columns(self):
        return self._columns

    @property
    def groups(self):
        return self._groups

    def _frame_schema(self, df):
        if not isinstance(df, pl.DataFrame):
            raise TypeError("expected a Polars DataFrame")
        if tuple(df.columns) != self.columns:
            raise ValueError("frame columns must match the declared names and order")
        return tuple(str(df.schema[n]) for n in self.columns)

    def _require_fitted(self):
        if not hasattr(self, "_banks"):
            raise RuntimeError("fit the MultiViewBackbone first")

    def fit(self, df: pl.DataFrame):
        if hasattr(self, "_banks"):
            raise RuntimeError("create a new MultiViewBackbone to refit")
        schema = self._frame_schema(df)
        if not df.height:
            raise ValueError("fit requires a nonempty frame")
        banks = tuple(LeadXBackbone(n_bits=10, n_tables=k, engine="rpforest",
                                   random_state=s).fit(df.select(c))
                      for c, k, s in zip((self.columns, *self.groups), _TABLES, _STATES))
        self._schema, self._banks, self._n_rows = schema, banks, df.height
        return self

    def transform(self, df: pl.DataFrame) -> MultiViewCodes:
        self._require_fitted()
        if self._frame_schema(df) != self._schema:
            raise ValueError("frame types must match the fitted feature schema")
        arrays = tuple(b.transform(df.select(c)).astype(np.uint16)
                       for b, c in zip(self._banks, (self.columns, *self.groups)))
        for a in arrays:
            a.flags.writeable = False
        return MultiViewCodes(arrays, self._owner)

    def fit_task(self, seed_rows):
        """Fit one PU head from unique known-positive reference row indices."""
        self._require_fitted()
        seeds = np.asarray(seed_rows)
        if seeds.ndim != 1 or not len(seeds) or not np.issubdtype(seeds.dtype, np.integer):
            raise ValueError("seed_rows must be a nonempty 1-D integer sequence")
        if np.any(seeds < 0) or np.any(seeds >= self._n_rows) or len(np.unique(seeds)) != len(seeds):
            raise ValueError("seed_rows must be unique, valid reference row indices")
        heads = tuple(b.fit_task(mode="pu", seed_rows=seeds, background="cached",
                                 score_type="lift", agg="log", alpha=2, hier_depths=_DEPTHS)
                      for b in self._banks)
        return MultiViewTask(self, heads)

    def save(self, path):
        """Save a reusable reference backbone at a new path, without task labels.

        Bundles include reference-population information. Keep them private and
        only load trusted bundles.
        """
        self._require_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        for i, b in enumerate(self._banks):
            b.save(path / f"view_{i}")
        meta = {"format": 1, "columns": self.columns, "groups": self.groups,
                "types": self._schema, "training_rows": self._n_rows,
                "polars_version": pl.__version__, "tables_used": _TABLES}
        (path / "multiview.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "multiview.json").read_text(encoding="utf-8"))
        if meta.get("format") != 1 or meta.get("tables_used") != list(_TABLES):
            raise ValueError("unsupported MultiViewBackbone format")
        if meta.get("polars_version") != pl.__version__:
            raise ValueError("bundle requires the Polars version it was saved with")
        obj = cls(meta["columns"], meta["groups"])
        schema, size = tuple(meta["types"]), meta["training_rows"]
        if (len(schema) != len(obj.columns) or any(not isinstance(x, str) for x in schema)
                or type(size) is not int or size < 1):
            raise ValueError("invalid MultiViewBackbone schema")
        banks = tuple(LeadXBackbone.load(path / f"view_{i}") for i in range(3))
        for b, c, k, state in zip(banks, (obj.columns, *obj.groups), _TABLES, _STATES):
            if (b.engine, b.n_bits, b.n_tables, b.random_state, b._seed_codes.shape) != (
                    "rpforest", 10, k, state, (size, k)):
                raise ValueError("invalid MultiViewBackbone bank")
            enc = b.encoder_.to_dict()
            if enc.get("columns") is not None and enc["columns"] != list(c):
                raise ValueError("invalid MultiViewBackbone bank columns")
        obj._schema, obj._banks, obj._n_rows = schema, banks, size
        return obj


class MultiViewTask:
    """Rank by log-lift evidence, not probability."""

    def __init__(self, backbone, heads):
        self._backbone, self._heads = backbone, heads

    def score_codes(self, codes: MultiViewCodes) -> np.ndarray:
        if not isinstance(codes, MultiViewCodes) or codes._owner is not self._backbone._owner:
            raise ValueError("codes must come from this fitted MultiViewBackbone instance")
        v = np.column_stack([np.log(h.score_codes(a)) for h, a in zip(self._heads, codes._arrays)])
        return v @ _WEIGHTS

    def score_samples(self, df: pl.DataFrame) -> np.ndarray:
        return self.score_codes(self._backbone.transform(df))

    def score_cached(self) -> np.ndarray:
        v = np.column_stack([np.log(h.score_cached()) for h in self._heads])
        return v @ _WEIGHTS

    def shortlist(self, codes: MultiViewCodes, k: int) -> np.ndarray:
        """Stable top-k batch row offsets. Ties use input row order."""
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        s = self.score_codes(codes)
        if k > len(s):
            raise ValueError("k cannot exceed the batch row count")
        return np.argsort(-s, kind="stable")[:k]
