import json

import numpy as np
import polars as pl
import pytest

from leadx import LeadXBackbone
from leadx.preview import MultiViewBackbone


@pytest.fixture
def data():
    v = np.random.default_rng(1701).normal(size=(260, 4))
    return pl.DataFrame(v, schema=list("abcd"), orient="row")


@pytest.fixture
def model(data):
    return MultiViewBackbone(list("abcd"), [list("ab"), list("cd")]).fit(data)


def test_experiment_recipe_parity(model, data):
    seeds = [2, 4, 22, 65, 170]
    out = data[:70].reverse()
    heads = []
    for cols, trained, used, state in zip(
        (list("abcd"), list("ab"), list("cd")), (24, 6, 6), (12, 6, 6), (371, 971, 1771)
    ):
        bank = LeadXBackbone(n_bits=10, n_tables=trained, engine="rpforest", random_state=state).fit(data.select(cols))
        heads.append(bank.fit_task(mode="pu", seed_rows=seeds, background="cached", score_type="lift",
                                   agg="log", hier_depths=(4, 6, 8, 10), n_tables=used))
    v = np.column_stack([np.log(h.score_samples(out.select(list(c))))
                         for h,c in zip(heads,("abcd","ab","cd"))])
    expected = v @ np.array([.5,.25,.25])
    got = model.fit_task(seeds).score_samples(out)
    np.testing.assert_allclose(got, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(np.argsort(-expected,kind="stable")[:20], model.fit_task(seeds).shortlist(model.transform(out),20))


def test_reuse_scores_and_save(model,data,tmp_path,monkeypatch):
    p = tmp_path / "bundle"
    model.save(p)
    restored = MultiViewBackbone.load(p)
    one, two = model.transform(data), restored.transform(data)
    def no_hash(*a,**kw): raise AssertionError("task fitting/scoring must not rehash")
    monkeypatch.setattr(LeadXBackbone,"transform",no_hash)
    for indices in ([1,3,5],[4,8,99]):
        a,b = model.fit_task(indices),restored.fit_task(indices)
        np.testing.assert_array_equal(a.score_codes(one),a.score_cached())
        np.testing.assert_array_equal(a.score_codes(one),b.score_codes(two))
        np.testing.assert_array_equal(a.shortlist(one,17),b.shortlist(two,17))
        with pytest.raises(ValueError,match="instance"):
            a.score_codes(two)
    with pytest.raises(FileExistsError):
        model.save(p)
    f=p/"multiview.json"; m=json.loads(f.read_text()); m["format"]=2; f.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="format"):
        MultiViewBackbone.load(p)


@pytest.mark.parametrize("groups",[[["a"],["a","c","d"]],[["a"],["c"]],[[],["a","b","c","d"]],["ab","cd"]])
def test_invalid_groups(groups):
    with pytest.raises(ValueError):
        MultiViewBackbone(list("abcd"),groups)


@pytest.mark.parametrize("seeds",[[],[1,1],[-1],[260],[1.2],[True],[[4]]])
def test_invalid_seeds(model,seeds):
    with pytest.raises(ValueError):
        model.fit_task(seeds)


def test_schema_and_k(model,data):
    for frame in (data.select(list("dcba")),data.drop("a"),data.with_columns(pl.col("a").cast(pl.Float32)),data.with_columns(pl.lit(0).alias("label"))):
        with pytest.raises(ValueError):
            model.transform(frame)
    t=model.fit_task([1,2]); codes=model.transform(data[:5])
    for k in (0,-1,6,True,2.5):
        with pytest.raises(ValueError):
            t.shortlist(codes,k)
    with pytest.raises(RuntimeError):
        model.fit(data)
