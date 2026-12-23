from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dormbench.compartments import noncycling
from dormbench.mixtures import COMPARTMENTS, benchmark
from dormbench.poetic import fit_contrasts
from dormbench.verify import sign_flip


def test_poetic_matches_hc3_and_distinguishes_ratios():
    import statsmodels.api as sm
    rng = np.random.default_rng(7)
    t = np.repeat([0, 1], [19, 27])
    v = rng.normal(.4, .17, len(t)) + .2*t
    y = .2 + .15*t + .5*v - .2*t*v + rng.normal(0, .05, len(t))
    pairs = pd.DataFrame(dict(treated=t, d_stroma=v, d_A=y))
    models, pooled = fit_contrasts(pairs, ["A"], n_boot=50)
    x = v - v.mean()
    ref = sm.OLS(y, np.column_stack([np.ones(len(t)), t, x, t*x])).fit(cov_type="HC3")
    a = models.iloc[0]
    np.testing.assert_allclose([a.treatment_coef, a.treatment_p, a.interaction_coef,
                                a.treated_ratio], [ref.params[1], ref.pvalues[1], ref.params[3],
                                                   sum(ref.params[:2]) / y[t == 1].mean()])
    np.testing.assert_allclose([a.treatment_ci_low, a.treatment_ci_high], ref.conf_int()[1])
    assert a.valid_resamples == 50
    assert not np.isclose(pooled.fraction_retained.iloc[0], a.treated_ratio)
    with pytest.raises(ValueError, match="unique"):
        fit_contrasts(pairs.assign(patient="same"), ["A"])


def test_mixtures_use_equal_rna_and_an_independent_calibration():
    genes = [f"G{i}" for i in range(50)]
    panel = pd.DataFrame(dict(gene=genes, arm=["up"]*20 + ["down"]*20 + ["marker"]*10))
    counts = np.random.default_rng(21).poisson(4, size=(8, 50))
    counts[1::4, 40:] += 30
    def frame(prefix, data):
        index = pd.MultiIndex.from_product([[prefix+"1", prefix+"2"], COMPARTMENTS])
        return pd.DataFrame(data, index=index, columns=genes)
    train, test = frame("A", counts), frame("B", counts)
    with pytest.raises(ValueError, match="overlap"):
        benchmark(train, train, panel)
    result, fit = benchmark(train, test, panel)
    scaled, _ = benchmark(train, frame("B", counts * np.arange(1, 9)[:, None]), panel)
    pd.testing.assert_frame_equal(result, scaled)
    assert len(result) == 8 and fit["markers"] == 10
    assert (result.loc[result.share == 0, ["raw", "adjusted", "known"]] == 0).all().all()
    np.testing.assert_allclose(result.known, result.raw - result.share * fit["beta"])


def test_exact_sign_flip():
    assert sign_flip([1, 2, 3, 4, 5]) == 2/32


def test_mismatched_cell_order_is_an_error():
    scores = pd.DataFrame({"AUCell|G2M|up": [0., 1.], "cell_id": ["a", "b"]})
    with pytest.raises(ValueError, match="cell order"):
        noncycling(scores, [False, False], ["b", "a"])


def test_matched_hallmark_keeps_standard_results(tmp_path):
    import anndata as ad
    from dormbench.steps import wp2e_null, wp2n_module_null

    rng = np.random.default_rng(12)
    genes = [f"G{i}" for i in range(180)]
    ids = [f"c{i}" for i in range(140)]
    obs = pd.DataFrame({"celltype_major": ["Cancer Epithelial"]*65 + ["CAFs"]*35 +
                        ["Endothelial"]*40, "celltype_minor": ["other"]*140}, index=ids)
    atlas = ad.AnnData(X=rng.poisson(3, (140, len(genes))).astype("float32"),
                       obs=obs, var=pd.DataFrame(index=genes))
    atlas.write_h5ad(tmp_path/"atlas.h5ad")
    pd.DataFrame({"cell_id": ids, "AUCell|G2M_control|up": np.arange(140)}).to_csv(
        tmp_path/"wp2b_cell_scores.csv.gz", index=False)
    pd.DataFrame({"signature": "TRADITIOM_dormancy", "direction": "up",
                  "gene": genes[:12]}).to_csv(tmp_path/"signature_panel.csv", index=False)
    pd.DataFrame({"source": np.repeat(np.arange(10).astype(str), 12),
                  "target": genes[:120]}).assign(source=lambda x: "H"+x.source).to_csv(
        tmp_path/"hallmark_human.csv", index=False)
    paths = SimpleNamespace(results=tmp_path, processed=tmp_path, logs=tmp_path,
                            atlas_dir=tmp_path, figures=tmp_path, ensure_outputs=lambda: None)
    cfg = SimpleNamespace(paths=paths, seed=42)
    baseline = wp2n_module_null.run(cfg)
    original = (tmp_path/"wp2n_module_null.csv").read_bytes()
    null = wp2e_null.run(cfg, n_perm=30, n_bins=3)
    matched = wp2n_module_null.run(cfg, match_wp2e=True)
    assert baseline["comparison"]["stromal_group"] == "Endothelial"
    assert matched["comparison"]["stromal_group"] == "CAFs"
    assert matched["comparison"]["cells_sha256"] == null["comparison"]["cells_sha256"]
    assert original == (tmp_path/"wp2n_module_null.csv").read_bytes()
