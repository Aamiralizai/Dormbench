"""Recompute summary statistics from the workbook and exported digital tables."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control

from . import __version__
from .poetic import fit_contrasts


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label, atol=1e-9):
    if not np.allclose(np.asarray(actual, float), np.asarray(expected, float),
                       equal_nan=True, atol=atol, rtol=1e-7):
        raise ValueError(f"{label}: recomputed results differ from supplied values")


def sign_flip(values):
    """Exact two-sided test on patient or block differences."""
    x = np.asarray(values, float)
    require(0 < len(x) <= 16 and np.isfinite(x).all(), "Invalid sign-flip sample")
    extreme = sum(abs(np.dot(signs, x)) >= abs(x.sum()) - 1e-10
                  for signs in product((-1, 1), repeat=len(x)))
    return extreme / 2**len(x)


def indexed_tables(folder):
    folder = Path(folder)
    index = pd.read_table(folder / "Index.tsv")
    require(len(index) == 58 and set(index.Table) == {f"S{i}" for i in range(47, 105)},
            "Index.tsv must contain each table from S47 to S104 once")
    tables = {}
    for row in index.itertuples():
        path = (folder / row.Filename).resolve()
        require(path.parent == folder.resolve() and path.suffix == ".tsv" and
                path.name.startswith(row.Table + "_"), f"Unexpected filename for {row.Table}")
        table = pd.read_table(path)
        require(len(table) == int(row.Rows), f"{row.Table}: incorrect row count")
        tables[int(row.Table[1:])] = table
    return tables


def paired_checks(read, tables):
    """Compare each group with its paired observations, including directional signs."""
    outputs = {}
    specs = [
        (39, "source_strain breast_cohort feature_universe arm_selection",
         "growing_minus_arrested", "donors donors_with_negative_change median_paired_change_in_r"),
        (40, "atlas compartment method arm", "difference", "n_donors n_negative median"),
        (41, "cohort method component comparator", "delta", "n_pairs n_epi_lower median_delta"),
        (42, "cohort arm", "delta", "patients n_stroma_higher median_delta"),
    ]
    for n, keys, field, columns in specs:
        pairs = read(f"{n}b" if n < 41 else f"{n}c")
        expected = read(n).set_index(keys.split()).sort_index()
        if n == 41:
            expected = expected[expected.n_pairs > 0]
        if n == 39:
            diff = pairs.r_growing_reference - pairs.r_arrested_reference
        elif n == 40:
            diff = pairs.cancer_mean - pairs.stroma_mean
        elif n == 41:
            diff = pairs.mean_epi - pairs.mean_stroma
        else:
            diff = pairs.stromal_score - pairs.epithelial_score
            compare(diff, tables[79].delta, "S42c/S79")
        compare(pairs[field], diff, f"S{n} differences")
        groups = pairs.groupby(keys.split())[field]
        size, count, median = columns.split()
        reconstructed = pd.DataFrame({
            size: groups.size(), median: groups.median(),
            count: groups.apply(lambda x: (x > 0).sum() if n == 42 else (x < 0).sum())
        })
        if n in (41, 42):
            reconstructed["mean_delta"] = groups.mean()
        if n == 40:
            reconstructed["n_positive"] = groups.apply(lambda x: (x > 0).sum())
        if n == 41:
            reconstructed["n_epi_higher"] = groups.apply(lambda x: (x > 0).sum())
            observed = reconstructed.reset_index().query(
                "method == 'AUCell' and comparator == 'endothelial'")
            merged = read("41b").merge(observed, on=["cohort", "component"], validate="1:1")
            require(len(merged) == 6, "Missing S41b groups")
            compare(merged.observed, merged.mean_delta, "S41b observed means")
        if n == 42:
            reconstructed["exact_p"] = groups.apply(sign_flip)
        require(reconstructed.index.equals(expected.index), f"S{n}: mismatched groups")
        compare(reconstructed, expected[reconstructed.columns], f"S{n}")
        outputs[f"S{n}_recomputed"] = reconstructed.reset_index()
    s = read("39e")
    compare(s.difference_disjoint_minus_full, s.r_signed_disjoint - s.r_signed_full, "S39e")
    return outputs


def fold_checks(directory, expected):
    """Rebuild S58 from the nine held-out library calls within each donor."""
    folds = pd.read_table(Path(directory) / "model_folds.tsv")
    keys = ["atlas", "model", "recipe", "share", "method"]
    require(not folds.duplicated(keys + ["donor"]).any(), "Duplicate S58 donor")
    for label in ["zero", "full"]:
        calls = folds[label + "_bits"]
        require(calls.str.fullmatch("[YN]{9}").fillna(False).all(), "Invalid fold calls")
        compare(calls.str.count("Y") / 9, folds[label], label)
    rows = []
    for key, group in folds.groupby(keys):
        row = dict(zip(keys, key))
        row["n"] = len(group)
        for label in ["zero", "full"]:
            values = group[label].to_numpy()
            sample = np.random.default_rng(654).choice(values, (5000, len(values)))
            row[label] = values.mean()
            row[label + "_lo"], row[label + "_hi"] = np.quantile(sample.mean(1), [.025, .975])
        rows.append(row)
    observed = pd.DataFrame(rows).set_index(keys).sort_index()
    target = expected.set_index(keys).sort_index()
    require(observed.index.equals(target.index), "Missing S58 group")
    compare(observed, target[observed.columns], "S58 fold summaries")
    return observed.reset_index()


def mixture_checks(read, tables):
    cohort = tables[56].loc[(tables[56]["minimum"] >= 30) &
                            (tables[56]["recipe"] == "Equal") & (tables[56]["share"] == .5)]
    expected = tables[57].query("cut == 30 and recipe == 'Equal' and share == .5").set_index("atlas")
    require(cohort.groupby("atlas").size().to_dict() == {"Global": 75, "HTAPP": 16}
            and not cohort.duplicated(["atlas", "donor"]).any(), "Unexpected S56 donors")
    for name, group in cohort.groupby("atlas"):
        for col in ["raw", "adjusted", "known"]:
            compare(group[col].abs().median(), expected.loc[name, col + "_abs"], f"{name} {col}")
    global_atlas = cohort[cohort.atlas == "Global"]
    ids = set(read("38b").donor_id)
    atlas = read("40b")
    bassez = set(atlas.loc[atlas.atlas == "Bassez", "donor"])
    require(len(ids) == len(ids & bassez) == 15 and len(ids & set(global_atlas.donor)) == 13,
            "Unexpected overlap in S38b/S40b/S56")
    held = global_atlas[global_atlas.source != "bassez_2021"]
    require(len(held) == 52 and (held.raw > 0).all(), "Bassez exclusion check failed")
    counts = tables[58].query("share == .5 and recipe == 'Equal'").copy()
    require(len(counts) == 12 and not counts.duplicated(["model", "atlas", "method"]).any()
            and counts[["zero", "full"]].apply(lambda x: x.between(0, 1)).all().all(),
            "Invalid S58 classification inputs")
    counts["both"] = (counts.zero <= .05) & (counts.full >= .80)
    require(counts.groupby("method").both.sum().reindex(["adjusted", "known"]).tolist()
            == [0, 4], "S58 classification criteria differ")
    return {"Global_excluding_Bassez": held, "Classification": counts}


def clinical_checks(tables):
    study = tables[59].query("cut == 30")
    expected = tables[60].query("cut == 30 and score == 'TRADITIOM'").set_index("day")
    require(set(study.day) == {14, 180} and not study.duplicated(["day", "patient"]).any(),
            "Unexpected or duplicate FELINE visits")
    rows, visits = [], []
    for day, s in study.groupby("day"):
        visits.append(set(s.patient))
        delta = s.TRADITIOM
        p = binomtest(int((delta > 0).sum()), int((delta != 0).sum())).pvalue
        rows.append(dict(day=day, n=len(s), positive=int((delta > 0).sum()), median=delta.median(),
                         rho_E2F=delta.corr(s.InvE2F, method="spearman"), p=p))
    result = pd.DataFrame(rows).set_index("day")
    result["q_two"] = false_discovery_control(result.p)
    compare(result, expected.loc[result.index, result.columns], "FELINE", atol=1e-8)
    require(len(visits[0] & visits[1]) == 15, "Unexpected number of repeated patients")
    return result.reset_index()


def candidate_checks(tables):
    classes = tables[61]
    sign = classes.arm.map({"up": 1, "down": -1})
    selected = ((sign * classes.MCF7 > 0) & (sign * classes.Matrix > 0)
                & (classes.wu_aligned < 10))
    require(selected.equals(classes["class"] == "models_only"), "S61 selection mismatch")
    candidate = classes[selected]
    require(set(zip(candidate.gene, candidate.arm)) == set(zip(tables[70].gene, tables[70].arm)),
            "S61 and S70 differ")
    require(candidate.arm.value_counts().to_dict() == {"up": 151, "down": 76}
            and candidate.gene.nunique() == 227, "Unexpected candidate definition")
    primary = tables[64].query("mode == 'primary' and endpoint in ['entry', 'reversal']")
    expected = tables[65].query("mode == 'primary' and score == 'C227'").set_index("endpoint")
    blocks = primary.pivot(index="bio", columns="endpoint", values="C227")
    require(blocks.shape == (5, 2), "Expected five paired mouse blocks")
    for endpoint, values in blocks.items():
        compare([values.mean(), sign_flip(values)], expected.loc[endpoint, ["mean", "p_flip"]],
                f"S65 {endpoint}")
    alternatives = tables[66].query("mode == 'primary' and score == 'C227'")
    require(len(alternatives) == 7 and alternatives.study.nunique() == 3, "S66 study count")
    scale = alternatives["shift"].abs().groupby(alternatives.study).mean().mean()
    peak = alternatives["shift"].abs().max()
    smaller = blocks.mean().min()
    ref = tables[67].query("mode == 'primary' and omitted == 'none' and score == 'C227'")
    require(len(ref) == 1 and scale > 0, "Invalid specificity reference")
    compare([smaller, scale, peak, smaller/scale],
            ref.iloc[0][["smaller", "alt_mean_abs", "peak_abs", "ratio"]], "S67")
    return pd.DataFrame([dict(entry=blocks.entry.mean(), reversal=blocks.reversal.mean(),
                              peak_abs=peak, ratio=smaller/scale, passes_magnitude=smaller > peak)])


def verify(workbook, tables_dir, out):
    """Check all inputs before publishing any derived outputs."""
    tables = indexed_tables(tables_dir)
    compare(tables[48].signed, tables[48].up - tables[48].down, "S48 signed arms")
    with pd.ExcelFile(workbook, engine="openpyxl") as book:
        def read(name):
            return book.parse("S" + str(name), skiprows=2)
        panel = read(1)
        require(panel.signature.nunique() == 21 and panel.groupby(
            ["signature", "direction"]).ngroups == 33, "Unexpected S1 panel")
        rosano = set(panel.loc[panel.signature == "G2M_control", "gene"])
        hallmark = set(panel.loc[panel.signature == "G2M_hallmark_control", "gene"])
        require(len(rosano & hallmark) == 199 and {g.rstrip('"') for g in rosano} == hallmark,
                "Unexpected G2M input symbol difference")
        pairs, model, residual = read(25), read(27), read(24)
        require(len(pairs) == pairs.patient.nunique() == 213 and pairs.treated.sum() == 157,
                "Expected 157 treated and 56 untreated patients in S25")
        require(len(model) == model.signature.nunique() == 32 and
                set(model.signature) == set(residual.score), "Expected 32 POETIC arms")
        fitted, pooled = fit_contrasts(pairs, model.signature)
        for frame, source, key in [(fitted, model, "signature"), (pooled, residual, "score")]:
            columns = frame.columns.drop(key)
            compare(frame[columns], source.set_index(key).loc[frame[key], columns], key,
                    atol=1e-11)
        outputs = {"S27_refit": fitted, "S24_residuals": pooled}
        outputs.update(paired_checks(read, tables))
        outputs.update(mixture_checks(read, tables))
    outputs["S58_folds"] = fold_checks(tables_dir, tables[58])
    outputs["FELINE"] = clinical_checks(tables)
    outputs["Specificity"] = candidate_checks(tables)
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(root / f"{name}.tsv", sep="\t", index=False)
    summary = dict(version=__version__, digital_tables=len(tables), poetic_arms=len(fitted),
                   stromal_reference=float(pairs.d_stroma.mean()), outputs=sorted(outputs))
    (root / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
