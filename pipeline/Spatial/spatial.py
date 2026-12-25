"""Recompute Visium scores and matched nulls from the Wu archives for Figure S4."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import tarfile
import glob
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy import sparse
from scipy import io as spio
from scipy.stats import rankdata, binomtest

ARCHIVES = {
    "filtered_count_matrices.tar.gz": "57531d348b7c2ae9c5cd6b6c3bf36ce2850945565f8aa381c7edc5b7fc4e4e1e",
    "metadata.tar.gz": "beb8c05063f279fef805349ee8cc0714957576fbfb4af7c119dc46ec5cc8bea3",
    "spatial.tar.gz": "bc3168535172c0970add12a9c13ab797dc5fee79fc42c392b9bea30c8f99a20a"
}
CONFIG = {
    "n_null": 1000,
    "seed": 20260930,
    "min_spots_per_region": 20,
    "min_gene_frac": 0.01,          # gene detected in >= 1% of spots
    "n_markers": 50,                # stromal markers per compartment
    "spec_cap": 0.5,                # filter on maximum compartment difference
    "region_col": "Classification",
    "region_overrides": {},         # {"exact label": "Cancer"|"Stroma"|"Mixed"|"DCIS"|"Other"}
}

CANCER = "Cancer Epithelial"
STROMAL = ["CAFs", "PVL", "Endothelial"]

REN15 = ["CFH", "GAS6", "MME", "OGN", "POSTN", "PDGFRB", "DHRS3", "MGP",
         "ALDH1A1", "ALDH3A1", "PRELP", "AAK1", "THBD", "BCL2L11", "GLIS1"]

# (key, panel signature, direction, display label, role)
SIGNATURES = [
    ("TRADITIOM_up",       "TRADITIOM_dormancy", "up",   "TRADITIOM-up",           "dormancy (primary)"),
    ("TRADITIOM_up_corr",  "TRADITIOM_dormancy", "up",   "TRADITIOM-up corrected", "dormancy, compartment-corrected"),
    ("TRADITIOM_down",     "TRADITIOM_dormancy", "down", "TRADITIOM-down",         "dormancy (down component)"),
    ("PreAdapted_up",      "PreAdapted",         "up",   "PreAdapted-up",          "dormancy"),
    ("Ren15",              None,                 "up",   "Ren-15",                 "external dormancy"),
    ("EMT",                "EMT_hallmark",       "up",   "EMT (Hallmark)",         "stromal positive control"),
    ("E2F",                "E2F_control",        "up",   "E2F",                    "proliferation control"),
    ("G2M",                "G2M_control",        "up",   "G2M",                    "proliferation control"),
]
LABEL = {k: lab for k, _, _, lab, _ in SIGNATURES}
ROLE = {k: role for k, _, _, _, role in SIGNATURES}

GZ = b"\x1f\x8b"
VARIANTS = {"matrix": ["matrix.mtx.gz", "matrix.mtx"],
            "barcodes": ["barcodes.tsv.gz", "barcodes.tsv"],
            "features": ["features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv"]}
ALL_NAMES = {n for v in VARIANTS.values() for n in v}


@contextmanager
def open_any(path):
    """Binary handle to a file that may be plain, gzipped, or gzipped twice."""
    f = open(path, "rb")
    try:
        if f.read(2) != GZ:
            f.seek(0)
            yield f
            return
        f.seek(0)
        first = gzip.GzipFile(fileobj=f, mode="rb").read(2)
        f.seek(0)
        g = gzip.GzipFile(fileobj=f, mode="rb")
        yield gzip.GzipFile(fileobj=g, mode="rb") if first == GZ else g
    finally:
        f.close()


def check_file(path, kind):
    """(ok, reason). Reads the whole file, so truncation is caught."""
    if not os.path.isfile(path):
        return False, "missing"
    size = os.path.getsize(path)
    if size == 0:
        return False, "empty (0 bytes)"
    with open(path, "rb") as fh:
        raw = fh.read(8)
    fmt = "gzip" if raw[:2] == GZ else "plain"
    try:
        with open_any(path) as fh:
            head = fh.read(256)
            n = len(head)
            while True:
                b = fh.read(1 << 22)
                if not b:
                    break
                n += len(b)
    except Exception as e:
        return False, f"cannot decompress ({type(e).__name__}: {e}); {size:,} bytes; starts {raw.hex()}"
    if n == 0:
        return False, f"{fmt}, decompresses to 0 bytes"
    if kind == "matrix" and not head.lstrip().startswith(b"%%MatrixMarket"):
        return False, f"{fmt}, not a MatrixMarket file; content starts {head[:60]!r}"
    if b"<html" in head.lower() or b"<!doctype" in head.lower():
        return False, f"{fmt}, looks like an HTML page, not data"
    return True, f"ok ({fmt}, {size:,} bytes)"


def count_dirs(root, sample):
    out = []
    for sub, tag in (("filtered_count_matrices", "filtered_count_matrix"),
                     ("raw_count_matrices", "raw_count_matrix")):
        d = os.path.join(root, sub, f"{sample}_{tag}")
        if os.path.isdir(d):
            out.append(d)
        out += [h for h in glob.glob(os.path.join(root, "**", f"{sample}_{tag}"), recursive=True)
                if os.path.isdir(h) and h not in out]
    return out


def count_status(root, sample):
    """Best directory for a sample: {kind: (path, ok, reason)}; prefers a
    directory where all three files validate."""
    best = None
    for d in count_dirs(root, sample) or [os.path.join(root, "filtered_count_matrices",
                                                      f"{sample}_filtered_count_matrix")]:
        st = {}
        for kind, names in VARIANTS.items():
            res = [(os.path.join(d, n),) + check_file(os.path.join(d, n), kind)
                   for n in names if os.path.isfile(os.path.join(d, n))]
            good = [r for r in res if r[1]]
            st[kind] = good[0] if good else (res[0] if res else (os.path.join(d, names[0]), False, "missing"))
        if all(v[1] for v in st.values()):
            return st
        best = best or st
    return best

def load_counts(root, sample):
    st = count_status(root, sample)
    with open_any(st["features"][0]) as fh:
        feats = pd.read_csv(fh, sep="\t", header=None, dtype=str)
    sym = (feats[1] if feats.shape[1] > 1 else feats[0]).astype(str).str.upper().values
    with open_any(st["barcodes"][0]) as fh:
        bcs = pd.read_csv(fh, sep="\t", header=None, dtype=str)[0].values
    with open_any(st["matrix"][0]) as fh:
        M = sparse.csr_matrix(spio.mmread(fh, spmatrix=True))
    if M.nnz and (np.any(M.data < 0) or np.any(M.data != np.round(M.data))):
        raise ValueError(f"{sample}: count matrix contains negative or non-integer values")
    if M.shape == (len(sym), len(bcs)):
        M = M.T.tocsr()
    elif M.shape != (len(bcs), len(sym)):
        raise ValueError(f"{sample}: matrix {M.shape} does not match "
                         f"{len(sym)} features x {len(bcs)} barcodes")
    # collapse duplicated symbols by summing counts
    u, inv = np.unique(sym, return_inverse=True)
    if len(u) < len(sym):
        A = sparse.csr_matrix((np.ones(len(sym)), (np.arange(len(sym)), inv)),
                              shape=(len(sym), len(u)))
        M = (M @ A).tocsr()
        sym = u
    return M.astype(np.float64), np.asarray(bcs), np.asarray(sym)


def load_meta(root, sample):
    p = os.path.join(root, "metadata", f"{sample}_metadata.csv")
    if not os.path.isfile(p):
        hits = glob.glob(os.path.join(root, "**", f"{sample}_metadata.csv"), recursive=True)
        if not hits:
            return None
        p = hits[0]
    meta = pd.read_csv(p, index_col=0)
    meta.index = meta.index.astype(str)
    return meta


def spatial_dir(root, sample):
    d = os.path.join(root, "spatial", f"{sample}_spatial")
    if os.path.isdir(d):
        return d
    hits = glob.glob(os.path.join(root, "**", f"{sample}_spatial"), recursive=True)
    return hits[0] if hits else d


def load_positions(root, sample):
    d = spatial_dir(root, sample)
    p = os.path.join(d, "tissue_positions_list.csv")
    if not os.path.isfile(p):
        p = os.path.join(d, "tissue_positions.csv")
    if not os.path.isfile(p):
        return None
    df = pd.read_csv(p, header=None, dtype=str)
    if not re.fullmatch(r"[01]", str(df.iloc[0, 1]).strip()):   # header row present
        df = df.iloc[1:]
    df = df.iloc[:, :6].copy()
    df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("barcode")

def align_meta(meta, bcs):
    """Return meta re-indexed to matrix barcodes, trying common prefix/suffix
    conventions; also returns the rule used."""
    bset = set(bcs)
    idx = pd.Series(meta.index, index=meta.index)
    rules = {
        "as-is": idx,
        "strip sample prefix": idx.str.replace(r"^.*_", "", regex=True),
        "add -1": idx + "-1",
        "strip -1": idx.str.replace(r"-1$", "", regex=True),
    }
    best = max(rules, key=lambda r: rules[r].isin(bset).sum())
    m = meta.copy()
    m.index = rules[best].values
    m = m[~m.index.duplicated()]
    return m, best, int(m.index.isin(bset).sum())


def region_group(label, overrides):
    if label in overrides:
        return overrides[label], overrides[label]
    if pd.isna(label):
        return "Other", "Other"
    s = str(label).lower().replace("&", "+")
    parts = [p.strip() for p in re.split(r"\+|,|/|;", s) if p.strip()]
    is_c = [bool(re.search(r"invasive|cancer|carcinoma|tumou?r", p)) and "dcis" not in p for p in parts]
    is_d = ["dcis" in p or "in situ" in p for p in parts]
    is_s = [bool(re.search(r"strom|fibro", p)) for p in parts]
    c, d_, st = any(is_c), any(is_d), any(is_s)
    if st and not (c or d_):
        broad = "Stroma"
    elif c and not st:
        broad = "Cancer"
    elif c and st:
        broad = "Mixed"
    elif d_:
        broad = "DCIS"
    else:
        broad = "Other"
    pure = broad
    if broad == "Stroma" and not all(is_s):
        pure = "Other"
    if broad == "Cancer" and not all(is_c):
        pure = "Other"
    return broad, pure


# --------------------------------------------------------------------------
# signatures and compartment markers
# --------------------------------------------------------------------------
def load_panel(path):
    sp = pd.read_csv(path)
    sp["gene"] = sp["gene"].astype(str).str.upper()
    if "gene_legacy" in sp.columns:
        sp["gene_legacy"] = sp["gene_legacy"].astype(str).str.upper().replace("NAN", np.nan)
    else:
        sp["gene_legacy"] = np.nan
    sp["direction"] = sp["direction"].astype(str).str.lower()
    return sp

def load_means(path):
    m = pd.read_csv(path, index_col=0)
    m.index = m.index.astype(str).str.upper()
    return m.groupby(level=0).mean()


def marker_ranking(means):
    """Marker specificity = mean(target) - max mean(any other)."""
    out = {}
    for c in means.columns:
        others = [o for o in means.columns if o != c]
        out[c] = (means[c] - means[others].max(axis=1)).sort_values(ascending=False).index.tolist()
    return out


def corrected_filter(genes, means, cap):
    """wp7 rule: keep a gene if it is absent from the atlas or its max
    |mean(c) - mean(cancer)| over non-cancer compartments is <= cap."""
    other = [c for c in means.columns if c != CANCER]
    spec = means[other].sub(means[CANCER], axis=0).abs().max(axis=1)
    return [g for g in genes if g not in spec.index or spec[g] <= cap]


def signature_genes(panel, means, cap):
    sigs = {}
    for key, name, direction, _, _ in SIGNATURES:
        if key == "Ren15":
            sigs[key] = [(g, None) for g in REN15]
            continue
        sub = panel[(panel.signature == name) & (panel.direction == direction)]
        pairs = list(dict.fromkeys(zip(sub.gene, sub.gene_legacy)))
        if key == "TRADITIOM_up_corr":
            keep = set(corrected_filter([g for g, _ in pairs], means, cap))
            pairs = [(g, l) for g, l in pairs if g in keep]
        sigs[key] = pairs
    return sigs


def resolve(pairs, gene_index):
    """Current symbol if present in the data, else the legacy symbol."""
    out = []
    for g, leg in pairs:
        if g in gene_index:
            out.append(gene_index[g])
        elif isinstance(leg, str) and leg in gene_index:
            out.append(gene_index[leg])
    return np.unique(np.array(out, dtype=int))


# --------------------------------------------------------------------------
# scoring (linear in X, so null gene sets are scored by one sparse product)
# --------------------------------------------------------------------------
def weight_matrix(sets, n_genes, sd):
    rows, cols, vals = [], [], []
    for j, s in enumerate(sets):
        if len(s) == 0:
            continue
        rows.append(s)
        cols.append(np.full(len(s), j))
        vals.append(1.0 / (sd[s] * len(s)))
    if not rows:
        return sparse.csc_matrix((n_genes, len(sets)))
    return sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n_genes, len(sets)))


def score_sets(X, mu, sd, sets):
    """Per-spot mean z of each gene set: z_g = (x_g - mu_g) / sd_g."""
    W = weight_matrix(sets, X.shape[1], sd)
    S = (X @ W)
    S = S.toarray() if sparse.issparse(S) else np.asarray(S)
    return S - np.asarray(W.T @ mu).ravel()[None, :]


def matched_null_sets(sig_idx, bins, universe, n_null, rng):
    """Random sets with the same size and the same expression-decile counts."""
    k_by_bin = pd.Series(bins[sig_idx]).value_counts()
    sets = [[] for _ in range(n_null)]
    for b, k in k_by_bin.items():
        pool = universe[bins[universe] == b]
        k = int(k)
        if k > len(pool):
            raise ValueError("Not enough eligible genes in a matched decile")
        if k == 0:
            continue
        picks = np.argsort(rng.random((n_null, len(pool))), axis=1)[:, :k]
        chosen = pool[picks]
        for j in range(n_null):
            sets[j].append(chosen[j])
    return [np.concatenate(s) if s else np.array([], dtype=int) for s in sets]


def auroc_cols(M, pos, neg):
    """P(score in a pos spot > score in a neg spot), per column."""
    M = M.reshape(len(pos), -1)
    sel = pos | neg
    lab = pos[sel]
    r = rankdata(M[sel], axis=0)
    npos, nneg = lab.sum(), (~lab).sum()
    U = r[lab].sum(axis=0) - npos * (npos + 1) / 2.0
    return U / (npos * nneg)


def spearman_cols(M, y):
    M = M.reshape(len(y), -1)
    rM = rankdata(M, axis=0)
    ry = rankdata(y)
    rM = rM - rM.mean(axis=0)
    ry = ry - ry.mean()
    return (rM * ry[:, None]).sum(axis=0) / np.sqrt((rM ** 2).sum(axis=0) * (ry ** 2).sum())


def _resid_on(M, u):
    """Residuals of every column of M after a linear fit on u (with intercept)."""
    D = np.column_stack([np.ones_like(u), u])
    beta, *_ = np.linalg.lstsq(D, M, rcond=None)
    return M - D @ beta


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)

    def resid(a):
        b = np.polyfit(rz, a, 1)
        return a - np.polyval(b, rz)

    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def null_stats(obs, null):
    mu, sd = float(np.mean(null)), float(np.std(null, ddof=1))
    z = (obs - mu) / sd if sd > 0 else np.nan
    p = (1 + np.sum(np.abs(null - mu) >= abs(obs - mu))) / (len(null) + 1)
    return mu, sd, float(z), float(p)


# --------------------------------------------------------------------------
# per-sample analysis
# --------------------------------------------------------------------------
def analyse_sample(root, sample, sigs, rank, cfg, rng, log):
    meta = load_meta(root, sample)
    pos = load_positions(root, sample)
    M, bcs, sym = load_counts(root, sample)
    meta, rule, n_match = align_meta(meta, bcs)
    log(f"  matrix {M.shape[0]} spots x {M.shape[1]} genes; metadata {len(meta)} rows "
        f"({n_match} matched, rule: {rule})")

    keep = np.isin(bcs, meta.index)
    if pos is not None:
        in_t = set(pos.index[pos.in_tissue == 1])
        keep &= np.isin(bcs, list(in_t))
    lib = np.asarray(M.sum(axis=1)).ravel()
    keep &= lib > 0
    M, bcs, lib = M[keep], bcs[keep], lib[keep]
    meta = meta.loc[bcs]
    log(f"  analysed spots (in tissue, annotated, UMI>0): {len(bcs)}")

    # normalise: CP10k -> log1p
    X = sparse.diags(1e4 / lib) @ M
    X = X.tocsr()
    X.data = np.log1p(X.data)
    det = np.asarray((M > 0).sum(axis=0)).ravel()
    gk = (det >= max(10, cfg["min_gene_frac"] * len(bcs)))
    X, sym = X[:, gk].tocsr(), sym[gk]
    mu = np.asarray(X.mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(np.asarray(X.multiply(X).mean(axis=0)).ravel() - mu ** 2, 0))
    ok = sd > 1e-8
    X, sym, mu, sd = X[:, ok].tocsr(), sym[ok], mu[ok], sd[ok]
    gidx = {g: i for i, g in enumerate(sym)}
    bins = pd.qcut(pd.Series(mu).rank(method="first"), 10, labels=False).values
    log(f"  genes kept (detected in >= {cfg['min_gene_frac']:.0%} of spots): {len(sym)}")

    # regions
    rc = cfg["region_col"]
    labels = meta[rc] if rc in meta.columns else pd.Series(np.nan, index=meta.index)
    grp = [region_group(l, cfg["region_overrides"]) for l in labels]
    broad = np.array([g[0] for g in grp])
    pure = np.array([g[1] for g in grp])
    subtype = str(meta["subtype"].dropna().iloc[0]) if "subtype" in meta.columns and meta["subtype"].notna().any() else "NA"
    lab_tab = (pd.DataFrame({"label": labels.astype(str).values, "group_broad": broad, "group_pure": pure})
               .value_counts().rename("n_spots").reset_index())
    lab_tab.insert(0, "sample", sample)
    log("  region labels -> groups:")
    for _, r in lab_tab.iterrows():
        log(f"     {r['n_spots']:>5d}  {r['label']:<48s} broad={r['group_broad']:<7s} pure={r['group_pure']}")

    defs = {"broad": broad, "pure": pure}
    n_min = cfg["min_spots_per_region"]

    def markers(comp, exclude):
        out = [gidx[g] for g in rank[comp] if g in gidx and gidx[g] not in exclude]
        return np.array(out[:cfg["n_markers"]], dtype=int)

    general = {c: markers(c, set()) for c in STROMAL + [CANCER]}
    comp_general = score_sets(X, mu, sd, [general[c] for c in STROMAL + [CANCER]])
    stromal_general = comp_general[:, :3].mean(axis=1)
    cancer_general = comp_general[:, 3]

    spot = pd.DataFrame({"sample": sample, "subtype": subtype, "barcode": bcs,
                         "Classification": labels.values, "group_broad": broad,
                         "group_pure": pure, "log10_umi": np.log10(lib),
                         "stromal_marker_score": stromal_general,
                         "cancer_marker_score": cancer_general})
    if pos is not None:
        spot = spot.join(pos[["array_row", "array_col", "pxl_row", "pxl_col"]], on="barcode")

    rows = []
    all_genes = np.arange(len(sym))
    for key, *_ in SIGNATURES:
        sidx = resolve(sigs[key], gidx)
        row = {"sample": sample, "subtype": subtype, "signature": key, "label": LABEL[key],
               "role": ROLE[key], "n_genes_signature": len(sigs[key]), "n_genes_scored": len(sidx)}
        if len(sidx) < 5:
            log(f"  [skip] {LABEL[key]}: only {len(sidx)} genes present")
            rows.append(row)
            continue
        obs = score_sets(X, mu, sd, [sidx])[:, 0]
        spot[f"score_{key}"] = obs

        excl = set(sidx.tolist())
        mk = {c: markers(c, excl) for c in STROMAL + [CANCER]}
        comp = score_sets(X, mu, sd, [mk[c] for c in STROMAL + [CANCER]])
        stromal, cancer = comp[:, :3].mean(axis=1), comp[:, 3]
        used = excl | set(np.concatenate(list(mk.values())).tolist())
        universe = np.setdiff1d(all_genes, np.array(sorted(used), dtype=int))
        nsets = matched_null_sets(sidx, bins, universe, cfg["n_null"], rng)
        null = score_sets(X, mu, sd, nsets)
        ulog = np.log10(lib)

        # Test 1: pathologist regions
        for dname, g in defs.items():
            is_c, is_s = g == "Cancer", g == "Stroma"
            row[f"n_cancer_{dname}"], row[f"n_stroma_{dname}"] = int(is_c.sum()), int(is_s.sum())
            if is_c.sum() >= n_min and is_s.sum() >= n_min:
                a = float(auroc_cols(obs, is_c, is_s)[0])
                an = auroc_cols(null, is_c, is_s)
                m_, s_, z_, p_ = null_stats(a, an)
                row.update({f"auroc_{dname}": a, f"auroc_null_mean_{dname}": m_,
                            f"auroc_null_sd_{dname}": s_, f"z_auroc_{dname}": z_,
                            f"p_auroc_{dname}": p_,
                            f"median_score_cancer_{dname}": float(np.median(obs[is_c])),
                            f"median_score_stroma_{dname}": float(np.median(obs[is_s]))})
                # Depth sensitivity: cancer spots carry
                # more UMIs than stroma spots, so repeat the contrast after
                # regressing log10 UMI out of every score (observed and null),
                # fitted over all spots of the section.
                obs_d = _resid_on(obs[:, None], ulog)[:, 0]
                null_d = _resid_on(null, ulog)
                a_d = float(auroc_cols(obs_d, is_c, is_s)[0])
                m_d, s_d, z_d, p_d = null_stats(a_d, auroc_cols(null_d, is_c, is_s))
                row.update({f"auroc_depthadj_{dname}": a_d, f"auroc_depthadj_null_mean_{dname}": m_d,
                            f"z_auroc_depthadj_{dname}": z_d, f"p_auroc_depthadj_{dname}": p_d})
        # Test 2: continuous stromal marker axis (signature genes excluded)
        r_s = float(spearman_cols(obs, stromal)[0])
        rn = spearman_cols(null, stromal)
        m_, s_, z_, p_ = null_stats(r_s, rn)
        row.update({"rho_stromal": r_s, "rho_null_mean": m_, "rho_null_sd": s_,
                    "z_rho": z_, "p_rho": p_,
                    "rho_cancer_marker": float(spearman_cols(obs, cancer)[0]),
                    "rho_stromal_partial_logUMI": partial_spearman(obs, stromal, np.log10(lib))})
        rows.append(row)
        log(f"  {LABEL[key]:<24s} genes {len(sidx):>4d} | AUROC(cancer>stroma) "
            f"{row.get('auroc_broad', np.nan):.3f} (null {row.get('auroc_null_mean_broad', np.nan):.3f}, "
            f"z {row.get('z_auroc_broad', np.nan):+.2f}; depth-adj {row.get('auroc_depthadj_broad', np.nan):.3f}, "
            f"z {row.get('z_auroc_depthadj_broad', np.nan):+.2f}) | rho stromal {r_s:+.3f} "
            f"(null {m_:+.3f}, z {z_:+.2f})")
    return spot, pd.DataFrame(rows), lab_tab

def main():
    import hashlib
    import tempfile
    import platform
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Zenodo 4739739 archives")
    parser.add_argument("analysis", type=Path, help="Extracted DormBench_Analysis")
    parser.add_argument("output", type=Path, help="New results directory")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    panel = args.analysis / "Bulk/signature_panel.csv"
    means = args.analysis / "Spatial/input/wp2f_gene_compartment_means.csv.gz"
    files = [panel, means]
    cfg = CONFIG
    samples = ["CID4290","CID4535","1142243F","1160920F","CID4465","CID44971"]
    sigs = signature_genes(load_panel(panel), load_means(means), cfg["spec_cap"])
    rank = marker_ranking(load_means(means))
    rng = np.random.default_rng(cfg["seed"])
    rows, labels, boxes = [], [], []
    with tempfile.TemporaryDirectory() as temp:
        for name, digest in ARCHIVES.items():
            f = args.archives / name
            if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Source checksum mismatch for {name}")
            files.append(f)
            with tarfile.open(f) as tar:
                tar.extractall(temp, filter="data")
        for sample in samples:
            print("Section", sample, flush=True)
            if load_positions(temp, sample) is None:
                raise ValueError("Missing tissue positions")
            spot, result, lab = analyse_sample(temp, sample, sigs, rank, cfg, rng, print)
            result["n_spots"] = len(spot)
            rows.append(result)
            labels.append(lab)
            if sample == "CID4535":
                for group in ["Cancer","Stroma"]:
                    for k in sigs:
                        vals = spot.loc[spot.group_broad == group, "score_"+k].to_numpy()
                        q1, med, q3 = np.quantile(vals,[.25,.5,.75])
                        iqr = q3-q1
                        boxes.append(dict(signature=k, group=group, n=len(vals),
                            lo=vals[vals>=q1-1.5*iqr].min(), q1=q1, median=med, q3=q3,
                            hi=vals[vals<=q3+1.5*iqr].max()))
    data = pd.concat(rows,ignore_index=True)
    if len(data)!=48 or data.n_spots.groupby(data['sample']).first().sum()!=15601:
        raise ValueError("Unexpected spatial coverage")
    for name,frame in [("sections",data),("labels",pd.concat(labels)),("boxplots",pd.DataFrame(boxes))]:
        frame.to_csv(out/(name+".tsv"),sep="\t",index=False,lineterminator="\n",float_format="%.15g")
    signs = []
    for rule in ("broad", "pure"):
        subset = data.loc[data.signature == "TRADITIOM_up"]
        delta = (subset["auroc_"+rule] - subset["auroc_null_mean_"+rule]).dropna()
        n = int((delta != 0).sum())
        below = int((delta < 0).sum())
        signs.append(dict(rule="strict" if rule=="pure" else rule, eligible=len(delta),
                          below=below, ties=len(delta)-n,
                          two_sided_sign_p=binomtest(below,n,.5).pvalue if n>=2 else np.nan))
    pd.DataFrame(signs).to_csv(out/"regional_sign.tsv", sep="\t", index=False, lineterminator="\n")
    meta = dict(seed=cfg["seed"], n_null=cfg["n_null"], order=samples,
        definitions={k:len(v) for k,v in sigs.items()},
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
    (out/"inputs.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2))
    print("PASS: 6 sections and 48 section-by-score results")


if __name__ == "__main__":
    main()
