"""Reconstruct the study-family analysis from the contrast register."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def table(number):
    folder = Path(__file__).resolve().parents[1] / "Tables"
    path, = folder.glob(f"S{number}_*.tsv")
    return pd.read_table(path)


def main():
    screen, selected = table(47), table(77)
    single = (screen.n_positive == 1) & (screen.n_reference == 1)
    assert (len(screen), screen.accession.nunique(), single.sum()) == (57, 14, 15)
    data = selected.merge(
        screen.assign(single=single), how="left", validate="one_to_one",
        left_on=["study", "line", "positive", "reference"],
        right_on=["accession", "block", "positive", "reference"],
    )
    assert data.accession.notna().all() and not data.single.any()
    assert (len(data), data.family.nunique()) == (12, 10)
    assert not data.duplicated(["family", "line"]).any()
    fields = {
        "signed": "TRADITIOM_dormancy / signed",
        "up": "TRADITIOM_dormancy / up",
        "down": "TRADITIOM_dormancy / down",
        "pruned": "TRADITIOM_no_prolif / signed",
        "g2m": "G2M_hallmark_control / inverse_proliferation",
        "e2f": "E2F_control / inverse_proliferation",
        "g2m_d": "G2M_hallmark_control_disjoint / inverse_proliferation",
        "e2f_d": "E2F_control_disjoint / inverse_proliferation",
    }
    means = data.groupby("family")[list(fields.values())].mean()
    means.columns = list(fields)
    target = table(48).set_index("family").sort_index()
    pd.testing.assert_frame_equal(means, target, atol=1e-8, rtol=1e-8)
    rho = spearmanr(means.signed, means.g2m).statistic
    assert np.isclose(rho, 0.8787878787878788)
    print("57 contrasts in 14 series, including 15 with one sample per condition.")
    print(f"12 selected contrasts in 10 families. Spearman rho = {rho:.6f}")


if __name__ == "__main__":
    main()
