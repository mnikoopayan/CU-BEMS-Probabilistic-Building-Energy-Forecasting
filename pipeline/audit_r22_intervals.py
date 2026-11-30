from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def audit(predictions, matched_scores):
    with np.load(predictions) as archive:
        y, q, origins, horizons = (archive[key] for key in ("actual", "predicted", "origin", "horizons"))
    assert np.array_equal(horizons, [1, 3, 6, 12, 24])
    assert y.shape == (1676, 5) and q.shape == (1676, 5, 3)
    assert len(np.unique(origins)) == len(y) and np.isfinite(y).all() and np.isfinite(q).all()
    lo = np.minimum(q[:, :, 0], q[:, :, 2])
    hi = np.maximum(q[:, :, 0], q[:, :, 2])
    misses_lo, misses_hi = y < lo, y > hi
    covered = (y >= lo) & (y <= hi)
    assert (misses_lo.astype(int) + misses_hi + covered == 1).all()
    scores = pd.read_csv(matched_scores)
    cnn = scores[scores.Model == "CNN-LSTM"].set_index("Horizon").loc[horizons]
    lstm = scores[scores.Model == "LSTM"].set_index("Horizon").loc[horizons]
    table = pd.DataFrame({
        "Horizon": horizons,
        "Test origins": len(y),
        "Lower misses": misses_lo.sum(axis=0),
        "Upper misses": misses_hi.sum(axis=0),
        "Covered": covered.sum(axis=0),
        "Lower miss (%)": 100*misses_lo.mean(axis=0),
        "Upper miss (%)": 100*misses_hi.mean(axis=0),
        "PICP (%)": 100*covered.mean(axis=0),
        "Reversed bounds": (q[:, :, 0] > q[:, :, 2]).sum(axis=0),
        "Mean interval width (kWh)": (hi-lo).mean(axis=0),
    })
    np.testing.assert_allclose(table["PICP (%)"], cnn.PICP, rtol=0, atol=1e-10)
    np.testing.assert_allclose(table["Mean interval width (kWh)"], cnn.MPIW, rtol=1e-6)
    assert (table["Reversed bounds"] == 0).all()
    assert ((cnn.PICP > lstm.PICP) & (lstm.PICP > 90)).all()
    assert ((lstm.MPIW < cnn.MPIW) & (lstm.Pinball < cnn.Pinball)).all()
    assert (table["Lower miss (%)"] < table["Upper miss (%)"]).all() and (table["Upper miss (%)"] < 5).all()
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    table = audit(a.predictions, a.scores)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
