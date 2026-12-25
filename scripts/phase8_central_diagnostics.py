"""Phase VIII (I-09): descriptive diagnostics of the Central reference vs federated arms. Read-only.

Uses only saved artefacts of completed runs (no training, no scoring, no thresholds):
  in-domain  : Phase V reserved-test f1_dr (CONFIRMATORY_RESULTS_PER_SEED.csv) and Phase VI run metrics.json
               (development evaluation on CICIoT2023 val rows) for the same configurations;
  external   : EXTERNAL_RESULTS_PER_SEED.csv (f1_known) and external_external_rows.npz (closed_pred, F_conf = max softmax);
  model      : model.npz weight norms.
Output: runs/phase8/central_diagnostics.csv + central_summary.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
CLEAN = ("clean_K4_8x15", "clean_K4_8x60", "clean_K8_8x15")
ARMS = ("Central", "V2", "V1_full", "SC_matched", "SC_clipmedian", "FedAvg", "RA_geomedian")


def main():
    ext = pd.read_csv(PROJECT / "EXTERNAL_RESULTS_PER_SEED.csv"); ext = ext[ext.analysis == "external"] if "analysis" in ext else ext
    rows = []
    for sc in CLEAN:
        for arm in ARMS:
            for seed in range(2000, 2020):
                d = PROJECT / "runs/external/runs" / sc / f"{arm}__seed{seed}"
                if not d.exists():
                    continue
                m = json.loads((d / "metrics.json").read_text()); w = np.load(d / "model.npz"); z = np.load(d / "external_external_rows.npz")
                cp = z["closed_pred"]; known = m["known_classes"]; share = np.bincount(cp, minlength=len(known)) / len(cp)
                r = dict(scenario=sc, arm=arm, seed=seed, dev_known_macro_f1=m["known_macro_f1_before_rejection"],
                         dev_closed_balanced_acc=m["closed_set_balanced_accuracy"],
                         weight_l2=float(np.sqrt(sum((w[f"arr_{i}"] ** 2).sum() for i in (0, 2)))),
                         ext_mean_max_softmax=float(z["F_conf"].mean()) if "F_conf" in z.files else np.nan,
                         **{f"ext_pred_share_{c}": float(s) for c, s in zip(known, share)})
                e = ext[(ext.scenario == sc) & (ext.arm == arm) & (ext.seed == seed)]
                r["ext_f1_known"] = float(e.f1_known.iloc[0]) if len(e) else np.nan
                rows.append(r)
    df = pd.DataFrame(rows); out = PROJECT / "runs/phase8"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "central_diagnostics.csv", index=False)
    conf = pd.read_csv(PROJECT / "CONFIRMATORY_RESULTS_PER_SEED.csv")
    p5 = conf[conf.scenario.isin(CLEAN)].groupby(["scenario", "arm"]).f1_dr.mean().rename("phase5_reserved_f1_dr")
    s = df.groupby(["scenario", "arm"]).mean(numeric_only=True).drop(columns="seed").join(p5)
    s.round(4).to_csv(out / "central_summary.csv"); print(s.round(3).to_string())


if __name__ == "__main__":
    main()
