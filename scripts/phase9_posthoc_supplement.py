"""POST-HOC supplementary metrics from EXISTING saved predictions only (no training, scoring, tuning or threshold change).

None of these numbers is a pre-specified endpoint; H1-H5 / X1-X5 and every frozen result file are untouched.
Inputs : Phase V  runs/confirmation/runs/*/*/{predictions.csv, pipeline_rows.csv.gz, metrics.json}
         Phase VI runs/external{,_sens}/runs/*/*/{external_*_rows.npz, metrics.json} + CICIoMT2024 labels from the
                  hash-pinned test cache (same row order as scoring: phase6_external.ext_frame).
Output : runs/supplement_posthoc/  (compact CSVs; README_POSTHOC.md describes every file and its limitations)
    .venv/Scripts/python.exe scripts/phase9_posthoc_supplement.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score  # noqa: E402
PROJECT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]
OUT = PROJECT / "runs/supplement_posthoc"; GRID = np.linspace(0, 1, 101)


def per_class(cm, fams, classes, scope_fams, scope_classes):
    """cm[true_family, pred_class] counts -> precision/recall/F1/support for scope_classes using rows of scope_fams only."""
    fi = [fams.index(f) for f in scope_fams]; sub = cm[fi]; out = []
    for c in scope_classes:
        j = classes.index(c); tp = sub[scope_fams.index(c), j] if c in scope_fams else 0
        npred = sub[:, j].sum(); sup = sub[scope_fams.index(c)].sum() if c in scope_fams else 0
        p = tp / npred if npred else np.nan; r = tp / sup if sup else np.nan
        f = np.nan if sup == 0 else (0.0 if tp == 0 else 2 * p * r / (p + r))  # sklearn zero_division=0 convention
        out.append(dict(cls=c, tp=int(tp), n_pred=int(npred), support=int(sup), precision=p, recall=r, f1=f))
    return out


def curves(score, pos, neg):
    y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]; s = np.r_[score[pos], score[neg]].astype(float)
    fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
    tpr_g = np.interp(GRID, fpr, tpr)
    prec_g = np.array([pr[rc >= r].max() if (rc >= r).any() else np.nan for r in GRID])  # interpolated precision
    op = s > 1; tp = op[: pos.sum()].sum(); fp = op[pos.sum():].sum()
    return tpr_g, prec_g, dict(auroc=roc_auc_score(y, s), average_precision=average_precision_score(y, s), n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                               op_tpr=tp / pos.sum(), op_fpr=fp / neg.sum(), op_precision=tp / max(tp + fp, 1), n_score_eq_1=int((s == 1.0).sum()))


def main():
    import phase6_external as p6
    OUT.mkdir(parents=True, exist_ok=True); CM, CLS, BIN, ROC, AUC, CHK = [], [], [], [], [], []

    # ---------------- Phase V (CICIoT2023 reserved test, 2,368 rows per run)
    ep5 = pd.read_csv(PROJECT / "runs/confirmation/endpoints_per_run.csv")
    for d in sorted((PROJECT / "runs/confirmation/runs").glob("*/*__seed*")):
        sc, arm, seed = d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1])
        classes = json.loads((d / "metrics.json").read_text())["known_classes"]; pr = pd.read_csv(d / "predictions.csv")
        fams = sorted(pr._family.unique()); cm = np.zeros((len(fams), len(classes)), int)
        np.add.at(cm, (pr._family.map(fams.index).to_numpy(), pr.predicted_known.map(classes.index).to_numpy()), 1)
        key = dict(phase="V", analysis="confirmation", scenario=sc, arm=arm, seed=seed)
        CM += [dict(**key, true_family=f, pred_class=c, count=int(cm[i, j])) for i, f in enumerate(fams) for j, c in enumerate(classes)]
        for scope, sf, scl in (("endpoint_scope_DDoS_Recon_rows", ["DDoS", "Recon"], ["DDoS", "Recon"]), ("all_eval_rows", fams, classes)):
            CLS += [dict(**key, scope=scope, **r) for r in per_class(cm, fams, classes, sf, scl)]
        ben = fams.index("Benign"); bi = classes.index("Benign")
        tn = cm[ben, bi]; fp = cm[ben].sum() - tn; fn = np.delete(cm, ben, 0)[:, bi].sum(); tp = np.delete(cm, ben, 0).sum() - fn
        BIN.append(dict(**key, tp_attack=int(tp), fn_attack_as_benign=int(fn), fp_benign_as_attack=int(fp), tn_benign=int(tn)))
        e = ep5[(ep5.scenario == sc) & (ep5.arm == arm) & (ep5.seed == seed)]
        if len(e):
            f1s = {r["cls"]: r["f1"] for r in per_class(cm, fams, classes, ["DDoS", "Recon"], ["DDoS", "Recon"])}
            CHK.append(dict(**key, endpoint="f1_dr", stored=float(e.f1_dr.iloc[0]), recomputed_from_counts=float(np.mean(list(f1s.values())))))
        if (d / "pipeline_rows.csv.gz").exists():
            rows = pd.read_csv(d / "pipeline_rows.csv.gz", float_precision="round_trip")
            for pl in ("F", "R"):
                r = rows[rows.pipeline == pl]; s = r.score_norm.to_numpy()
                pos = ((r.set == "eval") & r._family.isin(["DDoS", "Recon"])).to_numpy(); neg = (r.set == "seen_test").to_numpy()
                tg, pg, a = curves(s, pos, neg)
                AUC.append(dict(**key, pipeline=pl, positives="reserved DDoS/Recon capture rows (H4 set)", negatives="seen_test rows (H5 set)",
                                score_storage="float64 text (round-trip)", **a))
                ROC += [dict(**key, pipeline=pl, grid=g, tpr_at_fpr=t, precision_at_recall=p) for g, t, p in zip(GRID, tg, pg)]
    print("Phase V done", len(BIN), flush=True)

    # ---------------- Phase VI (CICIoMT2024 official test, 1,614,182 rows per run)
    for mode, root in (("external", "runs/external"), ("external_sens", "runs/external_sens")):
        P = p6.load_plan(mode); ext = p6.ext_frame(P, mode); famv = ext._family.to_numpy(); fams = sorted(set(famv)); fi = pd.Series(famv).map(fams.index).to_numpy()
        ep6 = pd.read_csv(PROJECT / root / "endpoints_per_run.csv"); A = ["DDoS", "DoS", "Recon"]; known_rows = np.isin(famv, ["Benign", "DDoS", "DoS", "Recon"])
        for d in sorted((PROJECT / root / "runs").glob("*/*__seed*")):
            sc, arm, seed = d.parent.name, d.name.rsplit("__seed", 1)[0], int(d.name.rsplit("__seed", 1)[1])
            classes = json.loads((d / "metrics.json").read_text())["known_classes"]; z = np.load(d / f"external_{mode}_rows.npz")
            cm = np.bincount(fi * len(classes) + z["closed_pred"].astype(int), minlength=len(fams) * len(classes)).reshape(len(fams), len(classes))
            key = dict(phase="VI", analysis=mode, scenario=sc, arm=arm, seed=seed)
            CM += [dict(**key, true_family=f, pred_class=c, count=int(cm[i, j])) for i, f in enumerate(fams) for j, c in enumerate(classes)]
            for scope, sf, scl in (("endpoint_scope_DDoS_DoS_Recon_rows", A, A), ("all_rows_incl_MQTT_Spoofing", fams, classes)):
                CLS += [dict(**key, scope=scope, **r) for r in per_class(cm, fams, classes, sf, scl)]
            ben = fams.index("Benign"); bi = classes.index("Benign")
            tn = cm[ben, bi]; fp = cm[ben].sum() - tn; fn = np.delete(cm, ben, 0)[:, bi].sum(); tp = np.delete(cm, ben, 0).sum() - fn
            BIN.append(dict(**key, tp_attack=int(tp), fn_attack_as_benign=int(fn), fp_benign_as_attack=int(fp), tn_benign=int(tn)))
            e = ep6[(ep6.scenario == sc) & (ep6.arm == arm) & (ep6.seed == seed)]
            if len(e):
                f1s = [r["f1"] for r in per_class(cm, fams, classes, A, A)]
                CHK.append(dict(**key, endpoint="f1_known", stored=float(e.f1_known.iloc[0]), recomputed_from_counts=float(np.mean(f1s))))
            if "F_score_norm" in z.files:
                for pl in ("F", "R"):
                    s = z[f"{pl}_score_norm"]
                    for novel in ("MQTT", "Spoofing"):
                        tg, pg, a = curves(s, famv == novel, known_rows)
                        runner = float(e[f"{pl}_auroc_novel_vs_known"].iloc[0]) if novel == "MQTT" and len(e) and f"{pl}_auroc_novel_vs_known" in e else np.nan
                        AUC.append(dict(**key, pipeline=pl, positives=f"{novel} rows", negatives="known-family rows (Benign, DDoS, DoS, Recon)",
                                        score_storage="float32 (saved copy; runner used float64)", runner_auroc_float64=runner, **a))
                        ROC += [dict(**key, pipeline=pl, novel_family=novel, grid=g, tpr_at_fpr=t, precision_at_recall=p) for g, t, p in zip(GRID, tg, pg)]
        print(mode, "done", len(BIN), flush=True); p6._EXT.clear()

    cm = pd.DataFrame(CM); cls = pd.DataFrame(CLS); b = pd.DataFrame(BIN)
    n = b.tp_attack + b.fn_attack_as_benign + b.fp_benign_as_attack + b.tn_benign
    b["attack_recall"] = b.tp_attack / (b.tp_attack + b.fn_attack_as_benign); b["benign_false_alarm_rate"] = b.fp_benign_as_attack / (b.fp_benign_as_attack + b.tn_benign)
    b["attack_precision"] = b.tp_attack / (b.tp_attack + b.fp_benign_as_attack); b["binary_accuracy"] = (b.tp_attack + b.tn_benign) / n
    b["binary_f1_attack"] = 2 * b.attack_precision * b.attack_recall / (b.attack_precision + b.attack_recall)
    b["balanced_accuracy"] = (b.attack_recall + 1 - b.benign_false_alarm_rate) / 2
    cm.to_csv(OUT / "posthoc_confusion_counts_long.csv.gz", index=False); cls.to_csv(OUT / "posthoc_per_class_metrics.csv.gz", index=False)
    b.to_csv(OUT / "posthoc_binary_benign_attack.csv.gz", index=False); pd.DataFrame(ROC).to_csv(OUT / "posthoc_novelty_roc_pr_grid.csv.gz", index=False)
    auc = pd.DataFrame(AUC); auc.to_csv(OUT / "posthoc_novelty_auc_ap.csv", index=False); chk = pd.DataFrame(CHK); chk["abs_diff"] = (chk.stored - chk.recomputed_from_counts).abs()
    chk.to_csv(OUT / "endpoint_reproduction_check.csv.gz", index=False)
    k = ["phase", "analysis", "scenario", "arm"]
    wide = cls[cls.scope.str.startswith("endpoint")].pivot_table(index=k + ["seed"], columns="cls", values=["precision", "recall", "f1"]); wide.columns = [f"{m}_{c}" for m, c in wide.columns]
    seed = wide.join(b.set_index(k + ["seed"])[["attack_recall", "attack_precision", "benign_false_alarm_rate", "binary_f1_attack", "balanced_accuracy"]]).reset_index()
    seed.round(6).to_csv(OUT / "posthoc_summary_per_seed.csv", index=False)
    g = seed.drop(columns="seed").groupby(k); summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("n_seeds"))
    summ.round(6).to_csv(OUT / "posthoc_summary_per_scenario_arm.csv")
    au = auc.groupby(k + ["pipeline", "positives"])[["auroc", "average_precision", "op_tpr", "op_fpr", "op_precision", "n_score_eq_1"]].mean()
    au.round(6).to_csv(OUT / "posthoc_novelty_summary_per_scenario_arm.csv")
    rep = dict(runs_phase5=int((b.phase == "V").sum()), runs_phase6=int((b.phase == "VI").sum()), novelty_runs=len(auc) // 1,
               endpoint_reproduction_max_abs_diff=float(chk.abs_diff.max()),
               float32_auroc_max_abs_diff_vs_runner=float((auc.auroc - auc.get("runner_auroc_float64")).abs().max()) if "runner_auroc_float64" in auc else None)
    (OUT / "posthoc_report.json").write_text(json.dumps(rep, indent=1)); print(rep)


if __name__ == "__main__":
    main()
