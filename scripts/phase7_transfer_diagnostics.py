"""Phase VII descriptive diagnostics of weak CICIoT2023 -> CICIoMT2024 transfer. Read-only with respect to all models and results:
no model is trained, tuned or rescored. Uses the frozen 26-feature primary schema, the CICIoT2023 development training role
(the rows every Phase VI model was fitted on) and the CICIoMT2024 official test cache. Outputs go to runs/phase7/transfer/.
    .venv/Scripts/python.exe scripts/phase7_transfer_diagnostics.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors

PROJECT = Path(__file__).resolve().parents[1]; O = PROJECT / "runs/phase7/transfer"; O.mkdir(parents=True, exist_ok=True)
P = json.loads((PROJECT / "EXTERNAL_EVALUATION_PLAN.json").read_text()); FE = P["modes"]["external"]["schema_features"]
dev = pd.read_pickle(PROJECT / "data_manifests/exec_cache_dev_seen/known_roles.pkl")
tr = dev[dev._split == "train"].reset_index(drop=True)
ext = pd.read_pickle(PROJECT / P["modes"]["external"]["ext_cache"]).sort_values("_order").reset_index(drop=True)
ext["_file"] = ext._source.map(lambda s: Path(s).name.replace("_test.pcap.csv", ""))
KNOWN = ["Benign", "DDoS", "DoS", "Recon"]
rng = np.random.default_rng(20261219)

# 1. class composition of the training role
comp = tr._family.value_counts().rename("train_rows").to_frame(); comp["train_share"] = comp.train_rows / len(tr)
ec = ext._family.value_counts().rename("ext_test_rows"); comp = comp.join(ec, how="outer"); comp["ext_share"] = comp.ext_test_rows / len(ext)
comp.to_csv(O / "class_composition.csv")

# 2. per-feature shift, per known family: KS statistic, medians, share of external values outside the training range
rows = []
for fam in KNOWN + ["ALL_KNOWN"]:
    a = tr[tr._family.isin(KNOWN)] if fam == "ALL_KNOWN" else tr[tr._family == fam]
    b = ext[ext._family.isin(KNOWN)] if fam == "ALL_KNOWN" else ext[ext._family == fam]
    for f in FE:
        x, y = a[f].to_numpy(float), b[f].to_numpy(float)
        ys = y if len(y) <= 200000 else rng.choice(y, 200000, replace=False)
        rows.append(dict(family=fam, feature=f, ks=ks_2samp(x, ys).statistic, train_median=np.median(x), ext_median=np.median(y),
                         train_zero_share=np.mean(x == 0), ext_zero_share=np.mean(y == 0),
                         ext_outside_train_range=np.mean((y < x.min()) | (y > x.max()))))
S = pd.DataFrame(rows); S.to_csv(O / "feature_shift_by_family.csv", index=False)

# 3. raw-feature 1-NN agreement: for each external test file, the CICIoT2023 training family of the nearest training row
#    (z-scored with training mean/sd). Indicates whether confusion is already present in the shared feature space.
mu, sd = tr[FE].mean(), tr[FE].std().replace(0, 1)
nn = NearestNeighbors(n_neighbors=1).fit(((tr[FE] - mu) / sd).to_numpy())
nnrows = []
for fl, g in ext.groupby("_file"):
    s = g.sample(min(len(g), 3000), random_state=20261219)
    dist, idx = nn.kneighbors(((s[FE] - mu) / sd).to_numpy()); lab = tr._family.to_numpy()[idx[:, 0]]
    r = dict(file=fl, family=g._family.iloc[0], rows=len(g), sampled=len(s), median_nn_dist_z=float(np.median(dist)))
    r.update({f"nn_{k}": float(np.mean(lab == k)) for k in ["Benign", "DDoS", "DoS", "Mirai", "Recon"]})
    r["nn_agrees_with_label"] = float(np.mean(lab == g._family.iloc[0])) if g._family.iloc[0] in KNOWN else np.nan
    r["exact_vector_in_train_share"] = float(s[FE].astype(float).merge(tr[FE].astype(float).drop_duplicates(), how="inner").shape[0] / len(s))
    nnrows.append(r)
NNdf = pd.DataFrame(nnrows); NNdf.to_csv(O / "nn_family_by_file.csv", index=False)
# reference: same statistic within CICIoT2023 (validation role vs training role), the in-domain baseline
va = dev[dev._split == "val"]; d2, i2 = nn.kneighbors(((va[FE] - mu) / sd).to_numpy())
indomain = float(np.mean(tr._family.to_numpy()[i2[:, 0]] == va._family.to_numpy())); indomain_dist = float(np.median(d2))

top = S[S.family == "ALL_KNOWN"].sort_values("ks", ascending=False)
summary = dict(train_rows=len(tr), train_composition=comp.train_rows.dropna().astype(int).to_dict(),
               indomain_val_nn_agreement=indomain, indomain_val_median_nn_dist_z=indomain_dist,
               top10_shifted_features_all_known=top.head(10)[["feature", "ks", "train_median", "ext_median"]].round(4).to_dict("records"),
               mean_ks_by_family=S.groupby("family").ks.mean().round(4).to_dict())
(O / "summary.json").write_text(json.dumps(summary, indent=1, default=float)); print(json.dumps(summary, indent=1, default=float))
print(NNdf.round(3).to_string())
