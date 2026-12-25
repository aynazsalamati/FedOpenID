"""Single implementation of the FedOpenID simulation and its references.

Execution modes (``reference``):
  federated : FedOpenID / ablations / sample-count / FedAvg aggregation
  central   : pooled verified buffers, one optimiser running the summed client step budget
  local     : each client keeps and trains only its own model (no aggregation, no communication)

Partial participation (``participation_mode``):
  pre_training (corrected, default) : S_t is drawn before local training; only selected clients train,
      update their quality state and upload; arrival R_t subset of S_t is drawn separately
      (``dropout``) and non-finite updates are rejected. Weights are normalised over R_t; an empty
      R_t skips aggregation (model and reference unchanged).
  legacy_post_training (historical) : every client trains, then contributors are drawn; reproduces
      the historical stress scripts and is reported as such.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .aggregation import ABLATIONS, aggregation_weights_masked, c12, clip_factor, consistency, effective_clients
from .allocation import assign_evaluation, assign_known_roles, repair_min_support
from .diagnostics import (cross_entropy, full_gradient_norm, raw_cosine, recency_stats, round_weight_summary,
                          weight_counterfactuals)
from .drift import moment_shift_score
from .model import fit, flatten, forward, init_params
from .preprocessing import Preprocessor
from .scoring import calibrate_threshold, make_prototypes, client_statistics, aggregate_statistics, unknown_scores

LEGACY_PROFILES = {
    # historical script -> engine settings that reproduce it
    "main": dict(allocation="legacy", repair="none"),
    "stress": dict(allocation="dirichlet", repair="random_donor"),
    "diagnostics": dict(allocation="dirichlet", repair="random_donor"),
    "scarcity": dict(allocation="restricted_ownership", repair="owner_first"),
    "deep_gate": dict(allocation="legacy", repair="none", init="he"),
}


@dataclass
class SimConfig:
    clients: int = 4
    rounds: int = 8
    steps: int = 10
    seed: int = 42
    rho: float = .05
    delay_rounds: int = 0
    buffer_size: int = 5000
    queue_size: int = 200
    omega: float = .2
    scenario: str = "balanced"
    allocation: str = "legacy"
    repair: str = "none"
    alpha: float = .5
    quantity_skew: float = 1.
    owner_alpha: float = .1
    min_client_rows: int = 20
    class_balance: bool = False
    score_mode: str = "softmax"
    evaluation: str = "development"  # development (val + dev_unknown) | test
    ablation: str = "full"
    hidden: tuple = (32,)
    init: str = "legacy"
    known_only: bool = False
    reference: str = "federated"
    xi: float = .2
    exponent: float = 1.
    noise_clients: int = 0
    noise_rate: float = 0.
    update_scale: float = 1.
    participation: float = 1.
    participation_mode: str = "pre_training"
    dropout: float = 0.
    participation_schedule: tuple = None
    # ---- V2 candidate modules (Phase III-A); every default reproduces V1 bit-for-bit ----
    clip_mode: str = "fixed"              # fixed (V1, radius R) | median (round-median norm x clip_median_mult, then R)
    clip_median_mult: float = 1.
    reference_mode: str = "ema_aggregate"  # ema_aggregate (V1) | loo_ema | geomedian_ema | coordmedian_ema
    quality_mode: str = "ema_r0"          # ema_r0 (V1, r starts at 1) | bias_corrected (EMA from 0 / (1-(1-beta)^n))
    shift_mode: str = "v1"                # v1 | off (alarm never raises lambda) | class_preserving (recency renormalised within each class)
    attack_clients: int = 1               # number of clients (0..n-1) whose update is multiplied by update_scale
    aggregator: str = "mean"              # mean (V1 weighted mean) | coord_median | trimmed_mean | geomedian | centered_clip (unweighted references)
    trim_beta: float = .25
    prox_mu: float = 0.                   # FedProx proximal coefficient (0 = V1)  # optional pre-generated S_t per round (Phase II Track C); None = engine draw
    lr: float = .03
    batch: int = 128
    weight_decay: float = 1e-4
    lambda_base: float = .01
    lambda_shift: float = .03
    beta_r: float = .2
    q_min: float = .1
    clip_radius: float = 1.
    beta_m: float = .9
    min_val_support: int = 2
    window: int = 50

    def validate(self):
        errs = []
        if min(self.clients, self.rounds, self.steps, self.buffer_size, self.queue_size, self.batch, self.window) < 1: errs.append("clients/rounds/steps/buffer/queue/batch/window must be >= 1")
        if self.delay_rounds < 0: errs.append("delay_rounds >= 0")
        if not 0 < self.rho < 1: errs.append("0 < rho < 1")
        if not 0 <= self.omega <= 1: errs.append("0 <= omega <= 1")
        if self.scenario not in ("balanced", "noniid_drift"): errs.append("scenario")
        if self.allocation not in ("legacy", "dirichlet", "restricted_ownership"): errs.append("allocation")
        if self.repair not in ("none", "random_donor", "owner_first"): errs.append("repair")
        if not self.alpha > 0: errs.append("alpha > 0")
        if not self.quantity_skew > 0: errs.append("quantity_skew > 0")
        if not self.owner_alpha > 0: errs.append("owner_alpha > 0")
        if self.min_client_rows < 2: errs.append("min_client_rows >= 2")
        if self.score_mode not in ("softmax", "prototype"): errs.append("score_mode")
        if self.evaluation not in ("development", "test"): errs.append("evaluation")
        if self.ablation not in ABLATIONS: errs.append("ablation")
        if not self.hidden or min(self.hidden) < 1: errs.append("hidden")
        if self.init not in ("legacy", "he") or (self.init == "legacy" and len(self.hidden) != 1): errs.append("init")
        if self.reference not in ("federated", "central", "local"): errs.append("reference")
        if not 0 <= self.xi <= 1: errs.append("0 <= xi <= 1")
        if not self.exponent >= 0: errs.append("exponent >= 0")
        if not 0 <= self.noise_clients <= self.clients: errs.append("0 <= noise_clients <= clients")
        if not 0 <= self.noise_rate <= 1: errs.append("0 <= noise_rate <= 1")
        if not np.isfinite(self.update_scale): errs.append("update_scale finite")
        if not 0 < self.participation <= 1: errs.append("0 < participation <= 1")
        if self.participation_mode not in ("pre_training", "legacy_post_training"): errs.append("participation_mode")
        if not 0 <= self.dropout < 1: errs.append("0 <= dropout < 1")
        if self.participation_mode == "legacy_post_training" and self.dropout: errs.append("dropout requires pre_training mode")
        if self.clip_mode not in ("fixed", "median") or not self.clip_median_mult > 0: errs.append("clip_mode/clip_median_mult")
        if self.reference_mode not in ("ema_aggregate", "loo_ema", "geomedian_ema", "coordmedian_ema"): errs.append("reference_mode")
        if self.quality_mode not in ("ema_r0", "bias_corrected"): errs.append("quality_mode")
        if self.shift_mode not in ("v1", "off", "class_preserving"): errs.append("shift_mode")
        if not 1 <= self.attack_clients <= self.clients: errs.append("1 <= attack_clients <= clients")
        if self.aggregator not in ("mean", "coord_median", "trimmed_mean", "geomedian", "centered_clip") or not 0 <= self.trim_beta < .5: errs.append("aggregator/trim_beta")
        if not self.prox_mu >= 0: errs.append("prox_mu >= 0")
        if self.participation_schedule is not None:
            sch = self.participation_schedule
            if (self.participation_mode != "pre_training" or self.reference != "federated" or len(sch) != self.rounds
                    or any(len(set(s)) != len(s) or not s or min(s) < 0 or max(s) >= self.clients for s in sch)):
                errs.append("participation_schedule: one non-empty duplicate-free client subset per round (pre_training, federated)")
        if not self.lr > 0 or self.weight_decay < 0 or min(self.lambda_base, self.lambda_shift) < 0: errs.append("optimiser/forgetting")
        if not 0 < self.beta_r <= 1 or not 0 < self.q_min <= 1 or not self.clip_radius > 0 or not 0 <= self.beta_m < 1: errs.append("beta_r/q_min/clip/beta_m")
        if self.reference != "federated" and (self.ablation != "full" or self.participation != 1 or self.dropout or self.update_scale != 1):
            errs.append("central/local references do not aggregate; ablation/participation/update_scale must be default")
        if self.reference == "local" and self.score_mode == "prototype":
            errs.append("local-only reference supports softmax scoring only (no shared encoder for prototypes)")
        if errs:
            raise ValueError("Invalid configuration: " + "; ".join(errs))
        return self


def geometric_median(V, iters=200, eps=1e-10):
    """Weiszfeld iterations (Pillutla et al., 2022); starts from the coordinate-wise median."""
    z = np.median(V, axis=0)
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(V - z, axis=1), eps); w = 1 / d
        z_new = (w[:, None] * V).sum(0) / w.sum()
        if np.linalg.norm(z_new - z) <= 1e-12 * max(1., np.linalg.norm(z)):
            return z_new
        z = z_new
    return z


def v2_robust_pass(a, updates, raw_updates, meta, cdiag, reference, loo_refs, eps=1e-12):
    """V2: adaptive median-norm clipping and/or leave-one-out consistency, after all local updates exist."""
    fin = [k for k in updates if meta[k]["finite"]]
    rad = None
    if a.clip_mode == "median" and fin:
        rad = a.clip_median_mult * float(np.median([meta[k]["update_norm"] for k in fin]))
    for k in updates:
        norm = meta[k]["update_norm"]; dv = flatten(raw_updates[k])
        cf = clip_factor(norm, a.ablation, a.clip_radius)
        if rad is not None and a.ablation != "fedavg" and rad > eps and meta[k]["finite"]:
            cf = min(cf, rad / (norm + eps))          # zero-norm/degenerate rounds: rad <= eps -> no median clip
        updates[k] = [v * cf for v in raw_updates[k]]
        ref_k = loo_refs[k] if a.reference_mode == "loo_ema" else reference
        q = consistency(dv, ref_k, a.q_min)[0]
        meta[k]["consistency"] = q
        cdiag[k].update(consistency=q, cosine_to_reference=raw_cosine(dv, ref_k), clip_factor=float(cf),
                        update_norm_after_clip=float(norm * cf), clip_radius_median=rad)


def v2_reference_update(a, reference, loo_refs, g, w, updates, arrived, K):
    gv = flatten(g); b, cb = a.beta_m, c12(a.beta_m)
    if a.reference_mode == "ema_aggregate":
        return b * reference + cb * gv
    U = np.array([flatten(updates[k]) for k in arrived])
    if a.reference_mode == "geomedian_ema":
        return b * reference + cb * geometric_median(U)
    if a.reference_mode == "coordmedian_ema":
        return b * reference + cb * np.median(U, axis=0)
    # loo_ema: each client's reference excludes its own contribution; the shared reference is kept for logging
    for k in range(K):
        others = [j for j in arrived if j != k]
        if k not in arrived:
            loo_refs[k] = b * loo_refs[k] + cb * gv
        elif others:
            ws = np.array([w[j] for j in others])
            loo_refs[k] = b * loo_refs[k] + cb * (np.array([flatten(updates[j]) for j in others]) * ws[:, None]).sum(0) / ws.sum()
    return b * reference + cb * gv


def robust_aggregate(a, ups, cc_state, p):
    """Reference aggregators (not FedOpenID): Yin et al. 2018 (coordinate median, trimmed mean), Pillutla et al. 2022
    (geometric median / RFA), Karimireddy et al. 2021 (centered clipping, one iteration, tau = median deviation, centre =
    previous aggregate, no worker momentum)."""
    U = np.array([flatten(u) for u in ups])
    if a.aggregator == "coord_median":
        gv = np.median(U, axis=0)
    elif a.aggregator == "trimmed_mean":
        b = int(np.floor(a.trim_beta * len(U))); S = np.sort(U, axis=0); gv = S[b:len(U) - b].mean(0)
    elif a.aggregator == "geomedian":
        gv = geometric_median(U)
    else:
        D = U - cc_state; nd = np.linalg.norm(D, axis=1); tau = float(np.median(nd))
        f = np.where(nd > 1e-12, np.minimum(1, tau / np.maximum(nd, 1e-12)), 1.); gv = cc_state + (D * f[:, None]).mean(0)
    out, i = [], 0
    for v in p:
        out.append(gv[i:i + v.size].reshape(v.shape)); i += v.size
    return out, gv.copy()


V2_PRIMARY = dict(clip_mode="median", reference_mode="geomedian_ema", shift_mode="off")  # Phase III-B primary candidate


class SimulationResult(dict):
    pass


def _role_mask(data, role):
    return data["_split"].eq(role).to_numpy()


def run_simulation(data: pd.DataFrame, features, cfg: SimConfig, log=print) -> SimulationResult:
    cfg.validate()
    a = cfg
    t_all = time.perf_counter()
    data = data[data["_split"].isin(["train", "val", "cal", "dev_unknown", "test"])].copy()
    if a.evaluation == "development":
        data = data[~data["_split"].eq("test")]
    train = data["_split"].eq("train")
    known = ["Benign"] + sorted(set(data.loc[train, "_family"]) - {"Benign"})
    if len(known) < 2 or "Benign" not in set(data.loc[train, "_family"]):
        raise ValueError("Training must include Benign and at least one attack class")
    if a.known_only:
        before = len(data)
        data = data[data["_family"].isin(known)]
        log(f"known-only: removed {before - len(data)} unknown-family rows before assignment")
    data = data.reset_index(drop=True)
    train = data["_split"].eq("train")
    eval_roles = ["val", "dev_unknown"] if a.evaluation == "development" else ["test"]
    if a.evaluation == "development" and not a.known_only:
        du = set(data.loc[data["_split"].eq("dev_unknown"), "_family"])
        if not du or du & set(known):
            raise ValueError("Development unknown families must be present and disjoint from known classes")
    if not set(data.loc[data["_split"].isin(["val", "cal"]), "_family"]).issubset(known):
        raise ValueError("Unknown family in validation or calibration")
    if data.loc[train, list(features)].isna().all().any():
        raise ValueError("Training contains an all-missing feature")
    y = data["_family"].map({c: i for i, c in enumerate(known)}).fillna(-1).to_numpy(dtype=int)
    if (y[data["_split"].isin(["train", "val", "cal"]).to_numpy()] < 0).any():
        raise AssertionError("Unknown rows in train/val/cal")
    if a.known_only and (y < 0).any():
        raise AssertionError("known-only run still contains unknown rows")
    C = len(known); K = a.clients
    rng = np.random.default_rng(a.seed)
    client = assign_known_roles(data, rng, K, a.scenario, a.allocation, a.alpha, a.quantity_skew, None, a.owner_alpha)
    client = assign_evaluation(data, client, a.seed, K)
    scenario_rng = np.random.default_rng(a.seed + 27183)
    client = repair_min_support(data, client, K, a.min_client_rows, a.repair, scenario_rng)
    if (client < 0).any():
        raise AssertionError("Unassigned rows")
    data["_client"] = client
    fitted_y = y.copy()
    noise = np.flatnonzero(train.to_numpy() & (client < a.noise_clients))
    # drawn unconditionally, exactly as in the historical stress scripts (keeps the RNG stream identical)
    selected_noise = noise[scenario_rng.random(len(noise)) < a.noise_rate]
    fitted_y[selected_noise] = (y[selected_noise] + scenario_rng.integers(1, C, size=len(selected_noise))) % C
    if (fitted_y[train.to_numpy()] < 0).any():
        raise AssertionError("Label noise produced an invalid label")
    clients = []
    for k in range(K):
        ids = np.flatnonzero(train.to_numpy() & (client == k)); ids = rng.permutation(ids)
        val = np.flatnonzero(_role_mask(data, "val") & (client == k)); cal = np.flatnonzero(_role_mask(data, "cal") & (client == k))
        if min(len(ids), len(val), len(cal)) < a.min_client_rows:
            raise ValueError(f"Client {k} lacks enough train/validation/calibration samples "
                             f"({len(ids)}/{len(val)}/{len(cal)} < {a.min_client_rows})")
        n = min(a.window, len(ids) // 5)
        if a.scenario == "noniid_drift":
            initial = ids[:4 * n]; later = ids[4 * n:]; later = later[np.argsort(y[later], kind="stable")]; ids = np.concatenate([initial, later])
        clients.append(dict(ids=ids, val=val, cal=cal, ref=ids[:n], initial=4 * n, queue=[], r=1., n=n, cal_age=0, r_m=0., r_n=0))
    initial_ids = np.concatenate([c["ids"][:c["initial"]] for c in clients])
    pre = Preprocessor(features).fit(data.iloc[initial_ids])
    X = pre.transform(data)
    if not np.isfinite(X).all():
        raise FloatingPointError("Non-finite standardised inputs")
    d = X.shape[1]
    p = init_params(rng, d, a.hidden, C, a.init)
    initial_params = [v.copy() for v in p]
    reference = np.zeros_like(flatten(p))
    loo_refs = [np.zeros_like(reference) for _ in range(a.clients)]  # V2 loo_ema only
    cc_state = np.zeros_like(reference)  # centered-clipping centre (previous aggregate)
    local_models = [[v.copy() for v in p] for _ in clients]
    for c in clients:
        n = c["n"]; ids = c["ids"]
        base = [moment_shift_score(X[c["ref"]], X[ids[i * n:(i + 1) * n]]) for i in range(1, 4)]
        c["gamma"] = float(np.quantile(base, .95))
    audit = []
    for k, c in enumerate(clients):
        later = c["ids"][c["initial"]:]; mid = len(later) // 2
        for phase, idx in [("initial", c["ids"][:c["initial"]]), ("early", later[:mid]), ("late", later[mid:])]:
            for cl, name in enumerate(known):
                audit.append({"client": k, "phase": phase, "class": name, "count": int((y[idx] == cl).sum())})
    logs, comm, thresholds, round_times, fit_times = [], [], [], [], []
    round_params, round_val_pred = [], []  # logging-only per-round checkpoints (copies; no RNG)
    wdiag, rdiag, conv = [], [], []  # logging-only diagnostics (no RNG, no effect on training)
    val_all = np.flatnonzero(_role_mask(data, "val"))
    arrival_rng = np.random.default_rng(a.seed + 31337)
    model_bytes = int(sum(v.nbytes for v in p)); H = a.hidden[-1]
    stats_bytes = C * (8 + 2 * H * 8); proto_bcast = C * H * 8 + H * 8 + C * 8
    proto = None
    train_start = time.perf_counter()
    for t in range(a.rounds):
        r0 = time.perf_counter()
        log(f"Round {t + 1}/{a.rounds}")
        buffers, windows, ages_pc = [], [], []
        for c in clients:
            remaining = len(c["ids"]) - c["initial"]
            observed = c["initial"] + int(remaining * (t + 1) / a.rounds)
            verified = c["initial"] + int(remaining * max(0, t + 1 - a.delay_rounds) / a.rounds)
            start = max(0, verified - a.buffer_size)
            buffers.append(c["ids"][start:verified]); windows.append(c["ids"][max(0, observed - a.window):observed])
            ages_pc.append((observed - 1 - np.arange(start, verified)) * a.rounds / max(1, len(c["ids"])))
        if a.reference == "federated":
            n_sel = max(1, round(K * a.participation))
            if a.participation_schedule is not None:
                active = np.array(sorted(a.participation_schedule[t]), dtype=int)
            else:
                active = np.sort(scenario_rng.choice(K, size=n_sel, replace=False)) if (a.participation < 1 or a.participation_mode == "legacy_post_training") else np.arange(K)
        else:
            active = np.arange(K)
        selected = set(active.tolist())
        train_set = set(range(K)) if (a.participation_mode == "legacy_post_training" or a.reference != "federated") else selected
        proto = make_prototypes(p, X, fitted_y, buffers, C) if a.score_mode == "prototype" else None
        updates, meta, arrived, cos_raw = {}, {}, [], {}
        raw_updates, cdiag = {}, {}
        p_before = flatten(p)
        for k, c in enumerate(clients):
            buf = buffers[k]; cur = windows[k]
            ds = moment_shift_score(X[c["ref"]], X[cur]); alarm = int(ds > c["gamma"])
            current_tau = calibrate_threshold(unknown_scores(p, X[c["cal"]], a.score_mode, proto), a.rho)
            flags = unknown_scores(p, X[cur], a.score_mode, proto) > current_tau; rejection = float(flags.mean())
            c["queue"] = list(dict.fromkeys(c["queue"] + cur[flags].tolist()))[-a.queue_size:]
            entry = dict(n=len(buf), drift_score=ds, alarm=alarm, rejection_rate=rejection,
                         rejection_alarm=int(rejection > a.omega), queue_size=len(c["queue"]), trained=k in train_set,
                         selected=k in selected)
            if k in train_set and len(buf):
                ages = ages_pc[k]
                alarm_used = 0 if (a.ablation in ("no-shift", "fedavg") or a.shift_mode == "off") else alarm
                ages_used = np.zeros_like(ages) if a.ablation == "fedavg" else ages
                cd = dict(round=t, client=k, n=len(buf), drift_score=ds, drift_gamma=c["gamma"], alarm=alarm, alarm_used=alarm_used,
                          global_train_loss_before=cross_entropy(p, X[buf], fitted_y[buf]),
                          **recency_stats(ages_used, a.lambda_base + a.lambda_shift * alarm_used))
                f0 = time.perf_counter()
                if a.reference == "central":
                    local = p
                else:
                    start_model = local_models[k] if a.reference == "local" else p
                    local = fit(start_model, X[buf], fitted_y[buf], np.zeros_like(ages) if a.ablation == "fedavg" else ages,
                                0 if (a.ablation in ("no-shift", "fedavg") or a.shift_mode == "off") else alarm, a.steps, a.lr, rng, a.class_balance,
                                a.batch, a.weight_decay, a.lambda_base, a.lambda_shift,
                                class_preserving=(a.shift_mode == "class_preserving"),
                                prox_mu=(a.prox_mu if a.reference == "federated" else 0.))
                fit_times.append(time.perf_counter() - f0)
                if a.reference == "local":
                    local_models[k] = local
                delta = [(u - v) * (a.update_scale if k < a.attack_clients else 1) for u, v in zip(local, p)]
                dv = flatten(delta)
                pred = forward(local, X[c["val"]])[1].argmax(1)
                supported = [i for i in range(C) if (y[c["val"]] == i).sum() >= a.min_val_support]
                f1v = None
                if supported:
                    f1v = f1_score(y[c["val"]], pred, labels=supported, average="macro", zero_division=0)
                    if a.quality_mode == "bias_corrected":
                        c["r_m"] = c12(a.beta_r) * c["r_m"] + a.beta_r * f1v; c["r_n"] += 1
                        c["r"] = c["r_m"] / (1 - c12(a.beta_r) ** c["r_n"])
                    else:
                        c["r"] = c12(a.beta_r) * c["r"] + a.beta_r * f1v
                q, norm = consistency(dv, reference, a.q_min)
                cos_raw[k] = dv
                finite = bool(np.isfinite(dv).all())
                cf_k = clip_factor(norm, a.ablation, a.clip_radius)
                upd = [v * cf_k for v in delta]
                entry.update(quality=c["r"], consistency=q, update_norm=norm, finite=finite, supported_val_classes=len(supported))
                updates[k] = upd; meta[k] = entry; raw_updates[k] = delta
                cd.update(local_train_loss_after=cross_entropy(local, X[buf], fitted_y[buf]),
                          local_val_loss=cross_entropy(local, X[c["val"]], y[c["val"]]), local_val_macro_f1_raw=f1v,
                          quality_ema=c["r"], cosine_to_reference=raw_cosine(dv, reference), consistency=q,
                          update_norm_before_clip=norm, clip_factor=float(cf_k), update_norm_after_clip=float(norm * cf_k))
                cdiag[k] = cd
                if a.reference == "federated" and k in selected and finite:
                    if a.participation_mode == "pre_training" and a.dropout and arrival_rng.random() < a.dropout:
                        entry["arrived"] = False
                    else:
                        entry["arrived"] = True; arrived.append(k)
                else:
                    entry["arrived"] = False
            else:
                entry.update(quality=c["r"], consistency=None, update_norm=None, finite=None, arrived=False, supported_val_classes=None)
                meta[k] = entry
        if a.reference == "federated" and (a.clip_mode != "fixed" or a.reference_mode == "loo_ema") and updates:
            v2_robust_pass(a, updates, raw_updates, meta, cdiag, reference, loo_refs)
        w_full = np.zeros(K); pi_full = np.zeros(K); skipped = False
        if a.reference == "federated":
            if arrived:
                mask = np.zeros(K, dtype=bool); mask[arrived] = True
                q_full = np.array([meta[k]["quality"] for k in range(K)], dtype=float)
                c_full = np.array([meta[k]["consistency"] if meta[k]["consistency"] is not None else 1. for k in range(K)], dtype=float)
                n_full = np.array([meta[k]["n"] for k in range(K)], dtype=float)
                w_full, pi_full = aggregation_weights_masked(n_full, q_full, c_full, mask, a.ablation, a.xi, a.exponent)
                cfw = weight_counterfactuals(n_full, q_full, c_full, mask, a.xi, a.exponent)
                rdiag.append(round_weight_summary(t, arrived, w_full, cfw, updates, raw_updates, a.ablation))
                for k in arrived:
                    qf = 1e-6 + q_full[k]; cfac = c_full[k]
                    cdiag[k].update(sample_count_factor_pi=pi_full[k], quality_factor=qf ** a.exponent, consistency_factor=cfac ** a.exponent,
                                    weight_applied=w_full[k], **{f"weight_if_{r}": cfw[r][k] for r in cfw})
                if a.aggregator == "mean":
                    g = [sum(w_full[k] * updates[k][j] for k in arrived) for j in range(len(p))]
                else:  # established robust aggregators: unweighted, on the raw (unclipped) received updates
                    g, cc_state = robust_aggregate(a, [raw_updates[k] for k in arrived], cc_state, p)
                p = [v + u for v, u in zip(p, g)]
                reference = v2_reference_update(a, reference, loo_refs, g, w_full, updates, arrived, K)
            else:
                skipped = True
                log(f"Round {t + 1}: no successful participants; aggregation skipped")
        elif a.reference == "central":
            pooled = np.concatenate(buffers)
            p = fit(p, X[pooled], fitted_y[pooled], np.concatenate(ages_pc), 0, K * a.steps, a.lr, rng, a.class_balance,
                    a.batch, a.weight_decay, a.lambda_base, a.lambda_shift)
        proto = make_prototypes(p, X, fitted_y, buffers, C) if a.score_mode == "prototype" else None
        thresholds = []
        clean = [k for k in arrived if k >= max(a.noise_clients, (a.attack_clients if a.update_scale != 1 else 0))]
        for k, c in enumerate(clients):
            model_k = local_models[k] if a.reference == "local" else p
            tau = calibrate_threshold(unknown_scores(model_k, X[c["cal"]], a.score_mode, proto), a.rho)
            thresholds.append(tau)
            e = meta[k]
            logs.append(dict(execution=a.reference, round=t, client=k, selected=e["selected"], trained=e["trained"],
                             arrived=e["arrived"], skipped_round=skipped, n=e["n"], quality=e["quality"],
                             consistency=e["consistency"], drift_score=e["drift_score"], alarm=e["alarm"],
                             update_norm=e["update_norm"], finite_update=e["finite"], rejection_rate=e["rejection_rate"],
                             rejection_alarm=e["rejection_alarm"], queue_size=e["queue_size"], weight=w_full[k],
                             sample_weight=pi_full[k], threshold=tau,
                             affected=bool(k < max(a.noise_clients, (a.attack_clients if a.update_scale != 1 else 0)))))
        if a.reference == "federated":
            n_proto = 2 * K if a.score_mode == "prototype" else 0
            comm.append(dict(execution="federated", round=t, selected=len(selected), trained=len(train_set),
                             arrived=len(arrived), skipped=skipped,
                             download_model_bytes=len(selected) * model_bytes,
                             upload_attempt_bytes=sum(1 for k in train_set if k in selected and meta[k]["trained"]) * model_bytes,
                             upload_received_bytes=len(arrived) * model_bytes,
                             wasted_local_training_clients=len(train_set - selected),
                             post_round_broadcast_bytes=0 if skipped else K * model_bytes,
                             prototype_stat_upload_bytes=n_proto * stats_bytes,
                             prototype_broadcast_bytes=n_proto * proto_bcast,
                             effective_clients=effective_clients(w_full[arrived]) if arrived else 0.0))
        else:
            comm.append(dict(execution=a.reference, round=t, selected=0, trained=K, arrived=0, skipped=False,
                             download_model_bytes=0, upload_attempt_bytes=0, upload_received_bytes=0,
                             wasted_local_training_clients=0, post_round_broadcast_bytes=0,
                             prototype_stat_upload_bytes=0, prototype_broadcast_bytes=0, effective_clients=0.0,
                             note=("raw verified buffers pooled centrally (no federated communication; not privacy preserving)"
                                   if a.reference == "central" else "no communication; isolated local models")))
        wdiag.extend(cdiag[k] for k in sorted(cdiag))
        pooled_buf = np.concatenate([b for b in buffers if len(b)])
        if a.reference == "local":
            vl = [cross_entropy(local_models[k], X[c["val"]], y[c["val"]]) * len(c["val"]) for k, c in enumerate(clients)]
            vp = np.concatenate([forward(local_models[k], X[c["val"]])[1].argmax(1) for k, c in enumerate(clients)])
            vy = np.concatenate([y[c["val"]] for c in clients])
            conv.append(dict(round=t, execution=a.reference, global_train_loss=None, global_grad_norm=None,
                             val_loss=float(sum(vl) / len(vy)), val_accuracy=float((vp == vy).mean()),
                             val_macro_f1=float(f1_score(vy, vp, average="macro", zero_division=0)), param_change_norm=None))
        else:
            vp = forward(p, X[val_all])[1].argmax(1)
            conv.append(dict(round=t, execution=a.reference,
                             global_train_loss=cross_entropy(p, X[pooled_buf], fitted_y[pooled_buf]),
                             global_grad_norm=full_gradient_norm(p, X[pooled_buf], fitted_y[pooled_buf]),
                             val_loss=cross_entropy(p, X[val_all], y[val_all]), val_accuracy=float((vp == y[val_all]).mean()),
                             val_macro_f1=float(f1_score(y[val_all], vp, average="macro", zero_division=0)),
                             param_change_norm=float(np.linalg.norm(flatten(p) - p_before))))
        conv[-1].update(round_seconds=time.perf_counter() - r0)
        round_params.append([v.copy() for v in p]); round_val_pred.append(np.asarray(vp, dtype=np.int8))
        round_times.append(time.perf_counter() - r0)
    train_seconds = time.perf_counter() - train_start
    eval_idx = np.flatnonzero(data["_split"].isin(eval_roles).to_numpy())
    if not len(eval_idx):
        raise ValueError("Empty evaluation set")
    i0 = time.perf_counter()
    prob = forward(p, X[eval_idx])[1]
    s = unknown_scores(p, X[eval_idx], a.score_mode, proto)
    if a.reference == "local":
        for k, model in enumerate(local_models):
            mask = client[eval_idx] == k
            if mask.any():
                prob[mask] = forward(model, X[eval_idx[mask]])[1]
                s[mask] = 1 - prob[mask].max(axis=1)
    infer_seconds = time.perf_counter() - i0
    thr = np.array(thresholds)[client[eval_idx]]
    reject = np.zeros(len(eval_idx), dtype=bool) if a.known_only else s > thr
    known_eval = y[eval_idx] >= 0
    if not known_eval.any():
        raise ValueError("Evaluation contains no known-class rows")
    if not a.known_only and known_eval.all():
        raise ValueError("Open-set evaluation requires held-out unknown rows")
    if (y[eval_idx][~known_eval] >= 0).any():
        raise AssertionError("label bookkeeping error")
    cal_frames = []
    for k, c in enumerate(clients):
        model_k = local_models[k] if a.reference == "local" else p
        fr = data.iloc[c["cal"]][["_source", "_row", "_fine", "_family", "_client"]].copy()
        fr["score"] = unknown_scores(model_k, X[c["cal"]], a.score_mode, proto)
        fr["threshold"] = thresholds[k]
        cal_frames.append(fr)
    pred = prob.argmax(1)
    out = data.iloc[eval_idx][[col for col in ("_source", "_row", "_fine", "_family", "_split", "_client") if col in data.columns]].copy()
    out["true_index"] = y[eval_idx]; out["is_unknown"] = ~known_eval; out["score"] = s; out["threshold"] = thr
    out["rejected"] = reject; out["predicted_known"] = [known[i] for i in pred]
    out["final_prediction"] = np.where(reject, "Unknown", out["predicted_known"])
    for j, name in enumerate(known):
        out[f"prob_{name}"] = prob[:, j]
    weights_check = pd.DataFrame(logs).groupby("round")["weight"].sum() if a.reference == "federated" else None
    roles_used = {
        "train_families": sorted(set(data.loc[train, "_family"])),
        "calibration_families": sorted(set(data.loc[data["_split"].eq("cal"), "_family"])),
        "evaluation_roles": eval_roles,
        "unknown_families_in_evaluation": sorted(set(data.iloc[eval_idx].loc[~known_eval, "_family"])),
    }
    counts = data.groupby(["_split", "_family"]).size().rename("rows").reset_index()
    timing = dict(training_rounds_wall_seconds=train_seconds, round_wall_seconds=round_times,
                  mean_local_fit_seconds=float(np.mean(fit_times)) if fit_times else None,
                  evaluation_batch_inference_seconds=infer_seconds, evaluation_samples=int(len(eval_idx)),
                  total_wall_seconds=time.perf_counter() - t_all)
    return SimulationResult(
        config=asdict(a), known=known, initial_params=initial_params, features=list(features), params=p, local_models=local_models,
        preprocessor=pre, thresholds=thresholds, prototypes=proto, predictions=out,
        calibration_scores=pd.concat(cal_frames), rounds=pd.DataFrame(logs), communication=pd.DataFrame(comm),
        scenario_counts=pd.DataFrame(audit), preprocessing_rows=data.iloc[initial_ids][["_source", "_row", "_family", "_split", "_client"]],
        weights_per_round=weights_check, roles=roles_used, counts=counts, timing=timing, model_bytes=model_bytes,
        client_assignment=data[["_source", "_row", "_split", "_family", "_client"]],
        round_params=round_params, round_val_pred=np.array(round_val_pred), val_index=val_all,
        weight_diagnostics=pd.DataFrame(wdiag), round_weight_diagnostics=pd.DataFrame(rdiag), convergence=pd.DataFrame(conv))
