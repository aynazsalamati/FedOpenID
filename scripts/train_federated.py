"""FedOpenID training/evaluation CLI (backward compatible with the historical train_federated.py flags).

Data sources (exactly one):
  --data ROOT --manifest M            raw CICIoT2023 CSVs; every row re-hashed against the manifest
  --prepared-dev CACHE --manifest M   historical development cache; both checksums verified
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedopenid.artifacts import Bundle, save_bundle  # noqa: E402
from fedopenid.data.ciciot2023 import DEV_ROLES, ROLES, load_manifest_rows, load_verified_cache  # noqa: E402
from fedopenid.evaluation import compute_metrics, confusion, per_client, per_family  # noqa: E402
from fedopenid.hashing import sha256_file  # noqa: E402
from fedopenid.provenance import RunRecord  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402
from fedopenid.simulation import LEGACY_PROFILES, SimConfig, run_simulation  # noqa: E402


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data'); ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--prepared-dev', help='Directory of the verified development-only cache')
    ap.add_argument('--prepared-cache', help='Execution cache built by scripts/phase5_build_exec_cache.py from --manifest (plan v1.3); '
                    'SHA-256 verified; reserved test rows are a separate file read only when the test role is requested')
    ap.add_argument('--source-sha256', help='JSON {source: sha256}; pins every raw source file')
    ap.add_argument('--clients', type=int, default=4); ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--steps', type=int, default=10); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--rho', type=float, default=.05); ap.add_argument('--delay-rounds', type=int, default=0)
    ap.add_argument('--buffer-size', type=int, default=5000); ap.add_argument('--queue-size', type=int, default=200)
    ap.add_argument('--omega', type=float, default=.2)
    ap.add_argument('--scenario', choices=['balanced', 'noniid_drift'], default='balanced')
    ap.add_argument('--class-balance', action='store_true')
    ap.add_argument('--score-mode', choices=['softmax', 'prototype'], default='softmax')
    ap.add_argument('--development', action='store_true', help='Evaluate known validation + development unknown; test rows are never loaded')
    ap.add_argument('--ablation', choices=['full', 'no-consistency', 'no-quality', 'no-shift', 'fedavg', 'sample-count'], default='full')
    ap.add_argument('--hidden', type=int, nargs='+', default=[32], help='Hidden widths (one value = historical single layer)')
    ap.add_argument('--init', choices=['legacy', 'he'], default=None)
    ap.add_argument('--known-only', action='store_true', help='Remove every unknown-family row before assignment; rejection disabled')
    ap.add_argument('--reference', choices=['federated', 'central', 'local'], default='federated')
    # stress / scarcity / diagnostics options (formerly separate scripts)
    ap.add_argument('--legacy-profile', choices=sorted(LEGACY_PROFILES), default='main')
    ap.add_argument('--allocation', choices=['legacy', 'dirichlet', 'restricted_ownership'], default=None)
    ap.add_argument('--repair', choices=['none', 'random_donor', 'owner_first'], default=None)
    ap.add_argument('--xi', type=float, default=.2); ap.add_argument('--exponent', type=float, default=1.)
    ap.add_argument('--alpha', type=float, default=.5); ap.add_argument('--quantity-skew', type=float, default=1.)
    ap.add_argument('--noise-clients', type=int, default=0); ap.add_argument('--noise-rate', type=float, default=0.)
    ap.add_argument('--participation', type=float, default=1.)
    ap.add_argument('--participation-mode', choices=['pre_training', 'legacy_post_training'], default='pre_training')
    ap.add_argument('--participation-schedule', default=None,
                    help='JSON file {"schedule": [[client ids], ...]} generated before training (one list per round)')
    # V2 candidate modules (Phase III-A); defaults = V1
    ap.add_argument('--clip-mode', choices=['fixed', 'median'], default='fixed')
    ap.add_argument('--clip-median-mult', type=float, default=1.)
    ap.add_argument('--reference-mode', choices=['ema_aggregate', 'loo_ema', 'geomedian_ema', 'coordmedian_ema'], default='ema_aggregate')
    ap.add_argument('--quality-mode', choices=['ema_r0', 'bias_corrected'], default='ema_r0')
    ap.add_argument('--shift-mode', choices=['v1', 'off', 'class_preserving'], default='v1')
    ap.add_argument('--attack-clients', type=int, default=1)
    ap.add_argument('--aggregator', choices=['mean', 'coord_median', 'trimmed_mean', 'geomedian', 'centered_clip'], default='mean')
    ap.add_argument('--preset', choices=['v1', 'v2'], default='v1', help='v2 = --clip-mode median --reference-mode geomedian_ema --shift-mode off')
    ap.add_argument('--prox-mu', type=float, default=0.)
    ap.add_argument('--dropout', type=float, default=0., help='Probability that a selected client update fails to arrive')
    ap.add_argument('--update-scale', type=float, default=1.)
    ap.add_argument('--subsample-per-role-family', type=int, default=0,
                    help='Deterministic per (role, family) cap chosen by hash of (source,row); 0 = all rows')
    ap.add_argument('--schema', default=None, help='feature_schema.json path (default: configs/feature_schema.json)')
    return ap


def config_from_args(a) -> SimConfig:
    prof = dict(LEGACY_PROFILES[a.legacy_profile])
    if a.allocation: prof['allocation'] = a.allocation
    if a.repair: prof['repair'] = a.repair
    init = a.init or prof.get('init', 'legacy' if len(a.hidden) == 1 else 'he')
    hidden = tuple(a.hidden)
    if a.legacy_profile == 'deep_gate' and len(hidden) == 1:
        hidden = (hidden[0], hidden[0])
    if a.preset == 'v2':
        from fedopenid.simulation import V2_PRIMARY
        a.clip_mode, a.reference_mode, a.shift_mode = V2_PRIMARY['clip_mode'], V2_PRIMARY['reference_mode'], V2_PRIMARY['shift_mode']
    sched = None
    if a.participation_schedule:
        sched = tuple(tuple(int(k) for k in r) for r in json.loads(Path(a.participation_schedule).read_text())['schedule'])
    return SimConfig(participation_schedule=sched, clip_mode=a.clip_mode, clip_median_mult=a.clip_median_mult,
                     reference_mode=a.reference_mode, quality_mode=a.quality_mode, shift_mode=a.shift_mode, prox_mu=a.prox_mu,
                     attack_clients=a.attack_clients, aggregator=a.aggregator, clients=a.clients, rounds=a.rounds, steps=a.steps, seed=a.seed, rho=a.rho, delay_rounds=a.delay_rounds,
                     buffer_size=a.buffer_size, queue_size=a.queue_size, omega=a.omega, scenario=a.scenario,
                     allocation=prof['allocation'], repair=prof['repair'], alpha=a.alpha, quantity_skew=a.quantity_skew,
                     class_balance=a.class_balance, score_mode=a.score_mode,
                     evaluation='development' if a.development else 'test', ablation=a.ablation, hidden=hidden, init=init,
                     known_only=a.known_only, reference=a.reference, xi=a.xi, exponent=a.exponent,
                     noise_clients=a.noise_clients, noise_rate=a.noise_rate, update_scale=a.update_scale,
                     participation=a.participation, participation_mode=a.participation_mode, dropout=a.dropout).validate()


def load_execution_cache(cache_dir, manifest, roles):
    """Exactly the DataFrame load_manifest_rows(roles=ROLES) returned at build time, restricted to `roles`. Known-role rows and
    reserved test rows live in separate pickles; the reserved file is opened only if 'test' is requested."""
    c = Path(cache_dir); meta = json.loads((c / 'cache_metadata.json').read_text())
    if sha256_file(manifest) != meta['manifest_sha256']:
        raise ValueError('execution cache was built from a different manifest')
    parts = []
    for name, want_test in (('known_roles.pkl', False), ('reserved_test.pkl', True)):
        if want_test and 'test' not in roles:
            continue
        if sha256_file(c / name) != meta['files'][name]:
            raise ValueError(f'execution cache file hash mismatch: {name}')
        d = pd.read_pickle(c / name)
        if d['_split'].eq('test').any() != want_test or (want_test and not d['_split'].eq('test').all()):
            raise ValueError(f'role separation violated in {name}')
        parts.append(d)
    d = pd.concat(parts).sort_values('_order', kind='stable')
    d = d[d['_split'].isin(roles)].drop(columns='_order').reset_index(drop=True)
    return d, dict(source='execution cache (plan v1.3; built from raw CSV with source and row hashes verified)', cache=str(c.resolve()),
                   cache_files_sha256=meta['files'])


def deterministic_subsample(data, cap):
    if cap <= 0:
        return data
    key = (data['_source'].astype(str) + ':' + data['_row'].astype(str)).map(lambda s: int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little'))
    data = data.assign(_key=key).sort_values(['_split', '_family', '_key'])
    return data.groupby(['_split', '_family'], sort=False).head(cap).drop(columns='_key').sort_values(['_source', '_row']).reset_index(drop=True)


def main(argv=None):
    ap = build_parser(); a = ap.parse_args(argv)
    dest = Path(a.out); dest.mkdir(parents=True, exist_ok=True)
    rec = RunRecord(dest, 'train_federated')
    try:
        cfg = config_from_args(a)
        if a.reference != 'federated' and a.score_mode == 'prototype' and a.reference == 'local':
            ap.error('local reference supports softmax scoring only')
        schema = FeatureSchema.load(Path(a.schema) if a.schema else None); mapping = LabelMapping.load()
        roles = DEV_ROLES if a.development else ROLES
        provenance = dict(manifest=str(Path(a.manifest).resolve()), manifest_sha256=sha256_file(a.manifest), schema_id=schema.schema_id,
                          label_mapping_sha256=sha256_file(Path(__file__).resolve().parents[1] / 'configs' / 'label_mapping.json'))
        if a.prepared_cache:
            data, cprov = load_execution_cache(a.prepared_cache, a.manifest, roles)
            provenance.update(cprov)
        elif a.prepared_dev:
            if not a.development:
                ap.error('--prepared-dev requires --development')
            data = load_verified_cache(a.prepared_dev, a.manifest, schema, mapping)
            provenance.update(source='verified development cache', cache=str(Path(a.prepared_dev).resolve()),
                              cache_sha256=sha256_file(Path(a.prepared_dev) / 'development.csv.gz'))
        else:
            if not a.data:
                ap.error('--data is required without --prepared-dev')
            src = json.loads(Path(a.source_sha256).read_text()) if a.source_sha256 else None
            data = load_manifest_rows(a.data, a.manifest, schema, mapping, roles=roles, verify_hash=True, source_sha256=src,
                                      progress=lambda m: None)
            provenance.update(source='raw CSV (row hashes verified)', data_root=str(Path(a.data).resolve()),
                              source_sha256_file=(sha256_file(a.source_sha256) if a.source_sha256 else None))
        data = deterministic_subsample(data, a.subsample_per_role_family)
        rec.update(seed=a.seed, config=vars(a), data_provenance=provenance)
        res = run_simulation(data, schema.features, cfg, log=lambda m: print(m, flush=True))
        known = res['known']; pred = res['predictions']; open_set = not cfg.known_only
        metrics = compute_metrics(pred, known, open_set)
        metrics.update(score_mode=cfg.score_mode, execution=cfg.reference, ablation=cfg.ablation,
                       evaluation=('development (val reused for client quality)' if a.development else 'test'),
                       known_classes=known, features=list(schema.features), known_only=cfg.known_only,
                       warning='Simulation; file partition is not proven session-independent; simulated clients and drift.')
        # outputs
        pred.to_csv(dest / 'predictions.csv', index=False)
        res['calibration_scores'].to_csv(dest / 'calibration_scores.csv', index=False)
        res['rounds'].to_csv(dest / 'rounds.csv', index=False)
        res['weight_diagnostics'].to_csv(dest / 'weight_diagnostics.csv', index=False)
        res['round_weight_diagnostics'].to_csv(dest / 'round_weight_diagnostics.csv', index=False)
        res['convergence'].to_csv(dest / 'convergence.csv', index=False)
        res['communication'].to_csv(dest / 'communication.csv', index=False)
        res['scenario_counts'].to_csv(dest / 'scenario_counts.csv', index=False)
        res['preprocessing_rows'].to_csv(dest / 'preprocessing_initial_rows.csv', index=False)
        res['counts'].to_csv(dest / 'sample_counts.csv', index=False)
        res['client_assignment'].to_csv(dest / 'client_assignment.csv', index=False)
        per_client(pred).to_csv(dest / 'per_client_metrics.csv', index=False)
        per_family(pred, known).to_csv(dest / 'per_family_metrics.csv', index=False)
        confusion(pred, known).to_csv(dest / 'confusion_matrix.csv')
        (dest / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
        (dest / 'config.json').write_text(json.dumps(vars(a), indent=2), encoding='utf8')
        (dest / 'sim_config.json').write_text(json.dumps(res['config'], indent=2, default=list), encoding='utf8')
        save_bundle(dest, res, schema.schema_id, extra=dict(data_provenance=provenance))
        np.savez(dest / 'round_checkpoints.npz', val_index=res['val_index'], round_val_pred=res['round_val_pred'],
                 **{f'round{t}_arr_{i}': v for t, rp in enumerate(res['round_params']) for i, v in enumerate(rp)})
        np.savez(dest / 'initial_model.npz', **{f'arr_{i}': v for i, v in enumerate(res['initial_params'])})
        # protocol checks
        checks = {}
        rounds = res['rounds']
        if cfg.reference == 'federated':
            ws = rounds[~rounds['skipped_round']].groupby('round')['weight'].sum()
            checks['weights_sum_to_one'] = bool(np.allclose(ws.to_numpy(), 1.0, atol=1e-12)) and len(ws) > 0
            checks['max_abs_weight_sum_error'] = float(np.abs(ws - 1).max()) if len(ws) else None
            checks['non_arrived_clients_have_zero_weight'] = bool((rounds.loc[~rounds['arrived'], 'weight'] == 0).all())
        checks['calibration_rows_known_only'] = set(res['roles']['calibration_families']) <= set(known)
        checks['training_families'] = res['roles']['train_families']
        checks['unknown_families_never_in_training'] = not (set(res['roles']['unknown_families_in_evaluation']) & set(res['roles']['train_families']))
        ca = res['client_assignment']
        checks['roles_disjoint_by_row'] = not ca.duplicated(['_source', '_row']).any()
        checks['roles_disjoint_by_source_file'] = bool(ca.groupby('_source')['_split'].nunique().max() == 1)
        # reload check
        b = Bundle(dest)
        frame = data.set_index(['_source', '_row']).loc[list(zip(pred['_source'], pred['_row']))].reset_index()
        rp = b.predict(frame, pred['_client'].to_numpy(), open_set=open_set)
        same = (np.array_equal(rp['score'].to_numpy(), pred['score'].to_numpy()) and np.array_equal(rp['rejected'].to_numpy(), pred['rejected'].to_numpy())
                and (rp['predicted_known'].to_numpy() == pred['predicted_known'].to_numpy()).all()
                and all(np.array_equal(rp[f'prob_{c}'].to_numpy(), pred[f'prob_{c}'].to_numpy()) for c in known))
        checks['reloaded_bundle_predictions_identical'] = bool(same)
        if not same:
            checks['reload_max_abs_score_diff'] = float(np.abs(rp['score'].to_numpy() - pred['score'].to_numpy()).max())
        # metrics recomputed from the saved file
        disk = pd.read_csv(dest / 'predictions.csv', float_precision='round_trip')  # exact float parse (default parser is lossy; breaks near-tied AUPRC)
        m2 = compute_metrics(disk, known, open_set)
        def _same(u, v):
            if u is None or v is None:
                return u is None and v is None
            return u == v if isinstance(u, str) else abs(u - v) < 1e-12
        checks['metrics_recomputed_from_predictions_csv_equal'] = all(_same(metrics[k], m2[k]) for k in m2)
        (dest / 'protocol_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf8')
        payload = res['communication'].sum(numeric_only=True).to_dict()
        (dest / 'resource_measurements.json').write_text(json.dumps({'timing': res['timing'], 'communication_totals': payload,
            'model_bytes_per_transfer': res['model_bytes'], 'assumption': 'Logical unicast payloads; no network, headers or retries.'}, indent=2), encoding='utf8')
        failed = [k for k, v in checks.items() if v is False]
        rec.update(sample_counts=res['counts'].to_dict('records'), metrics=metrics, protocol_checks=checks)
        print(json.dumps({k: metrics[k] for k in ('known_accuracy', 'known_macro_f1_before_rejection', 'known_rejection_rate', 'unknown_recall', 'unknown_auroc')}, indent=1))
        if failed:
            raise AssertionError(f'Protocol checks failed: {failed}')
        rec.finish(0)
        return 0
    except SystemExit as e:
        rec.finish(int(e.code or 0) if isinstance(e.code, int) else 2, error=str(e)); raise
    except Exception as e:  # noqa: BLE001
        rec.finish(1, error=''.join(traceback.format_exception(e)))
        raise


if __name__ == '__main__':
    sys.exit(main())
