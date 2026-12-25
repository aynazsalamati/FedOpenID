"""Simulated client assignment policies (always terminating, feasibility-checked)."""
from __future__ import annotations

import numpy as np

DEFAULT_OWNERS = {'Benign': [0, 1], 'DDoS': [0, 2], 'DoS': [1], 'Mirai': [2, 3], 'Recon': [3]}


class AllocationError(ValueError):
    pass


def assign_known_roles(data, rng, clients, scenario, allocation, alpha=.5, quantity_skew=1., owners=None,
                       owner_alpha=.1, legacy_floor=True):
    """Assign train/val/cal rows (labels used for stratification of these known roles only)."""
    client = np.full(len(data), -1, dtype=int)
    for _, g in data[data['_split'].isin(['train', 'val', 'cal'])].groupby(['_split', '_family']):
        ids = rng.permutation(g.index.to_numpy())
        if scenario == 'noniid_drift' and g['_split'].iloc[0] == 'train':
            if allocation == 'legacy':
                proportions = rng.dirichlet(np.full(clients, 0.5)); client[ids] = rng.choice(clients, size=len(ids), p=proportions)
            elif allocation == 'dirichlet':
                proportions = rng.dirichlet(np.full(clients, alpha))
                proportions *= np.geomspace(1, quantity_skew, clients)
                proportions /= proportions.sum()
                if legacy_floor and (clients > 4 or alpha < .5):
                    proportions = .95 * proportions + .05 / clients
                client[ids] = rng.choice(clients, size=len(ids), p=proportions)
            elif allocation == 'restricted_ownership':
                owners = owners or DEFAULT_OWNERS
                family = g['_family'].iloc[0]
                if family not in owners:
                    raise AllocationError(f'No owner declared for family {family}')
                available = owners[family]
                if max(available) >= clients:
                    raise AllocationError('Owner index exceeds client count')
                probabilities = rng.dirichlet(np.full(len(available), owner_alpha))
                client[ids] = rng.choice(available, size=len(ids), p=probabilities)
            else:
                raise AllocationError(f'Unknown allocation {allocation!r}')
        else:
            client[ids] = np.arange(len(ids)) % clients
    return client


def assign_evaluation(data, client, seed, clients):
    """Evaluation rows are assigned independently of their family labels."""
    evaluation_rng = np.random.default_rng(seed + 1000003)
    for role in ('dev_unknown', 'test'):
        ids = np.flatnonzero(data['_split'].eq(role).to_numpy())
        if len(ids):
            client[ids] = evaluation_rng.integers(0, clients, size=len(ids))
    return client


def repair_min_support(data, client, clients, minimum, policy, scenario_rng, owners=None):
    """Guarantee every client >= minimum training rows; raises instead of looping when infeasible."""
    train_mask = data['_split'].eq('train').to_numpy()
    train_rows = np.flatnonzero(train_mask)
    if policy == 'none':
        return client
    total = len(train_rows)
    if total < minimum * clients:
        raise AllocationError(f'Infeasible minimum support: {total} training rows < {minimum} x {clients} clients')
    if policy == 'random_donor':  # historical stress behaviour, now provably terminating
        for k in range(clients):
            guard = 0
            while int((client[train_rows] == k).sum()) < minimum:
                donor = np.argmax(np.bincount(client[train_rows], minlength=clients))
                move = scenario_rng.choice(train_rows[client[train_rows] == donor])
                client[move] = k
                guard += 1
                if guard > total:
                    raise AllocationError('Minimum-support repair did not converge')
        return client
    if policy == 'owner_first':  # historical scarcity behaviour
        owners = owners or DEFAULT_OWNERS
        counts = np.bincount(client[train_mask], minlength=clients)
        families = data['_family'].to_numpy()
        for recipient in range(clients):
            allowed = [family for family, members in owners.items() if recipient in members]
            while counts[recipient] < minimum:
                eligible = np.flatnonzero(train_mask & np.isin(families, allowed) & (client != recipient) & (counts[client] > minimum))
                if not len(eligible):
                    raise AllocationError(f'Cannot restore minimum support for client {recipient}')
                row = eligible[0]
                counts[client[row]] -= 1; client[row] = recipient; counts[recipient] += 1
        return client
    raise AllocationError(f'Unknown repair policy {policy!r}')


def label_independent_assignment(keys, clients, seed):
    """Deterministic, label-independent client assignment for external data (hash of row identity)."""
    import hashlib
    out = np.empty(len(keys), dtype=int)
    for i, key in enumerate(keys):
        digest = hashlib.blake2b(f'{seed}:{key}'.encode(), digest_size=8).digest()
        out[i] = int.from_bytes(digest, 'little') % clients
    return out
