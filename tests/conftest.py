import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from fedopenid.hashing import historical_row_hash  # noqa: E402
from fedopenid.schema import FeatureSchema, LabelMapping  # noqa: E402

SCHEMA = FeatureSchema.load()
EXTRA = ["Time_To_Live", "IGMP"]
LABELS = {"Benign_Final": "Benign", "DDoS-SYN_Flood": "DDoS", "DoS-UDP_Flood": "DoS", "Mirai-udpplain": "Mirai",
          "Recon-PortScan": "Recon", "DictionaryBruteForce": "BruteForce", "XSS": "Web", "DNS_Spoofing": "Spoofing"}
ROLE_BY_FILE = ["train", "val", "cal", "test"]


def _rows(rng, family_index, n):
    d = len(SCHEMA.features)
    centre = np.zeros(d); centre[family_index % d] = 3.0; centre[(3 * family_index + 1) % d] = -2.0
    x = rng.normal(centre, 1.0, size=(n, d))
    x[:, 3:10] = np.round(np.abs(x[:, 3:10]) % 1, 1)  # flag-like columns
    x[:, 10:14] = np.round(np.abs(x[:, 10:14]) * 3)    # integer counts
    return x


@pytest.fixture(scope="session")
def synthetic_ciciot(tmp_path_factory):
    """Folder-labelled per-pcap CSV tree + historical-style manifest with real row hashes."""
    root = tmp_path_factory.mktemp("ciciot") / "raw"
    rng = np.random.default_rng(0)
    entries = []
    for fi, (label, family) in enumerate(LABELS.items()):
        (root / label).mkdir(parents=True)
        nfiles = 4 if family in ("Benign", "DDoS", "DoS", "Mirai", "Recon") else 2
        for j in range(nfiles):
            n = 160
            x = _rows(rng, fi, n)
            frame = pd.DataFrame(x, columns=list(SCHEMA.features))
            frame.insert(2, "Time_To_Live", rng.uniform(30, 120, n)); frame["IGMP"] = 0.0
            frame.loc[rng.random(n) < .01, "Rate"] = np.nan
            path = root / label / f"{label}{j}.pcap.csv"
            frame.to_csv(path, index=False)
            block = pd.read_csv(path); block.columns = block.columns.str.strip()
            xs = block[list(SCHEMA.features)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            h = historical_row_hash(xs, pd.Series([label] * n), pd.Series([family] * n))
            if family in ("Benign", "DDoS", "DoS", "Mirai", "Recon"):
                role = ROLE_BY_FILE[j]
            elif family == "BruteForce":
                role = "dev_unknown"
            else:
                role = "test"
            for r in range(n):
                entries.append(dict(_source=f"CSV\\CSV\\{label}\\{label}{j}.pcap.csv", _row=r, _hash=int(h[r]), _fine=label, _family=family, _split=role))
    manifest = root.parent / "manifest.csv"
    pd.DataFrame(entries).to_csv(manifest, index=False)
    return root, manifest


@pytest.fixture(scope="session")
def synthetic_iomt(tmp_path_factory):
    """Official-style CICIoMT2024 WiFi_and_MQTT/attacks/csv/{train,test} file names (synthetic values)."""
    root = tmp_path_factory.mktemp("iomt") / "WiFi_and_MQTT" / "attacks" / "csv"
    rng = np.random.default_rng(1)
    names = ["Benign", "TCP_IP-DDoS-SYN1", "TCP_IP-DDoS-UDP2", "TCP_IP-DoS-TCP", "Recon-Port_Scan", "Recon-VulScan",
             "ARP_Spoofing", "MQTT-DDoS-Connect_Flood", "MQTT-Malformed_Data"]
    for split in ("train", "test"):
        (root / split).mkdir(parents=True)
        for i, nm in enumerate(names):
            x = _rows(rng, i, 60)
            df = pd.DataFrame(x, columns=list(SCHEMA.features))
            for extra in ("Duration", "Srate", "Drate", "urg_count", "Magnitue", "Radius", "Covariance", "Weight", "IGMP"):
                df[extra] = 0.0
            df.to_csv(root / split / f"{nm}_{split}.pcap.csv", index=False)
    return root
