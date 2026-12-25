"""Write a SYNTHETIC CICIoMT2024-style fixture tree (official file-name layout, random values).

For interface testing only. It contains no real traffic and must never be reported as CICIoMT2024 data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
NAMES = ["Benign", "TCP_IP-DDoS-SYN1", "TCP_IP-DDoS-UDP2", "TCP_IP-DoS-TCP", "TCP_IP-DoS-ICMP1", "Recon-Port_Scan", "Recon-OS_Scan",
         "ARP_Spoofing", "MQTT-DDoS-Connect_Flood", "MQTT-DoS-Publish_Flood", "MQTT-Malformed_Data"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--rows", type=int, default=50); a = ap.parse_args()
    feats = json.loads((PROJECT / "configs/feature_schema.json").read_text())["features"]
    root = Path(a.out) / "WiFi_and_MQTT" / "attacks" / "csv"; rng = np.random.default_rng(2024)
    for split in ("train", "test"):
        (root / split).mkdir(parents=True, exist_ok=True)
        for nm in NAMES:
            df = pd.DataFrame(np.abs(rng.normal(1, 1, (a.rows, len(feats)))), columns=feats)
            for extra in ("Duration", "Srate", "Drate", "urg_count", "Magnitue", "Radius", "Covariance", "Weight", "IGMP"):
                df[extra] = 0.0
            df.to_csv(root / split / f"{nm}_{split}.pcap.csv", index=False)
    (Path(a.out) / "SYNTHETIC_FIXTURE_NOT_REAL_DATA.txt").write_text("Synthetic interface fixture; not CICIoMT2024 data.\n")
    print(root)


if __name__ == "__main__":
    main()
