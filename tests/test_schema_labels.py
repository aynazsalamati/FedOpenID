import json

import pytest

from conftest import PROJECT
from fedopenid.schema import FeatureSchema, LabelMapping, LabelMappingError, SchemaError, legacy_family

M = LabelMapping.load()


def test_all_ciciot_labels_match_historical_family_function():
    for fine, fam in M.ciciot.items():
        assert legacy_family(fine) == fam, fine


def test_every_local_release_label_is_mapped():
    inv = PROJECT / "runs/dataset_audit/ciciot2023/release_inventory.csv"
    if not inv.exists():
        pytest.skip("release audit not run")
    import pandas as pd
    labels = set(pd.read_csv(inv)["folder_label"].dropna())
    assert labels <= set(M.ciciot), labels - set(M.ciciot)


def test_unknown_label_is_an_error_not_a_silent_mapping():
    with pytest.raises(LabelMappingError):
        M.ciciot_family("DDoS-NewAttack")
    with pytest.raises(LabelMappingError):
        M.ciciot_family("1")


def test_frozen_schema_is_the_historical_37_features():
    s = FeatureSchema.load()
    cache = json.loads((PROJECT / "data_manifests/ciciot2023_dev_cache/cache_metadata.json").read_text())
    assert list(s.features) == cache["features"] and len(s.features) == 37
    assert s.status == "frozen"


def test_schema_rejects_missing_feature():
    s = FeatureSchema.load()
    with pytest.raises(SchemaError):
        s.check_header([f for f in s.features if f != "IAT"])


def test_known_and_unknown_protocols_disjoint():
    assert not set(M.known) & set(M.development_unknown + M.internal_unknown)
    ext = M.raw["ciciomt2024"]["external_protocol"]
    assert not set(ext["known_trained"]) & set(ext["external_unknown_candidates"])


@pytest.mark.parametrize("name,fine,family,split", [
    ("Benign_train.pcap.csv", "Benign", "Benign", "train"),
    ("TCP_IP-DDoS-ICMP3_test.pcap.csv", "DDoS-ICMP", "DDoS", "test"),
    ("TCP_IP-DoS-SYN2_train.pcap.csv", "DoS-SYN", "DoS", "train"),
    ("Recon-VulScan_train.pcap.csv", "Recon-VulScan", "Recon", "train"),
    ("ARP_Spoofing_test.pcap.csv", "ARP_Spoofing", "Spoofing", "test"),
    ("MQTT-DoS-Publish_Flood_train.pcap.csv", "MQTT-DoS-Publish_Flood", "MQTT", "train"),
    ("MQTT-Malformed_Data_test.pcap.csv", "MQTT-Malformed_Data", "MQTT", "test"),
])
def test_iomt_filename_labels(name, fine, family, split):
    assert M.iomt_label(name) == (fine, family, split)


@pytest.mark.parametrize("name", ["Benign.pcap.csv", "TCP_IP-Mirai_train.pcap.csv", "Bluetooth-DoS_train.pcap.csv", "random.csv"])
def test_iomt_unmapped_filenames_fail(name):
    with pytest.raises(LabelMappingError):
        M.iomt_label(name)
