"""Frozen feature schema and explicit label mapping."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class LabelMappingError(ValueError):
    """Raised when a label is not explicitly mapped."""


class SchemaError(ValueError):
    """Raised when a data source does not satisfy the frozen schema."""


@dataclass(frozen=True)
class FeatureSchema:
    schema_id: str
    features: tuple
    forbidden: frozenset
    status: str

    @classmethod
    def load(cls, path: Path | None = None, variant: str = "internal") -> "FeatureSchema":
        raw = json.loads(Path(path or CONFIG_DIR / "feature_schema.json").read_text(encoding="utf8"))
        forbidden = frozenset(raw.get("forbidden_inputs", []))
        if variant == "internal":
            spec = raw
        elif variant == "transfer_candidate":
            spec = raw["transfer_candidate"]
        else:
            raise SchemaError(f"Unknown schema variant {variant!r}")
        feats = tuple(spec["features"])
        if len(set(feats)) != len(feats) or not feats:
            raise SchemaError("Empty or duplicate feature list")
        bad = [f for f in feats if f in forbidden or f.lower() in {x.lower() for x in forbidden}]
        if bad:
            raise SchemaError(f"Forbidden metadata columns in schema: {bad}")
        return cls(spec["schema_id"], feats, forbidden, spec.get("status", "unknown"))

    def check_header(self, header, source="<source>"):
        header = [str(c).strip() for c in header]
        if len(set(header)) != len(header):
            raise SchemaError(f"{source}: duplicate column names after stripping")
        missing = [f for f in self.features if f not in header]
        if missing:
            raise SchemaError(f"{source}: missing schema features {missing}")
        return header


class LabelMapping:
    def __init__(self, raw: dict):
        self.raw = raw
        self.families = list(raw["families"])
        self.ciciot = dict(raw["ciciot2023"]["fine_to_family"])
        self.iomt_rules = [(re.compile(r["pattern"]), r["fine"], r["family"]) for r in raw["ciciomt2024"]["rules"]]
        proto = raw["internal_protocol_historical"]
        self.known = list(proto["known"])
        self.development_unknown = list(proto["development_unknown"])
        self.internal_unknown = list(proto["internal_exploratory_unknown"])
        for fam in self.ciciot.values():
            if fam not in self.families:
                raise LabelMappingError(f"Family {fam} not declared")
        if set(self.known) & set(self.development_unknown + self.internal_unknown):
            raise LabelMappingError("Known and unknown families overlap")

    @classmethod
    def load(cls, path: Path | None = None) -> "LabelMapping":
        return cls(json.loads(Path(path or CONFIG_DIR / "label_mapping.json").read_text(encoding="utf8")))

    def ciciot_family(self, fine: str) -> str:
        key = str(fine).strip()
        if key not in self.ciciot:
            raise LabelMappingError(f"Unmapped CICIoT2023 label {fine!r}; extend label_mapping.json after review")
        return self.ciciot[key]

    def iomt_label(self, filename: str):
        """Return (fine, family, split) from an official CICIoMT2024 WiFi_and_MQTT CSV file name."""
        name = Path(filename).name
        m = re.match(r"^(?P<stem>.+?)_(?P<split>train|test)\.pcap\.csv$", name)
        if not m:
            raise LabelMappingError(f"Unrecognised CICIoMT2024 file name {name!r}")
        stem = re.sub(r"\d+$", "", m.group("stem"))
        for pattern, fine, family in self.iomt_rules:
            hit = pattern.match(stem)
            if hit:
                return hit.expand(fine), family, m.group("split")
        raise LabelMappingError(f"No CICIoMT2024 rule matches {name!r} (stem {stem!r})")


def legacy_family(label) -> str:
    """Verbatim copy of the historical train_baseline.family() (kept for equivalence testing only)."""
    s = str(label).strip().lower().replace('_', '').replace('-', '').replace(' ', '')
    if s in ('benign', 'benigntraffic', 'benignfinal'): return 'Benign'
    if s.startswith('ddos'): return 'DDoS'
    if s.startswith('dos'): return 'DoS'
    if s.startswith('mirai'): return 'Mirai'
    if s.startswith('recon') or s == 'vulnerabilityscan': return 'Recon'
    if s in ('dictionarybruteforce', 'bruteforce'): return 'BruteForce'
    if s in ('dnsspoofing', 'mitmarpspoofing', 'spoofing'): return 'Spoofing'
    if s in ('backdoormalware', 'browserhijacking', 'commandinjection', 'sqlinjection', 'uploadingattack', 'xss', 'web', 'webbased'): return 'Web'
    raise ValueError(f'Unmapped label {label!r}')
