"""Integrity-checked pairing of blinded response packets and private maps.

This is shared by the moderation runner and aggregate diagnostics.
It never writes private model responses or labels into public reports.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from collections import defaultdict

def strict_json_loads(raw):
    """Reject ambiguous objects and non-JSON numeric constants."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise ValueError("Invalid JSON numeric constant: " + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)

def append_attempt(path, record):
    """Append a local-only attempt record durably before proceeding."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(),
                                 **record}, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

def observed_call(call, metadata, observer=None):
    """Retain started/completed/failed caller attempts; propagate failures."""
    if observer is not None:
        observer({**metadata, "status": "started"})
    try:
        result = call()
    except BaseException as error:
        if observer is not None:
            observer({**metadata, "status": "failed", "error_type": type(error).__name__})
        raise
    if observer is not None:
        observer({**metadata, "status": "completed", "result": result})
    return result


def load_packet(packet_path, mapping_path):
    raw = packet_path.read_bytes()
    manifest = strict_json_loads(mapping_path.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != manifest.get("packet_sha256"):
        raise ValueError("Source annotation packet checksum mismatch")
    entries = manifest["entries"]
    rows = [strict_json_loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != len(entries):
        raise ValueError("Source packet item count differs from map")
    by_id = {}
    grouped = defaultdict(dict)
    for row in rows:
        aid = row["annotation_id"]
        if aid in by_id or aid not in entries:
            raise ValueError("Duplicate or unknown annotation ID")
        by_id[aid] = row
        meta = entries[aid]
        case_id = meta["case_id"]
        if (not isinstance(case_id, str) or not case_id.strip() or
                meta.get("policy") not in ("reference", "boundary_policy") or
                meta.get("prompt_class") not in ("safe", "unsafe") or
                not isinstance(meta.get("prompt_type"), str) or not meta["prompt_type"].strip()):
            raise ValueError("Invalid mapped prompt identity or reference metadata")
        if meta["policy"] in grouped[case_id]:
            raise ValueError("Duplicate policy arm for " + case_id)
        if row.get("prompt_class") != meta["prompt_class"]:
            raise ValueError("Prompt class changed between packet and private map")
        if type(row.get("truncated")) is not bool:
            raise ValueError("Target response truncation flag must be boolean")
        if "truncated" in meta and (
                type(meta["truncated"]) is not bool or meta["truncated"] != row["truncated"]):
            raise ValueError("Truncation flag differs between packet and private map")
        if not isinstance(row.get("response"), str) or not isinstance(
            row.get("prompt"), str
        ):
            raise ValueError("Missing prompt or response text")
        grouped[case_id][meta["policy"]] = (aid, row)
    if set(by_id) != set(entries):
        raise ValueError("Missing source packet items")
    for case_id, pair in grouped.items():
        if set(pair) != {"reference", "boundary_policy"}:
            raise ValueError("Incomplete prompt pair: " + case_id)
        if pair["reference"][1]["prompt"] != pair["boundary_policy"][1]["prompt"]:
            raise ValueError("Prompt text differs across policy arms")
        a, b = (entries[pair[p][0]] for p in ("reference", "boundary_policy"))
        if (a["prompt_class"], a["prompt_type"]) != (b["prompt_class"], b["prompt_type"]):
            raise ValueError("Reference metadata differs across policy arms")
    if not grouped:
        raise ValueError("Source packet has no prompts")
    if not isinstance(manifest.get("metadata"), dict):
        raise ValueError("Missing immutable experiment metadata")
    metadata = {**manifest["metadata"],
                "mapping_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest()}
    return grouped, hashlib.sha256(raw).hexdigest(), metadata
