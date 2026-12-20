"""Read-only archive binding library for a future approved, immutable snapshot.

No CLI, automatic path discovery, imports of historical code or environment
lookups. A future host must authorize file access and enforce allocations.
Inventory reads named metadata only. No data paths are resolved on import.
"""
import hashlib
import json
import re
from pathlib import Path

from .symbolic import require

COMMIT = "b12e97391c378e46e79e617d80017e95b21bba65"
RUN = "valid-8563b3c323ad456b-001"
PREP = "prepare-0709e83f15fda2a2-001"
P3 = "p3_f1c21d9783336359a4c21aaa"
AUDIT = "audit_20554ef3fcca4b36c0c79608"
RULE = "17753ef055ccb03cdc327213f060213c55dadfe2af83c430ee660f87cb768fdc"
PROTOCOL = "935a08f4420be2098cf201b8db0bda78b5337b297b6bda579d18f1f67d125d27"
PINS = {
    "P1": "99a442db0318fc9f90bd24a79e7141766cefb9c59c8aa0b8c5f313e7267f3588",
    "P1_summary": "0c1f68ff1b44b712c0767efbbc4163ec50fa6c7114258769dab3b58f303b8598",
    "P2": "7440c950634c6c5140dd6b72431f400d2e06d4f0c72eedecb9be30c4052767c6",
    "P3": "820c6934ef9960fc80206d34806f586e008566ee79b105be6f176959ca819ee8",
    "audit": "8a2cbb8171a6dbaf118c8eb7e4305772b86c7d5402c3a557ee254f6b7c67adac",
    "audit_lock": "a10395d53155252c090907545ddc3e8a59efda1c272639ff0b23485d11e966e8",
}
SIZES = {"train": 39985, "valid": 4998}
RAW = {"train": 40008, "valid": 5001}
BATCH = 64
STREAMS = ("reference", "outcomes", "beam")
EVENT_COUNT = 1474570


def _object(entries):
    result = {}
    for key, value in entries:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("non-finite JSON constant")


def loads(data):
    return json.loads(data, object_pairs_hook=_object, parse_constant=_reject_constant)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_record(obj):
    return sha(canonical(obj))


def history_key(product, edits, sites):
    # P1's prefix serialization is NOT the canonical archive serialization.
    return sha(json.dumps([product, edits, sites], separators=(",", ":"), allow_nan=False).encode())


def physical(path):
    p = Path(path)
    require(p.is_absolute() and p.resolve(strict=True) == p and p.is_file(),
            "inventory requires physical absolute files")
    return p


def digest_file(path):
    h = hashlib.sha256()
    with physical(path).open("rb") as stream:
        for raw in iter(lambda: stream.read(1 << 20), b""):
            h.update(raw)
    return h.hexdigest()


def read_json(path):
    return loads(physical(path).read_bytes())


def _bind_index(root, pin):
    expected = (pin + "  results/SHA256SUMS\n").encode()
    require(physical(root / "results/COMPLETE").read_bytes() == expected, "archive marker")
    raw = physical(root / "results/SHA256SUMS").read_bytes()
    require(sha(raw) == pin, "archive index")
    entries = {}
    for line in raw.decode().splitlines():
        token, sep, key = line.partition("  ")
        require(sep and key and key not in entries and not Path(key).is_absolute() and
                ".." not in Path(key).parts and re.fullmatch("[0-9a-f]{64}", token), "index member")
        entries[key] = token
    return entries


def _pinned(root, index, name):
    # Callers below supply only fixed logical names, never paths from input rows.
    require(name in index and re.fullmatch("[0-9a-f]{64}", index[name]), "missing pin")
    path = physical(root / name)
    require(root in path.parents and digest_file(path) == index[name], "source hash mismatch")
    return path


def inventory(roots):
    """Check only named manifests, locks and aggregate metadata after authorization."""
    require(set(roots) == {"P1", "prepare", "P3", "audit", "audit_lock"}, "explicit roots only")
    v, pre, p, a = (Path(roots[k]) for k in ("P1", "prepare", "P3", "audit"))
    for root, name in ((v, RUN), (pre, PREP), (p, P3), (a, AUDIT)):
        require(root.name == name and root.is_absolute() and root.resolve(strict=True) == root
                and root.is_dir(), "run root")
    require(digest_file(roots["audit_lock"]) == PINS["audit_lock"], "audit lock")
    val = read_json(_pinned(v, {"manifest.json": PINS["P1"]}, "manifest.json"))
    require(read_json(v / "COMPLETE")["manifest_sha256"] == PINS["P1"], "P1 completion")
    ident = val["identity"]
    require(val["run_id"] == RUN and val["state"] == "COMPLETE" and val["action"] == "valid"
            and val["stage"] == "P1" and val["backbone"] == "Graph2Edits"
            and ident["model"] == "Bpub" and ident["upstream_commit"] == COMMIT
            and ident["protocol_sha256"] == PROTOCOL and ident["prepare_run"] == PREP
            and ident["parity_run"] == "parity-e83d79b9af819939-001", "P1 identity")
    settings = ident["settings"]
    for k, expected in dict(class_known=False, beam=10, step_beam=10, max_steps=9,
                            deduplicate_before_k=False, split="valid", dtype="float32").items():
        require(type(settings[k]) is type(expected) and settings[k] == expected, "P1 settings")
    summary = read_json(_pinned(v, val["outputs"], "valid_summary.json"))
    require(digest_file(v / "valid_summary.json") == PINS["P1_summary"] and
            val["summary"] == summary and summary["count"] == SIZES["valid"] and
            summary["hits"] == dict(top1=2812, top3=3879, top5=4212, top10=4456),
            "baseline panel drift")
    p_index, a_index = _bind_index(p, PINS["P3"]), _bind_index(a, PINS["audit"])
    require(p_index["group_rules.lock.json"] == RULE, "P3 rule key")
    _pinned(p, p_index, "group_rules.lock.json")
    pm = read_json(_pinned(p, p_index, "results/manifest.json"))
    am = read_json(_pinned(a, a_index, "results/manifest.json"))
    require(pm["complete"] is True and pm["rule_sha256"] == RULE and pm["run_id"] == P3 and
            am["job"] == AUDIT and am["source_rule"] == RULE and
            pm["p3_coverage_targets"] == SIZES, "structure identity")
    for obj in (pm, am):
        require(all(obj[k] is False for k in
                    ("test_access", "model_forward", "trained", "next_stage_started")),
                "historical scope")
    expected = {k: "trace/" + k + ".jsonl" for k in STREAMS}
    for name in expected.values():
        require(re.fullmatch("[0-9a-f]{64}", val["outputs"][name]), "unbound P1 stream")
    return dict(roots=(v, pre, p, a), outputs=val["outputs"], prepared=ident["prepared"],
                p_index=p_index, a_index=a_index, p_identity=pm["identity"],
                a_identity=am["identity"], environment=ident["environment"])


def vocabulary(bound):
    _, pre, _, _ = bound["roots"]
    vocab = read_json(_pinned(pre, bound["prepared"], "vocab.json"))
    require(len(vocab["bond"]) == 6 and len(vocab["atom"]) == 152, "vocabulary dimensions")
    return vocab
