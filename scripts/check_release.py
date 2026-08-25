"""Fail closed if the released FiQA triples drift from the locked contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def payload_hash(rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        for key in ("query_id", "positive_id", "negative_id"):
            value = row[key].encode()
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    lock = json.loads((root / "configs/fiqa_paper_lock.json").read_text())
    triples = json.loads((root / lock["triples"]).read_text())

    if not (root / lock["paper_lock"]).is_file():
        raise FileNotFoundError(lock["paper_lock"])
    if len(triples["triples"]) != lock["n_triples"]:
        raise RuntimeError("FiQA triple count drift")
    actual_hash = payload_hash(triples["triples"])
    if actual_hash != lock["triples_payload_sha256"]:
        raise RuntimeError("FiQA triple payload drift")
    if triples.get("triples_sha256") != actual_hash:
        raise RuntimeError("embedded FiQA triple hash drift")
    protocol = triples["protocol"]
    if not protocol["source_only"] or protocol["miner"] != lock["backbone"]:
        raise RuntimeError("FiQA source/miner contract drift")
    if protocol["miner_revision"] != lock["model_revision"]:
        raise RuntimeError("FiQA miner revision drift")

    print(json.dumps({
        "status": "RELEASE_CONTRACT_OK",
        "lock_version": lock["lock_version"],
        "backbone": lock["backbone"],
        "n_triples": lock["n_triples"],
        "triples_payload_sha256": actual_hash,
    }, indent=2))


if __name__ == "__main__":
    main()
