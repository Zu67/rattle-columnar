"""Deterministic JSON strategy cache keyed by workload feature signature."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from rattle_verified_search import RATTLE_VERDICT_LABEL, SIMULATED_CI_LABEL
from rattle_verified_search.spec.lock import sha256_file, spec_lock_path, verify_spec_integrity
from rattle_verified_search.types import BenchResult, CacheEntry, WorkloadSignature


class CacheError(Exception):
    pass


def _lock_digest(spec_root: Path | None = None) -> str:
    return sha256_file(spec_lock_path(spec_root))


def empty_cache_doc(provenance: str) -> dict[str, Any]:
    return {
        "version": 1,
        "provenance": provenance,
        "entries": {},
    }


def load_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return empty_cache_doc(SIMULATED_CI_LABEL)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "entries" not in doc or "provenance" not in doc:
        raise CacheError(f"malformed strategy cache {path}")
    return doc


def save_cache(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cache_artifacts_dir(cache_path: Path) -> Path:
    return cache_path.parent / "cache_artifacts"


def materialize_cached_executable(
    cache_path: Path, src: str | Path | None, *, label: str, digest_hint: str
) -> tuple[str | None, str | None]:
    """Copy a verified binary into a deterministic cache artifacts dir.

    Returns (sha256 of the cached file, cached path). F-103: reuse hashes
    *this* file, never a freshly rebuilt binary in a different work_dir.
    """
    if not src:
        return None, None
    src_p = Path(src)
    if not src_p.is_file():
        return None, None
    dest_dir = cache_artifacts_dir(cache_path)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{label}__{digest_hint[:16]}"
    shutil.copy2(src_p, dest)
    return sha256_file(dest), str(dest)


def put_winner(
    path: Path,
    winner: BenchResult,
    signature: WorkloadSignature,
    *,
    speedup_vs_scalar: float,
    strategy_family: str,
    transform_tags: list[str],
    provenance: str,
    spec_root: Path | None = None,
    scalar: BenchResult | None = None,
) -> CacheEntry:
    verify_spec_integrity(spec_root)
    cached_sha, cached_path = materialize_cached_executable(
        path,
        winner.executable_path,
        label=f"{winner.spec_id}__{winner.candidate_id}",
        digest_hint=winner.executable_sha256,
    )
    exe_sha = cached_sha or winner.executable_sha256
    extra: dict[str, Any] = {
        "oracle_sha256": winner.oracle_sha256,
        "p95_ns": winner.stats.p95_ns,
    }
    if cached_path:
        extra["cached_executable"] = cached_path
    if scalar is not None:
        s_sha, s_path = materialize_cached_executable(
            path,
            scalar.executable_path,
            label=f"{scalar.spec_id}__scalar_baseline",
            digest_hint=scalar.executable_sha256,
        )
        if s_path:
            extra["cached_scalar_executable"] = s_path
            extra["cached_scalar_sha256"] = s_sha
    doc = load_cache(path)
    if doc["entries"] and doc["provenance"] != provenance:
        raise CacheError(
            f"refusing to mix {provenance} results into a cache labeled {doc['provenance']}"
        )
    doc["provenance"] = provenance
    entry = CacheEntry(
        spec_id=winner.spec_id,
        spec_lock_sha256=_lock_digest(spec_root),
        workload_signature=dict(signature.as_dict()),
        cache_key=signature.cache_key(),
        winner_candidate_id=winner.candidate_id,
        strategy_family=strategy_family,
        transform_tags=transform_tags,
        executable_sha256=exe_sha,
        output_sha256=winner.output_sha256,
        p50_ns=winner.stats.p50_ns,
        speedup_vs_scalar=speedup_vs_scalar,
        provenance=provenance,
        extra=extra,
    )
    payload = {
        "spec_id": entry.spec_id,
        "spec_lock_sha256": entry.spec_lock_sha256,
        "workload_signature": entry.workload_signature,
        "cache_key": entry.cache_key,
        "winner_candidate_id": entry.winner_candidate_id,
        "strategy_family": entry.strategy_family,
        "transform_tags": list(entry.transform_tags),
        "executable_sha256": entry.executable_sha256,
        "output_sha256": entry.output_sha256,
        "p50_ns": entry.p50_ns,
        "speedup_vs_scalar": entry.speedup_vs_scalar,
        "provenance": entry.provenance,
        "extra": dict(entry.extra),
    }
    doc["entries"][entry.cache_key] = payload
    save_cache(path, doc)
    return entry


def lookup(
    path: Path,
    signature: WorkloadSignature,
    *,
    provenance: str,
    spec_root: Path | None = None,
) -> CacheEntry | None:
    verify_spec_integrity(spec_root)
    if not path.is_file():
        return None
    doc = load_cache(path)
    if doc["provenance"] != provenance:
        raise CacheError(
            f"cache provenance {doc['provenance']} does not match request {provenance}"
        )
    raw = doc["entries"].get(signature.cache_key())
    if not raw:
        return None
    if raw["spec_lock_sha256"] != _lock_digest(spec_root):
        return None
    return CacheEntry(
        spec_id=raw["spec_id"],
        spec_lock_sha256=raw["spec_lock_sha256"],
        workload_signature=raw["workload_signature"],
        cache_key=raw["cache_key"],
        winner_candidate_id=raw["winner_candidate_id"],
        strategy_family=raw["strategy_family"],
        transform_tags=tuple(raw["transform_tags"]),
        executable_sha256=raw["executable_sha256"],
        output_sha256=raw["output_sha256"],
        p50_ns=raw["p50_ns"],
        speedup_vs_scalar=raw["speedup_vs_scalar"],
        provenance=raw["provenance"],
        extra=raw.get("extra") or {},
    )
