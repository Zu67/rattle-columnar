"""Deterministic JSON strategy cache keyed by workload feature signature."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from rattle_verified_search import SIMULATED_CI_LABEL
from rattle_verified_search.spec.lock import sha256_file, spec_lock_path, verify_spec_integrity
from rattle_verified_search.types import BenchResult, CacheEntry, WorkloadSignature


class CacheError(Exception):
    pass


class CacheIntegrityError(CacheError):
    """Copied artifact digest does not match the recorded verified/benchmark digest."""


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
    payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cache_index_", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        os.write(fd, payload.encode("utf-8"))
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def cache_artifacts_dir(cache_path: Path) -> Path:
    return cache_path.parent / "cache_artifacts"


def _recorded_digest(explicit: str | None, fallback: str | None) -> str | None:
    if explicit is not None:
        return explicit or None
    return fallback or None


def _artifact_dest(cache_path: Path, label: str, digest: str) -> Path:
    return cache_artifacts_dir(cache_path) / f"{label}__{digest[:16]}"


def _stage_copy(src: Path, dest_dir: Path, staged: list[Path]) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".put_winner_staging_", dir=dest_dir)
    os.close(fd)
    staged_path = Path(name)
    staged.append(staged_path)
    shutil.copy2(src, staged_path)
    return staged_path


def _stage_and_verify(
    cache_path: Path,
    src: str | Path | None,
    *,
    role: str,
    label: str,
    expected_sha256: str,
    staged: list[Path],
) -> tuple[Path, Path] | None:
    """Copy `src` to a staging file and require SHA-256 == recorded digest.

    F-111 / EXT-14: the copy's digest is never treated as authoritative. A
    mismatch refuses insertion without touching dest. Returns
    `(staged_path, dest_path)` when `src` is present.
    """
    if not src:
        return None
    src_p = Path(src)
    if not src_p.is_file():
        raise CacheIntegrityError(
            f"missing {role} executable at {src}; refusing cache insert"
        )
    dest_dir = cache_artifacts_dir(cache_path)
    staged_path = _stage_copy(src_p, dest_dir, staged)
    got = sha256_file(staged_path)
    if got != expected_sha256:
        raise CacheIntegrityError(
            f"copied {role} executable SHA-256 mismatch; refusing cache insert "
            f"(recorded={expected_sha256} copied={got})"
        )
    return staged_path, _artifact_dest(cache_path, label, expected_sha256)


def _commit_staged(
    staged_path: Path, dest: Path, created: list[Path], expected_sha256: str
) -> str:
    """Publish a verified staging copy.

    If dest already exists, hash it before keeping it:
      * matching digest → keep dest, delete the staged copy
      * mismatch (corrupt dest on disk) → atomically replace dest with the
        staged copy that already matched ``expected_sha256`` (self-heal).
        Dest already existed, so it is not recorded in ``created`` for
        rollback (a later failure must not delete a pre-existing path).
    """
    if not expected_sha256:
        raise CacheIntegrityError(
            "missing expected artifact SHA-256; refusing cache commit"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest_digest = sha256_file(dest)
        if dest_digest == expected_sha256:
            staged_path.unlink(missing_ok=True)
            return str(dest)
        staged_digest = sha256_file(staged_path)
        if staged_digest != expected_sha256:
            raise CacheIntegrityError(
                f"staged artifact SHA-256 mismatch; refusing dest replace "
                f"(recorded={expected_sha256} staged={staged_digest})"
            )
        # F-112 / P3: dest is corrupt; replace it with the verified staged copy.
        os.replace(staged_path, dest)
        return str(dest)
    os.replace(staged_path, dest)
    created.append(dest)
    return str(dest)


def materialize_cached_executable(
    cache_path: Path, src: str | Path | None, *, label: str, digest_hint: str
) -> tuple[str | None, str | None]:
    """Copy a verified binary into a deterministic cache artifacts dir.

    `digest_hint` is the original recorded verified/benchmark SHA-256
    (F-111 / EXT-14). The copy is hashed and must match before dest is
    published. Returns (recorded digest, cached path). F-103: reuse hashes
    *this* file, never a freshly rebuilt binary in a different work_dir.
    """
    if not src:
        return None, None
    if not digest_hint:
        raise CacheIntegrityError(
            f"missing recorded {label} executable SHA-256; refusing cache insert"
        )
    staged: list[Path] = []
    created: list[Path] = []
    try:
        verified = _stage_and_verify(
            cache_path,
            src,
            role="winner",
            label=label,
            expected_sha256=digest_hint,
            staged=staged,
        )
        if verified is None:
            return None, None
        staged_path, dest = verified
        cached_path = _commit_staged(staged_path, dest, created, digest_hint)
        return digest_hint, cached_path
    except BaseException:
        for p in staged:
            p.unlink(missing_ok=True)
        for p in created:
            p.unlink(missing_ok=True)
        raise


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
    recorded_winner_sha256: str | None = None,
    recorded_scalar_sha256: str | None = None,
) -> CacheEntry:
    """Publish a winner (and optional scalar) into the strategy cache.

    F-111 / EXT-14: copied winner and scalar bytes must match the original
    recorded verified/benchmark SHA-256 digests. On mismatch or a missing
    required digest, refuse insertion: staging copies are deleted, the cache
    index is not written, and any prior valid entry/artifacts stay intact.
    """
    verify_spec_integrity(spec_root)
    expected_winner = _recorded_digest(recorded_winner_sha256, winner.executable_sha256)
    expected_scalar = _recorded_digest(
        recorded_scalar_sha256,
        scalar.executable_sha256 if scalar is not None else None,
    )
    if not expected_winner:
        raise CacheIntegrityError(
            "missing recorded winner executable SHA-256; refusing cache insert"
        )
    if scalar is not None and not expected_scalar:
        raise CacheIntegrityError(
            "missing recorded scalar executable SHA-256; refusing cache insert"
        )

    doc = load_cache(path)
    if doc["entries"] and doc["provenance"] != provenance:
        raise CacheError(
            f"refusing to mix {provenance} results into a cache labeled {doc['provenance']}"
        )

    staged: list[Path] = []
    created: list[Path] = []
    try:
        winner_label = f"{winner.spec_id}__{winner.candidate_id}"
        winner_copy = _stage_and_verify(
            path,
            winner.executable_path,
            role="winner",
            label=winner_label,
            expected_sha256=expected_winner,
            staged=staged,
        )
        scalar_copy: tuple[Path, Path] | None = None
        if scalar is not None:
            scalar_label = f"{scalar.spec_id}__scalar_baseline"
            scalar_copy = _stage_and_verify(
                path,
                scalar.executable_path,
                role="scalar",
                label=scalar_label,
                expected_sha256=expected_scalar or "",
                staged=staged,
            )

        extra: dict[str, Any] = {
            "oracle_sha256": winner.oracle_sha256,
            "p95_ns": winner.stats.p95_ns,
        }
        if winner_copy is not None:
            extra["cached_executable"] = _commit_staged(
                winner_copy[0], winner_copy[1], created, expected_winner
            )
        if scalar is not None and scalar_copy is not None:
            extra["cached_scalar_executable"] = _commit_staged(
                scalar_copy[0], scalar_copy[1], created, expected_scalar or ""
            )
            extra["cached_scalar_sha256"] = expected_scalar

        doc["provenance"] = provenance
        entry = CacheEntry(
            spec_id=winner.spec_id,
            spec_lock_sha256=_lock_digest(spec_root),
            workload_signature=dict(signature.as_dict()),
            cache_key=signature.cache_key(),
            winner_candidate_id=winner.candidate_id,
            strategy_family=strategy_family,
            transform_tags=transform_tags,
            executable_sha256=expected_winner,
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
    except BaseException:
        for p in staged:
            p.unlink(missing_ok=True)
        for p in created:
            p.unlink(missing_ok=True)
        raise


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
