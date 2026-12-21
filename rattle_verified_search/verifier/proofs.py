"""Zero-axiom AnTT proof & invariant templates for live Rattle verification.

Every proof is checked by `rattle theorem` against the IMMUTABLE locked
`specs.antt` and locked `requires`/`ensures` contract. Zero `axiom`, `admit`,
`sorry`, `postulate`, `unsafe`, or `--unproved`.

This file is itself SpecLock-hashed (see `spec/spec_lock.json`) so a drifted
proof template cannot silently retarget the wall. The live gate always reads
the locked `spec/*/invariants.antt` via `instantiate_invariants` before
overlaying candidate-specific extra loops from this module.
"""

from __future__ import annotations

import re
from pathlib import Path

from rattle_verified_search.spec.metadata import FILTERED_AFFINE_ID, MASKED_REDUCTION_ID

_HARNESS_INVARIANTS_AFFINE = """
abbrev pub h_read_exact_fd {𝓁} : h_read_exact_fd-given {𝓁, _}
h_read_exact_fd = record { loop-off = λ now. (now.off ≤ now.total) × (length now.buf.old ≡ now.total); }

abbrev pub h_write_exact_fd {𝓁} : h_write_exact_fd-given {𝓁, _}
h_write_exact_fd = record { loop-off = λ now. (now.off ≤ now.total) × (length now.buf.now ≡ now.total); }

abbrev pub h_bytes_to_i64_slice {𝓁} : h_bytes_to_i64_slice-given {𝓁, _}
h_bytes_to_i64_slice = record {
  loop-i = λ now. (now.i ≤ now.args.count) × (length now.dst.old ≡ length now.args.dst.old);
  loop-i-measure = λ now. now.args.count - now.i;
}

abbrev pub h_i64_slice_to_bytes {𝓁} : h_i64_slice_to_bytes-given {𝓁, _}
h_i64_slice_to_bytes = record {
  loop-i = λ now. (now.i ≤ now.args.count) × (length now.dst.old ≡ length now.args.dst.old);
  loop-i-measure = λ now. now.args.count - now.i;
}

abbrev pub h_bench_loop {𝓁} : h_bench_loop-given {𝓁, _}
h_bench_loop = record {
  loop-k = λ now. (length now.out.old ≡ length now.args.out.old) × (length now.ov.old ≡ length now.args.ov.old);
}
"""

_HARNESS_INVARIANTS_REDUCE = """
abbrev pub h_read_exact_fd {𝓁} : h_read_exact_fd-given {𝓁, _}
h_read_exact_fd = record { loop-off = λ now. (now.off ≤ now.total) × (length now.buf.old ≡ now.total); }

abbrev pub h_write_exact_fd {𝓁} : h_write_exact_fd-given {𝓁, _}
h_write_exact_fd = record { loop-off = λ now. (now.off ≤ now.total) × (length now.buf.now ≡ now.total); }

abbrev pub h_bytes_to_i64_slice {𝓁} : h_bytes_to_i64_slice-given {𝓁, _}
h_bytes_to_i64_slice = record {
  loop-i = λ now. (now.i ≤ now.args.count) × (length now.dst.old ≡ length now.args.dst.old);
  loop-i-measure = λ now. now.args.count - now.i;
}

abbrev pub h_bench_loop {𝓁} : h_bench_loop-given {𝓁, _}
h_bench_loop = record { loop-k = λ now. length now.args.a.now ≡ length now.args.b.now; }
"""

_AFFINE_INV_BASE = """from native.List use take, length
from Rattle.{{CRATE}}.specs use fused_expected_vals, fused_expected_valid
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌
from Rattle.{{CRATE}}.crate.given use
    filtered_affine_project_i64-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_i64_slice_to_bytes-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_AFFINE + """
abbrev pub filtered_affine_project_i64 {𝓁} : filtered_affine_project_i64-given {𝓁, _}
filtered_affine_project_i64 = record {
  loop-i = λ now.
    (now.i ≤ now.n)
    × (now.written ≤ now.i)
    × (length now.out.old ≡ length now.args.out.old)
    × (length now.out_valid.old ≡ length now.args.out_valid.old)
    × (take now.written now.out.old ≡ fused_expected_vals now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i)
    × (take now.written now.out_valid.old ≡ fused_expected_valid now.args.a.now now.args.b.now now.args.c.now now.args.b_valid.now now.i);
  loop-i-measure = λ now. now.n - now.i;
}
"""

_REDUCE_INV_BASE = """from native.List use length
from Rattle.{{CRATE}}.specs use masked_dot_acc, masked_dot_ovf
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ◌≤◌, ◌-◌
from Rattle.{{CRATE}}.crate.given use
    masked_dot_i64-given,
    h_read_exact_fd-given, h_write_exact_fd-given,
    h_bytes_to_i64_slice-given, h_bench_loop-given
from std.Path use ◌≡◌
""" + _HARNESS_INVARIANTS_REDUCE + """
abbrev pub masked_dot_i64 {𝓁} : masked_dot_i64-given {𝓁, _}
masked_dot_i64 = record {
  loop-i = λ now.
    (now.i ≤ now.n)
    × (now.acc ≡ masked_dot_acc now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i)
    × (now.ovf ≡ masked_dot_ovf now.args.a.now now.args.b.now now.args.a_valid.now now.args.b_valid.now now.args.flags.now now.i);
  loop-i-measure = λ now. now.n - now.i;
}
"""

_AFFINE_PROOF_BASE = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
from Rattle.core.specs.Lemmas.Auto use with_elements
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌<◌, ◌≤◌
from native.Nat use le_of_suc-le-suc, not-suc-le-zero
from native.List use get_elem?, get_or, length, length-set, set, take
from std.List use List, [], ◌++◌, ◌∷◌
from std.Logic use inl, inr
from std.Option use Option, none, some
from std.Path use ap, refl, sym, ◌≡◌
from Rattle.{{CRATE}}.specs use
    bit_valid_at, row_matches_val, row_matches, checked_mul3_add_post,
    row_proj_val, row_proj_ovf, row_proj, row_valid_byte,
    fused_expected_vals, fused_expected_valid
from Rattle.{{CRATE}}.crate.needs use
    fused_row_matches-returns-goal,
    checked_mul3_add_i64-returns-goal,
    checked_mul3_add_sr_i64-returns-goal,
    filtered_affine_project_i64-loop-i-preserved-goal

get_or_of_some {ℓ} : {A : Type ℓ} → (l : List A) → (i : ℕ) → (x d : A)
    → get_elem? l i ≡ some x
    → get_or l i d ≡ x
get_or_of_some [] i x d h = grind only (h)
get_or_of_some (a ∷ xs) zero x d h = grind only (h)
get_or_of_some (a ∷ xs) (suc i) x d h = get_or_of_some xs i x d h

take_set_snoc {ℓ} : {A : Type ℓ} → (l : List A) → (w : ℕ) → (v : A)
    → w < length l
    → take (suc w) (set l w v) ≡ take w l ++ (v ∷ [])
take_set_snoc [] w v h = absurd (not-suc-le-zero h)
take_set_snoc (x ∷ xs) zero v h = refl
take_set_snoc (x ∷ xs) (suc w) v h =
    ap (λ r. x ∷ r) (take_set_snoc xs w v (le_of_suc-le-suc h))

take_set_ge {ℓ} : {A : Type ℓ} → (l : List A) → (w k : ℕ) → (v : A)
    → w ≤ k
    → take w (set l k v) ≡ take w l
take_set_ge [] w k v h = refl
take_set_ge (x ∷ xs) zero k v h = refl
take_set_ge (x ∷ xs) (suc w) zero v h = absurd (not-suc-le-zero h)
take_set_ge (x ∷ xs) (suc w) (suc k) v h =
    ap (λ r. x ∷ r) (take_set_ge xs w k v (le_of_suc-le-suc h))

pub fused_row_matches-returns {𝓁} : fused_row_matches-returns-goal {𝓁}
fused_row_matches-returns known =
    grind (with_elements, get_or_of_some)

pub checked_mul3_add_i64-returns {𝓁} : checked_mul3_add_i64-returns-goal {𝓁}
unfolding checked_mul3_add_post
checked_mul3_add_i64-returns known =
    grind

pub checked_mul3_add_sr_i64-returns {𝓁} : checked_mul3_add_sr_i64-returns-goal {𝓁}
unfolding checked_mul3_add_post
checked_mul3_add_sr_i64-returns known =
    grind

pub filtered_affine_project_i64-loop-i-preserved {𝓁} : filtered_affine_project_i64-loop-i-preserved-goal {𝓁}
unfolding checked_mul3_add_post
filtered_affine_project_i64-loop-i-preserved known =
    let next_i : known.i.result ≡ suc known.loop-i.i =
      grind only (known.i.is) in
    grind (with_elements, get_or_of_some, take_set_snoc, take_set_ge, length-set, next_i)
"""

_REDUCE_PROOF_BASE = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
from Rattle.core.specs.Lemmas.Auto use with_elements
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌<◌, ◌≤◌
from native.List use get_elem?, get_or, length
from std.List use List, [], ◌∷◌
from std.Logic use inl, inr
from std.Option use Option, none, some
from std.Path use ◌≡◌
from Rattle.{{CRATE}}.specs use
    bit_valid_at, flag_selected, row_selected_val,
    masked_dot_acc, step_ovf, masked_dot_ovf_bool, masked_dot_ovf
from Rattle.{{CRATE}}.crate.needs use
    row_selected-returns-goal,
    masked_dot_i64-loop-i-preserved-goal

get_or_of_some {ℓ} : {A : Type ℓ} → (l : List A) → (i : ℕ) → (x d : A)
    → get_elem? l i ≡ some x
    → get_or l i d ≡ x
get_or_of_some [] i x d h = grind only (h)
get_or_of_some (a ∷ xs) zero x d h = grind only (h)
get_or_of_some (a ∷ xs) (suc i) x d h = get_or_of_some xs i x d h

pub row_selected-returns {𝓁} : row_selected-returns-goal {𝓁}
row_selected-returns known =
    grind (with_elements, get_or_of_some)

pub masked_dot_i64-loop-i-preserved {𝓁} : masked_dot_i64-loop-i-preserved-goal {𝓁}
masked_dot_i64-loop-i-preserved known =
    let next_i : known.i.result ≡ suc known.loop-i.i =
      grind only (known.i.is) in
    grind (with_elements, get_or_of_some, next_i)
"""


def build_invariants_antt(
    spec_id: str,
    crate_name: str,
    *,
    custom_invariants: str | None = None,
) -> str:
    if custom_invariants is not None:
        return custom_invariants.replace("{{CRATE}}", crate_name)
    if spec_id == FILTERED_AFFINE_ID:
        base = _AFFINE_INV_BASE
    elif spec_id == MASKED_REDUCTION_ID:
        base = _REDUCE_INV_BASE
    else:
        raise KeyError(spec_id)
    return base.replace("{{CRATE}}", crate_name)


_KERNEL_ABBREV = {
    FILTERED_AFFINE_ID: "filtered_affine_project_i64",
    MASKED_REDUCTION_ID: "masked_dot_i64",
}

_HARNESS_GIVEN_AFFINE = (
    "h_read_exact_fd-given, h_write_exact_fd-given, "
    "h_bytes_to_i64_slice-given, h_i64_slice_to_bytes-given, h_bench_loop-given"
)
_HARNESS_GIVEN_REDUCE = (
    "h_read_exact_fd-given, h_write_exact_fd-given, "
    "h_bytes_to_i64_slice-given, h_bench_loop-given"
)


class InvariantComposeError(ValueError):
    """Candidate extras dropped locked spec/*/invariants.antt fields."""


def _record_span(text: str, name: str) -> tuple[int, int] | None:
    m = re.search(rf"{re.escape(name)}\s*=\s*record\s*\{{", text)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return start, i
    return None


def _record_field_names(inner: str) -> set[str]:
    return set(re.findall(r"^\s*([A-Za-z0-9_-]+)\s*=", inner, flags=re.M))


def _parse_record_fields(inner: str) -> dict[str, str]:
    marks = list(re.finditer(r"^\s*([A-Za-z0-9_-]+)\s*=", inner, flags=re.M))
    fields: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(inner)
        body = inner[m.start() : end].rstrip().rstrip(";") + ";"
        fields[m.group(1)] = body
    return fields


def _extra_kernel_fields(extra: str, kernel: str) -> dict[str, str]:
    span = _record_span(extra, kernel)
    if span is None:
        return {}
    return _parse_record_fields(extra[span[0] + 1 : span[1]])


def _strip_kernel_abbrev(extra: str, kernel: str) -> str:
    """Drop header/mod/kernel-record from extra; keep helper abbrevs."""
    span = _record_span(extra, kernel)
    text = extra
    if span is not None:
        # Drop `abbrev pub kernel ... record { ... }`
        abbrev = re.search(
            rf"abbrev\s+pub\s+{re.escape(kernel)}\b", text
        )
        start = abbrev.start() if abbrev else text.rfind("abbrev", 0, span[0])
        if start < 0:
            start = span[0]
        text = text[:start] + text[span[1] + 1 :]
    # Drop module preamble; keep remaining abbrevs.
    keep: list[str] = []
    for block in re.split(r"(?=abbrev\s+pub\s)", text):
        if "abbrev pub" in block:
            keep.append(block.strip())
    return "\n".join(keep)


def _parse_from_statements(text: str) -> list[tuple[int, int, str]]:
    """Return (start_line, end_line, statement) for each `from` import."""
    lines = text.split("\n")
    out: list[tuple[int, int, str]] = []
    i = 0
    while i < len(lines):
        st = lines[i].strip()
        if st.startswith("from ") or st.startswith("pub from "):
            j = i
            while (
                lines[j].rstrip().endswith(",") or lines[j].rstrip().endswith(" use")
            ) and j + 1 < len(lines):
                j += 1
            stmt = " ".join(l.strip() for l in lines[i : j + 1])
            out.append((i, j, stmt))
            i = j + 1
        else:
            i += 1
    return out


def _split_from_statements(text: str) -> tuple[list[str], list[str]]:
    """Split imports into (file-level before `mod`, module-level after `mod`)."""
    lines = text.split("\n")
    mod_line = next((k for k, l in enumerate(lines) if l.startswith("mod ")), len(lines))
    top: list[str] = []
    inner: list[str] = []
    for start, _end, stmt in _parse_from_statements(text):
        (top if start < mod_line else inner).append(stmt)
    return top, inner


def _merge_imports(stmts: list[str]) -> list[str]:
    """Deduplicate imports, merging `use` lists that share module + prefix."""
    order: list[tuple[str, str]] = []
    names: dict[tuple[str, str], list[str]] = {}
    plain: list[str] = []
    for st in stmts:
        m = re.match(r"^(.*?\bfrom\s+(\S+)\s+use)\s*(.*)$", st)
        if not m:
            if st not in plain:
                plain.append(st)
            continue
        key = (m.group(1).strip(), m.group(2))
        if key not in names:
            names[key] = []
            order.append(key)
        for n in m.group(3).split(","):
            n = n.strip()
            if n and n not in names[key]:
                names[key].append(n)
    merged = [f"{k[0]} {', '.join(names[k])}" for k in order]
    return plain + merged


def _rebuild_with_hoisted_imports(
    body: str, file_imports: list[str], module_imports: list[str]
) -> str:
    lines = body.split("\n")
    drop: set[int] = set()
    for start, end, _stmt in _parse_from_statements(body):
        drop.update(range(start, end + 1))
    kept = [l for k, l in enumerate(lines) if k not in drop]
    mod_idx = next((k for k, l in enumerate(kept) if l.startswith("mod ")), None)
    if mod_idx is None:
        raise InvariantComposeError("invariants missing `mod` header")
    head = [l for l in kept[:mod_idx] if l.strip()]
    rest = kept[mod_idx + 1 :]
    while rest and not rest[0].strip():
        rest = rest[1:]
    out = _merge_imports(file_imports) + head + [kept[mod_idx]]
    out += _merge_imports(module_imports) + [""] + rest
    return "\n".join(out).rstrip() + "\n"


def compose_invariants_antt(
    spec_id: str,
    crate_name: str,
    *,
    extra: str | None = None,
    spec_root: Path | None = None,
) -> str:
    """Locked `spec/*/invariants.antt` is the Invariants.antt *base*.

    Candidate extras may only be appended (additional record fields and
    helper abbrevs) and the result must be a strict superset of the locked
    kernel fields (`loop-i`, `loop-i-measure`).
    """
    from rattle_verified_search.verifier.assemble import instantiate_invariants

    locked = instantiate_invariants(spec_id, crate_name, spec_root)
    kernel = _KERNEL_ABBREV[spec_id]
    span = _record_span(locked, kernel)
    if span is None:
        raise InvariantComposeError(f"locked invariants missing {kernel} record")
    locked_fields = _record_field_names(locked[span[0] + 1 : span[1]])
    if "loop-i" not in locked_fields:
        raise InvariantComposeError("locked invariants.antt missing loop-i")

    extra_text = extra.replace("{{CRATE}}", crate_name) if extra else None
    to_inject: list[str] = []
    helper_tail = ""
    if extra_text:
        extra_fields = _extra_kernel_fields(extra_text, kernel)
        if extra_fields and not locked_fields <= set(extra_fields):
            # Extra redefined the kernel record without locked fields — keep
            # locked bodies and only take genuinely new field names.
            extra_fields = {k: v for k, v in extra_fields.items() if k not in locked_fields}
        for name, body in extra_fields.items():
            if name not in locked_fields:
                to_inject.append(body if body.strip().endswith(";") else body + ";")
        helper_tail = _strip_kernel_abbrev(extra_text, kernel)

    inner_end = span[1]
    if to_inject:
        injection = "\n" + "\n".join(to_inject) + "\n"
        locked = locked[:inner_end] + injection + locked[inner_end:]

    harness = (
        _HARNESS_INVARIANTS_AFFINE
        if spec_id == FILTERED_AFFINE_ID
        else _HARNESS_INVARIANTS_REDUCE
    )
    given = _HARNESS_GIVEN_AFFINE if spec_id == FILTERED_AFFINE_ID else _HARNESS_GIVEN_REDUCE
    pieces = [locked.rstrip()]
    if helper_tail.strip():
        pieces.append(helper_tail.strip())
    composed_so_far = "\n".join(pieces)
    if "h_bench_loop" not in composed_so_far:
        pieces.append(harness.strip())
    body = "\n".join(pieces) + "\n"

    # Every `from ...` import (locked base, harness, candidate extras) is
    # hoisted into the module preamble, before any declaration, because a
    # `from` line must stand above every declaration in its file/module.
    import_sources = [locked]
    if extra_text:
        import_sources.append(extra_text)
    module_imports: list[str] = [f"from Rattle.{crate_name}.crate.given use {given}"]
    file_imports: list[str] = []
    for src in import_sources:
        top, inner = _split_from_statements(src)
        file_imports.extend(top)
        module_imports.extend(inner)
    if spec_id == MASKED_REDUCTION_ID:
        module_imports.append("from native.List use length")
    composed = _rebuild_with_hoisted_imports(body, file_imports, module_imports)


    cspan = _record_span(composed, kernel)
    if cspan is None:
        raise InvariantComposeError("composed invariants lost the kernel record")
    composed_fields = _record_field_names(composed[cspan[0] + 1 : cspan[1]])
    if not locked_fields <= composed_fields:
        raise InvariantComposeError(
            "candidate Invariants.antt is not a strict superset of locked "
            f"spec/*/invariants.antt (missing {sorted(locked_fields - composed_fields)})"
        )
    return composed


def build_proofs_antt(spec_id: str, crate_name: str, custom_proof: str | None = None) -> str:
    if custom_proof is not None:
        return custom_proof.replace("{{CRATE}}", crate_name)
    if spec_id == FILTERED_AFFINE_ID:
        base = _AFFINE_PROOF_BASE
    elif spec_id == MASKED_REDUCTION_ID:
        base = _REDUCE_PROOF_BASE
    else:
        raise KeyError(spec_id)
    return base.replace("{{CRATE}}", crate_name)
