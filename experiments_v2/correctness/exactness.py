"""
Unified Exactness Verification Module for SIEVE v2 Audit (Section 3).

Verifies full decision consistency between a Vanilla reference and any candidate lossless method:
  - Full per-input kill matrix K in {0, 1}^{|M| x N}
  - Full per-class kill matrix D in {0, 1}^{|M| x C}
  - Per-mutant killed boolean vector v in {0, 1}^{|M|}
  - Per-mutant killed-class count vector c in Z^{|M|}
  - MS_DM and MS_classic
  - Explicit False-Positive (FP) and False-Negative (FN) counts on both D and K.

NEVER infers decision equality from aggregate MS_DM equality.
NEVER fills missing/unrecorded metrics with 0 (uses None).
"""
from typing import Any, Dict, Optional
import numpy as np


def class_matrix_from_kill_matrix(kill_matrix: np.ndarray, y_test_np: np.ndarray, num_classes: int) -> np.ndarray:
    """Derives exact boolean class-level decision matrix D [M, C] from full K [M, N]."""
    M = kill_matrix.shape[0]
    D = np.zeros((M, num_classes), dtype=np.bool_)
    for m in range(M):
        km = kill_matrix[m]
        if km.any():
            D[m, np.unique(y_test_np[km])] = True
    return D


def verify_exactness(
    ref,
    cand,
    y_test_np: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
    require_kill_matrix: bool = False,
) -> Dict[str, Any]:
    """
    Compares candidate EvalResult against Vanilla reference EvalResult.
    Returns a complete dictionary of exactness diagnostics (no inferred zeros).
    """
    ref_D = getattr(ref, "class_kill_matrix", None)
    if ref_D is None and ref.kill_matrix is not None and y_test_np is not None and num_classes is not None:
        ref_D = class_matrix_from_kill_matrix(ref.kill_matrix, y_test_np, num_classes)

    cand_D = getattr(cand, "class_kill_matrix", None)
    if cand_D is None and cand.kill_matrix is not None and y_test_np is not None and num_classes is not None:
        cand_D = class_matrix_from_kill_matrix(cand.kill_matrix, y_test_np, num_classes)

    ms_dm_diff = float(abs(ref.ms_dm - cand.ms_dm))
    ms_classic_diff = float(abs(ref.ms_classic - cand.ms_classic))

    # Per-mutant killed class counts
    ref_kc = ref.per_mutant_killed_classes
    cand_kc = cand.per_mutant_killed_classes
    if ref_kc is None and ref_D is not None:
        ref_kc = ref_D.sum(axis=1).astype(np.int32)
    if cand_kc is None and cand_D is not None:
        cand_kc = cand_D.sum(axis=1).astype(np.int32)
    per_mutant_count_diff = (
        int(np.abs(ref_kc - cand_kc).sum())
        if (ref_kc is not None and cand_kc is not None)
        else None
    )

    # Per-mutant boolean kill vector
    ref_v = getattr(ref, "mutant_kill_vector", None)
    if ref_v is None and ref_D is not None:
        ref_v = ref_D.any(axis=1)
    elif ref_v is None and ref_kc is not None:
        ref_v = (ref_kc > 0)

    cand_v = getattr(cand, "mutant_kill_vector", None)
    if cand_v is None and cand_D is not None:
        cand_v = cand_D.any(axis=1)
    elif cand_v is None and cand_kc is not None:
        cand_v = (cand_kc > 0)

    mutant_kill_vector_diff = (
        int((ref_v != cand_v).sum())
        if (ref_v is not None and cand_v is not None)
        else None
    )

    # Full class-level decision matrix D [M, C]
    if ref_D is not None and cand_D is not None:
        class_matrix_diff = int((ref_D != cand_D).sum())
        class_fp = int(((~ref_D) & cand_D).sum())
        class_fn = int((ref_D & (~cand_D)).sum())
    else:
        class_matrix_diff = None
        class_fp = None
        class_fn = None

    # Full per-input kill matrix K [M, N]
    if ref.kill_matrix is not None and cand.kill_matrix is not None:
        kill_matrix_diff = int((ref.kill_matrix != cand.kill_matrix).sum())
        kill_fp = int(((~ref.kill_matrix) & cand.kill_matrix).sum())
        kill_fn = int((ref.kill_matrix & (~cand.kill_matrix)).sum())
    else:
        kill_matrix_diff = None
        kill_fp = None
        kill_fn = None

    exact_class_ok = (
        class_matrix_diff == 0
        and mutant_kill_vector_diff == 0
        and per_mutant_count_diff == 0
        and ms_dm_diff == 0.0
        and ms_classic_diff == 0.0
    )
    if require_kill_matrix:
        exact_ok = bool(exact_class_ok and (kill_matrix_diff == 0))
    else:
        exact_ok = bool(exact_class_ok)

    return {
        "ms_dm_diff": ms_dm_diff,
        "ms_classic_diff": ms_classic_diff,
        "per_mutant_count_diff": per_mutant_count_diff,
        "mutant_kill_vector_diff": mutant_kill_vector_diff,
        "class_matrix_diff": class_matrix_diff,
        "class_fp": class_fp,
        "class_fn": class_fn,
        "kill_matrix_diff": kill_matrix_diff,
        "kill_fp": kill_fp,
        "kill_fn": kill_fn,
        "exact_class_ok": bool(exact_class_ok),
        "exact_ok": bool(exact_ok),
    }
