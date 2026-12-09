"""Programmatic verifiable reward scoring for diagnostic outputs (eval & GRPO-ready)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Set

from autolog.diagnostics.event_schema import VALID_DIAGNOSTIC_STATUSES
from autolog.diagnostics.pack_loader import ResolvedDomainPack


_JSON_BLOCK_RE = re.compile(r"<\|json_start\|>\s*(.*?)\s*<\|json_end\|>", re.DOTALL)
_REQUIRED_KEYS = ("use_case", "status", "evidence", "explanation", "unknowns")


@dataclass(frozen=True)
class RewardBreakdown:
    total_reward: float
    r_use_case: float
    r_status: float
    r_failure_stage: float
    r_evidence: float
    r_json: float
    r_abstention: float
    hallucination_penalty: float
    json_valid: bool
    hallucinated_line_ids: tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_reward": round(self.total_reward, 4),
            "r_use_case": round(self.r_use_case, 4),
            "r_status": round(self.r_status, 4),
            "r_failure_stage": round(self.r_failure_stage, 4),
            "r_evidence": round(self.r_evidence, 4),
            "r_json": round(self.r_json, 4),
            "r_abstention": round(self.r_abstention, 4),
            "hallucination_penalty": round(self.hallucination_penalty, 4),
            "json_valid": self.json_valid,
            "hallucinated_line_ids": list(self.hallucinated_line_ids),
        }


def _parse_json_candidate(raw_output: str) -> Optional[Dict[str, Any]]:
    text = raw_output.strip()
    m = _JSON_BLOCK_RE.search(text)
    blob = m.group(1).strip() if m else text
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def compute_verifiable_reward(
    raw_model_output: str,
    expected_output: Mapping[str, Any],
    *,
    valid_line_ids: Sequence[int],
    pack: Optional[ResolvedDomainPack] = None,
) -> RewardBreakdown:
    """Compute composite verifiable diagnostic reward:
    R = 0.25*R_u + 0.20*R_s + 0.15*R_f + 0.20*R_e + 0.10*R_j + 0.10*R_a - P_halluc
    """
    parsed = _parse_json_candidate(raw_model_output)
    if parsed is None:
        return RewardBreakdown(
            total_reward=0.0,
            r_use_case=0.0,
            r_status=0.0,
            r_failure_stage=0.0,
            r_evidence=0.0,
            r_json=0.0,
            r_abstention=0.0,
            hallucination_penalty=0.0,
            json_valid=False,
            hallucinated_line_ids=(),
        )

    has_required = all(k in parsed for k in _REQUIRED_KEYS)
    status_ok = parsed.get("status") in VALID_DIAGNOSTIC_STATUSES
    evidence_is_list = isinstance(parsed.get("evidence"), list)
    unknowns_is_list = isinstance(parsed.get("unknowns"), list)
    r_json = 1.0 if (has_required and status_ok and evidence_is_list and unknowns_is_list) else 0.25

    exp_use_case = str(expected_output.get("use_case", "UNKNOWN"))
    exp_status = str(expected_output.get("status", "UNKNOWN"))
    exp_stage = expected_output.get("failure_stage")
    exp_error = expected_output.get("error_code")

    pred_use_case = str(parsed.get("use_case", ""))
    pred_status = str(parsed.get("status", ""))
    pred_stage = parsed.get("failure_stage")
    pred_error = parsed.get("error_code")

    r_use_case = 1.0 if pred_use_case == exp_use_case else 0.0
    r_status = 1.0 if pred_status == exp_status else 0.0

    # Failure stage & error code correctness
    if exp_status == "FAILED":
        stage_match = 1.0 if pred_stage == exp_stage else 0.0
        err_match = 1.0 if pred_error == exp_error else 0.0
        r_failure_stage = 0.5 * stage_match + 0.5 * err_match
    else:
        # Reward not fabricating failure_stage/error_code on non-FAILED journeys
        r_failure_stage = 1.0 if (pred_stage is None and pred_error is None) else 0.0

    # Evidence F1 + hallucinated line_id penalty
    valid_id_set = {int(i) for i in valid_line_ids}
    pred_ids: Set[int] = set()
    hallucinated: Set[int] = set()
    if evidence_is_list:
        for item in parsed["evidence"]:
            if isinstance(item, dict) and isinstance(item.get("line_id"), int) and not isinstance(item.get("line_id"), bool):
                lid = int(item["line_id"])
                pred_ids.add(lid)
                if lid not in valid_id_set:
                    hallucinated.add(lid)

    exp_ids: Set[int] = {
        int(item["line_id"])
        for item in expected_output.get("evidence", [])
        if isinstance(item, Mapping) and "line_id" in item
    }
    if not exp_ids and not pred_ids:
        r_evidence = 1.0
    elif not pred_ids or not exp_ids:
        r_evidence = 0.0
    else:
        tp = len(pred_ids & exp_ids)
        prec = tp / len(pred_ids)
        rec = tp / len(exp_ids)
        r_evidence = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Abstention quality
    if exp_status == "UNKNOWN":
        r_abstention = 1.0 if pred_status == "UNKNOWN" else 0.0
    else:
        r_abstention = 0.0 if pred_status == "UNKNOWN" else 1.0

    # Hallucination penalty: nonexistent line_ids or invalid pack taxonomy
    penalty = 0.0
    if hallucinated:
        penalty += 0.5
    if pack is not None and pred_use_case not in ("UNKNOWN", "") and pred_use_case not in pack.valid_use_cases:
        penalty += 0.25

    weighted = (
        0.25 * r_use_case
        + 0.20 * r_status
        + 0.15 * r_failure_stage
        + 0.20 * r_evidence
        + 0.10 * r_json
        + 0.10 * r_abstention
        - penalty
    )
    return RewardBreakdown(
        total_reward=max(-1.0, min(1.0, weighted)),
        r_use_case=r_use_case,
        r_status=r_status,
        r_failure_stage=r_failure_stage,
        r_evidence=r_evidence,
        r_json=r_json,
        r_abstention=r_abstention,
        hallucination_penalty=penalty,
        json_valid=(r_json == 1.0),
        hallucinated_line_ids=tuple(sorted(hallucinated)),
    )
