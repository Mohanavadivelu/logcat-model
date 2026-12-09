"""Stratified cross-platform diagnostic benchmark runner and scorecard generator."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from autolog.data.dataset_builder import (
    DiagnosticSample,
    build_starter_corpus_samples,
    load_jsonl_samples,
)
from autolog.inference.diagnostic_pipeline import HybridDiagnosticPipeline
from autolog.model.config import AutoLogConfig
from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint
from tokenizer.tokenizer_utils import AutoLogTokenizer


def _infer_slice_name(sample: DiagnosticSample) -> str:
    exp_status = sample.expected_output.get("status", "UNKNOWN")
    if exp_status == "UNKNOWN" or sample.expected_output.get("use_case") == "UNKNOWN":
        return "negative_confounders"
    if sample.input_mode == "raw" and not sample.normalized_events:
        return "ood_raw_only"
    if sample.domain == "APP_LIFECYCLE":
        return "android_core"
    if sample.platform_profile == "android_phone":
        return "android_phone"
    if sample.platform_profile == "android_automotive":
        return "android_automotive"
    return sample.platform_profile


def _sample_to_raw_lines(sample: DiagnosticSample) -> List[str]:
    lines: List[str] = []
    for rec in sample.input_logs:
        ts = rec.get("timestamp_ms", 0)
        lvl = rec.get("level", "I")
        tag = rec.get("tag", "UNKNOWN")
        msg = rec.get("message", "")
        lines.append(f"[+{ts}ms] {lvl} {tag}: {msg}")
    return lines


def _pack_for_sample(sample: DiagnosticSample) -> str:
    if sample.platform_profile == "android_phone":
        return "android-phone"
    if sample.platform_profile == "android_automotive":
        return "android-automotive"
    return "android-core"


@dataclass
class _SliceAccumulator:
    total: int = 0
    use_case_correct: int = 0
    status_correct: int = 0
    true_failed: int = 0
    detected_failed: int = 0
    failure_stage_correct: int = 0
    non_failed_total: int = 0
    false_positives: int = 0
    true_unknown: int = 0
    correct_abstentions: int = 0
    evidence_tp: int = 0
    evidence_pred_total: int = 0
    evidence_exp_total: int = 0
    hallucinated_reports: int = 0

    def to_metrics(self) -> Dict[str, Any]:
        return {
            "count": self.total,
            "use_case_accuracy": round(self.use_case_correct / self.total, 4) if self.total else 0.0,
            "status_accuracy": round(self.status_correct / self.total, 4) if self.total else 0.0,
            "failure_detection_recall": (
                round(self.detected_failed / self.true_failed, 4) if self.true_failed else None
            ),
            "false_positive_rate": (
                round(self.false_positives / self.non_failed_total, 4) if self.non_failed_total else 0.0
            ),
            "failure_stage_accuracy": (
                round(self.failure_stage_correct / self.true_failed, 4) if self.true_failed else None
            ),
            "evidence_precision": (
                round(self.evidence_tp / self.evidence_pred_total, 4)
                if self.evidence_pred_total
                else 1.0
            ),
            "evidence_recall": (
                round(self.evidence_tp / self.evidence_exp_total, 4)
                if self.evidence_exp_total
                else 1.0
            ),
            "abstention_accuracy": (
                round(self.correct_abstentions / self.true_unknown, 4) if self.true_unknown else None
            ),
            "hallucinated_line_id_rate": (
                round(self.hallucinated_reports / self.total, 4) if self.total else 0.0
            ),
        }


def run_benchmark(
    samples: Sequence[DiagnosticSample],
    *,
    model: Optional[AutoLogR1] = None,
    tokenizer: Optional[AutoLogTokenizer] = None,
    checkpoint_label: str = "deterministic-baseline",
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Evaluate deterministic-only or hybrid model across stratified diagnostic slices."""
    pipelines: Dict[str, HybridDiagnosticPipeline] = {}
    slice_accs: Dict[str, _SliceAccumulator] = {}
    overall = _SliceAccumulator()
    validator_counts: Counter[str] = Counter()

    for sample in samples:
        pack_id = _pack_for_sample(sample)
        if pack_id not in pipelines:
            pipelines[pack_id] = HybridDiagnosticPipeline.from_profile(
                pack_id, model=model, tokenizer=tokenizer
            )
        pipe = pipelines[pack_id]

        raw_lines = _sample_to_raw_lines(sample)
        start_lid = int(sample.input_logs[0]["line_id"]) if sample.input_logs else 1
        # Map sequential line IDs back if input_logs has non-contiguous line IDs
        valid_ids = {int(r["line_id"]) for r in sample.input_logs}

        analysis = pipe.analyze_lines(
            raw_lines,
            android_api=sample.android_api,
            software_version=sample.software_version,
            start_line_id=start_lid,
            max_new_tokens=max_new_tokens,
        )
        rep = analysis.report
        validator_counts[rep.validation.status] += 1

        exp = sample.expected_output
        exp_uc = str(exp.get("use_case", "UNKNOWN"))
        exp_status = str(exp.get("status", "UNKNOWN"))
        exp_stage = exp.get("failure_stage")
        exp_ids = {
            int(e["line_id"]) for e in exp.get("evidence", []) if isinstance(e, dict) and "line_id" in e
        }
        # Re-map sequential parsed line_ids to original sample line_ids for exact comparison
        id_remap = {
            start_lid + idx: int(rec["line_id"]) for idx, rec in enumerate(sample.input_logs)
        }
        pred_ids = {id_remap.get(e.line_id, e.line_id) for e in rep.evidence}
        has_hallucinated_id = any(lid not in valid_ids for lid in pred_ids)

        slice_name = _infer_slice_name(sample)
        acc = slice_accs.setdefault(slice_name, _SliceAccumulator())

        for target_acc in (acc, overall):
            target_acc.total += 1
            if rep.use_case == exp_uc:
                target_acc.use_case_correct += 1
            if rep.status == exp_status:
                target_acc.status_correct += 1
            if exp_status == "FAILED":
                target_acc.true_failed += 1
                if rep.status == "FAILED":
                    target_acc.detected_failed += 1
                if rep.failure_stage == exp_stage:
                    target_acc.failure_stage_correct += 1
            else:
                target_acc.non_failed_total += 1
                if rep.status == "FAILED":
                    target_acc.false_positives += 1
            if exp_status == "UNKNOWN":
                target_acc.true_unknown += 1
                if rep.status == "UNKNOWN":
                    target_acc.correct_abstentions += 1

            target_acc.evidence_tp += len(pred_ids & exp_ids)
            target_acc.evidence_pred_total += len(pred_ids)
            target_acc.evidence_exp_total += len(exp_ids)
            if has_hallucinated_id:
                target_acc.hallucinated_reports += 1

    return {
        "checkpoint": checkpoint_label,
        "eval_dataset_version": "1.0",
        "overall": overall.to_metrics(),
        "slices": {name: acc.to_metrics() for name, acc in sorted(slice_accs.items())},
        "validator_stats": dict(sorted(validator_counts.items())),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run stratified AutoLog-R1 diagnostic evaluation.")
    parser.add_argument("--eval-jsonl", help="Path to evaluation JSONL (defaults to starter fixtures)")
    parser.add_argument("--model-config", default="configs/model/autolog_50m.yaml")
    parser.add_argument("--checkpoint", help="Optional model checkpoint for hybrid evaluation")
    parser.add_argument("--tokenizer", help="Path to tokenizer.json (required if --checkpoint is set)")
    parser.add_argument("--output", help="Optional path to write JSON scorecard")
    args = parser.parse_args(argv)

    samples = load_jsonl_samples(args.eval_jsonl) if args.eval_jsonl else build_starter_corpus_samples()
    model = None
    tok = None
    label = "deterministic-baseline"

    if args.checkpoint:
        if not args.tokenizer:
            parser.error("--tokenizer is required when --checkpoint is specified")
        cfg = AutoLogConfig.from_yaml(args.model_config)
        model = AutoLogR1(cfg)
        load_checkpoint(args.checkpoint, model=model, map_location="cpu")
        tok = AutoLogTokenizer.load(args.tokenizer)
        label = Path(args.checkpoint).name

    scorecard = run_benchmark(samples, model=model, tokenizer=tok, checkpoint_label=label)
    rendered = json.dumps(scorecard, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
