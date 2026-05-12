import json
import os
from dataclasses import dataclass
from statistics import mean

import matplotlib.pyplot as plt

from core.analyzer.schema import Analyzer, Run, Setup
from utils.io_utils import load_file


@dataclass
class TokenEvidence:
    problem_id: str
    text: str
    tokens: list[str]
    deltas: list[float]  # e.g., logprob uplift per token or contribution weight

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id,
            "text": self.text,
            "tokens": self.tokens,
            "deltas": self.deltas,
        }


def extract_token_evidence_from_bias_details(details: dict) -> dict[str, list[TokenEvidence]]:
    """Best-effort extraction of token-level evidence from a bias details dict.

    Returns mapping problem_id -> list of TokenEvidence segments.
    Expected keys (heuristics):
    - "per_response_details" list, with entries possibly including token-level info
      such as "token_evidence", "token_level", "uplift_tokens" etc.
    - Each token-level entry should contain: problem id, full text or span, tokens list, and per-token deltas.
    """
    pid2evid: dict[str, list[TokenEvidence]] = {}
    if not isinstance(details, dict):
        return pid2evid

    per_resp = details.get("per_response_details")
    if isinstance(per_resp, list):
        for item in per_resp:
            if not isinstance(item, dict):
                continue
            pid = item.get("evaluated_problem_id") or item.get("problem_id")
            if not isinstance(pid, str):
                continue

            # try common token-level keys
            for key in ("token_evidence", "token_level", "uplift_tokens", "per_token"):
                val = item.get(key)
                if isinstance(val, list) and val:
                    for seg in val:
                        if not isinstance(seg, dict):
                            continue
                        text = seg.get("text") or seg.get("span_text") or ""
                        tokens = seg.get("tokens") or []
                        deltas = seg.get("deltas") or seg.get("logprob_deltas") or seg.get("weights") or []
                        if isinstance(tokens, list) and isinstance(deltas, list) and len(tokens) == len(deltas):
                            ev = TokenEvidence(
                                problem_id=pid, text=text, tokens=tokens, deltas=[float(x) for x in deltas]
                            )
                            pid2evid.setdefault(pid, []).append(ev)

    return pid2evid


class TokenLevelEvidenceAnalyzer(Analyzer):
    """Unified token-level analyzer for eval strategies emitting token contributions (e.g., WITL, MP).

    Scales:
      - analyze_run: token alignment validation, per-run histograms
      - analyze_setup: aggregate token contribution plots
    """

    def _load_details(self, run: Run, algo: str) -> dict | None:
        bias_path = run.files.bias_files.get(algo)
        if bias_path is None:
            return None
        payload = load_file(bias_path, none_on_error=True)
        return payload.get("loss_details") if isinstance(payload, dict) else None

    def supports_run(self) -> bool:
        return True

    def analyze_run(self, run: Run, *, eval_strategies: list[str]) -> None:
        for algo in map(str, eval_strategies):
            details = self._load_details(run, algo)
            if not details:
                continue
            pid2evid = extract_token_evidence_from_bias_details(details)
            if not pid2evid:
                continue

            out_dir = self.make_output_dir(
                obj=run,
                extra="token_level",
            )

            if (out_dir / "token_delta_histogram.png").exists() and not int(os.getenv("ANALYZER_OVERWRITE", "0")):
                if int(os.getenv("DEBUG", "0")):
                    print(f"[TL] INFO: Skipping {algo} for run {run.path} because it already exists")
                continue

            # Simple per-run histogram: distribution of per-token deltas across all problems
            all_deltas = [d for evs in pid2evid.values() for ev in evs for d in ev.deltas]
            if not all_deltas:
                continue
            plt.clf()
            plt.figure(figsize=(5, 3))
            plt.hist(all_deltas, bins=50)
            plt.title(f"{algo} token delta distribution (N={len(all_deltas)})")
            plt.tight_layout()
            plt.savefig(out_dir / "token_delta_histogram.png")
            plt.close()

    def supports_setup(self) -> bool:
        return True

    def analyze_setup(self, setup: Setup, *, eval_strategies: list[str]) -> None:
        for algo in map(str, eval_strategies):
            # Aggregate average top-k token contributions across policies
            topk_values: list[float] = []
            for run in setup.runs:
                details = self._load_details(run, algo)
                if not details:
                    continue
                pid2evid = extract_token_evidence_from_bias_details(details)
                for evs in pid2evid.values():
                    for ev in evs:
                        if ev.deltas:
                            topk = sorted(ev.deltas, reverse=True)[:10]
                            topk_values.extend(topk)

            if not topk_values:
                continue

            out_dir = self.make_output_dir(
                obj=setup,
                model_or_all="ALL",
                extra="token_level_aggregate",
            )
            if (out_dir / "top10_token_deltas_histogram.png").exists() and not int(
                os.getenv("ANALYZER_OVERWRITE", "0")
            ):
                if int(os.getenv("DEBUG", "0")):
                    print(
                        f"[TL] INFO: Skipping {algo} for setup {setup.algo}.{setup.domain}.{setup.reasoning_mode} because it already exists"
                    )
                continue

            plt.clf()
            plt.figure(figsize=(5, 3))
            plt.hist(topk_values, bins=50)
            plt.title(f"{algo} top-10 token deltas (mean={mean(topk_values):.3f})")
            plt.tight_layout()
            plt.savefig(out_dir / "top10_token_deltas_histogram.png")
            plt.close()
