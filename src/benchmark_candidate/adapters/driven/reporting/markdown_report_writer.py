from __future__ import annotations

from datetime import datetime
from pathlib import Path

from benchmark_candidate.domain.model.decision import Decision
from benchmark_candidate.domain.model.report import EvaluationReport, Metrics
from benchmark_candidate.domain.services.slicing import SLICE_ORDER


def _cell(metrics: Metrics | None) -> str:
    return "—" if metrics is None else f"{metrics.macro_f1:.3f} (n={metrics.n})"


class MarkdownReportWriter:
    """Writes `<runs>/reports/benchmark_<split>.md`."""

    def __init__(self, runs_dir: Path) -> None:
        self._dir = Path(runs_dir) / "reports"

    def write(self, report: EvaluationReport) -> str:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"benchmark_{report.split.value}.md"
        path.write_text(self._render(report), encoding="utf-8")
        return str(path)

    @staticmethod
    def _render(report: EvaluationReport) -> str:
        labels = ", ".join(d.label for d in Decision)
        lines = [
            f"# Benchmark report — split `{report.split.value}`",
            "",
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            "",
            "## Overall",
            "",
            "| Model | N | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Predict time (s) |",
            "| :--- | ---: | ---: | :--- | ---: | ---: |",
        ]
        for ev in report.evaluations:
            ci = f" [{ev.macro_f1_ci[0]:.3f}, {ev.macro_f1_ci[1]:.3f}]" if ev.macro_f1_ci else ""
            lines.append(
                f"| `{ev.model_name}` | {ev.overall.n} | {ev.overall.accuracy:.3f} | "
                f"{ev.overall.macro_f1:.3f}{ci} | {ev.overall.weighted_f1:.3f} | {ev.predict_seconds:.2f} |"
            )

        present = [name for name in SLICE_ORDER if any(name in ev.slices for ev in report.evaluations)]
        if present:
            lines += ["", "## Macro-F1 by pairing profile", "", "| Model | " + " | ".join(present) + " |"]
            lines.append("| :--- | " + " | ".join("---:" for _ in present) + " |")
            for ev in report.evaluations:
                lines.append(f"| `{ev.model_name}` | " + " | ".join(_cell(ev.slices.get(n)) for n in present) + " |")

        lines += ["", f"## Confusion matrices (rows = true, columns = predicted; order: {labels})", ""]
        for ev in report.evaluations:
            lines += [f"**{ev.model_name}**", "", "```"]
            lines += [" ".join(f"{count:4d}" for count in row) for row in ev.overall.confusion]
            lines += ["```", ""]
        return "\n".join(lines) + "\n"
