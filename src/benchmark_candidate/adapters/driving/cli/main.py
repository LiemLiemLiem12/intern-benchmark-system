"""Driving adapter: command line. It talks to the application ONLY through inbound ports."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from benchmark_candidate.adapters.driving.cli.candidate_json import candidate_from_json
from benchmark_candidate.application.errors import ApplicationError
from benchmark_candidate.bootstrap.container import build_container
from benchmark_candidate.domain.errors import DomainError

DEFAULT_CONFIG = "configs/benchmark.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bc", description="BENCHMARK-CANDIDATE command line")
    parser.add_argument(
        "--config",
        default=os.environ.get("BC_CONFIG", DEFAULT_CONFIG),
        help=f"path to the YAML config (default: {DEFAULT_CONFIG})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="fit a model on the train split and save its artifacts")
    train.add_argument("model")

    bench = sub.add_parser("benchmark", help="evaluate models side by side on one split")
    bench.add_argument("--models", required=True, help="comma separated, e.g. m1,m2")
    bench.add_argument("--split", default="test", choices=["train", "val", "test"])

    predict = sub.add_parser("predict", help="score one candidate described in a JSON file")
    predict.add_argument("--model", required=True)
    predict.add_argument("--candidate-json", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        container = build_container(Path(args.config))
        if args.command == "train":
            summary = container.train_model.execute(args.model)
            print(f"[train] {summary.model_name}: n_train={summary.n_train} n_val={summary.n_val} "
                  f"val_macro_f1={summary.val_macro_f1} time={summary.train_seconds:.1f}s")
            print(f"        details: {dict(summary.details)}")
        elif args.command == "benchmark":
            names = [n.strip() for n in args.models.split(",") if n.strip()]
            result = container.run_benchmark.execute(names, args.split)
            print(f"[benchmark] split={args.split}")
            for ev in result.report.evaluations:
                ci = f" CI=[{ev.macro_f1_ci[0]:.3f}, {ev.macro_f1_ci[1]:.3f}]" if ev.macro_f1_ci else ""
                print(f"  {ev.model_name:<10} acc={ev.overall.accuracy:.3f} "
                      f"macro_f1={ev.overall.macro_f1:.3f}{ci}")
            print(f"  report: {result.report_location}")
        elif args.command == "predict":
            prediction = container.predict_candidate.execute(args.model, candidate_from_json(args.candidate_json))
            probs = ", ".join(f"{p:.3f}" for p in prediction.probabilities)
            print(f"[predict] {prediction.candidate_id}: {prediction.decision.label} (probabilities: {probs})")
        return 0
    except (ApplicationError, DomainError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
