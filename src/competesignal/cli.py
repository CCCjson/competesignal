"""Command-line entry point."""

import argparse
import json
import sys

from competesignal.config import ROOT, Config, ConfigError, load_config
from competesignal.ingest import DataError
from competesignal.llm import BudgetExceeded, CacheMiss, LLMClient, VendorError

STAGES = {
    "ingest": "read documents and route them to text or vision",
    "extract": "extract offers with language models and resolve disagreements",
    "normalise": "standardise names and match master data",
    "benchmark": "fit the market price model",
    "winmodel": "fit the win model",
    "simulate": "run the price and review-queue scenarios",
    "report": "write tables, figures and the cost report",
}
LIMITED = ("ingest", "extract")
EVALUATIONS = ("parsers", "render", "bakeoff", "calibrate")


def build_parser() -> argparse.ArgumentParser:
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument(
        "--live", action="store_true", help="call models on cache misses (costs money)"
    )
    parser = argparse.ArgumentParser(
        prog="competesignal",
        description="Competitor quote intelligence. Replays cached model responses by default.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("run", parents=[live], help="run the full pipeline")
    for name, text in STAGES.items():
        stage = commands.add_parser(name, parents=[live], help=f"up to this stage: {text}")
        if name in LIMITED:
            stage.add_argument(
                "--limit", type=int, metavar="N", help="use only the first N documents"
            )
    evaluation = commands.add_parser("eval", parents=[live], help="run one evaluation")
    evaluation.add_argument("name", choices=EVALUATIONS)
    evaluation.add_argument(
        "--estimate", action="store_true", help="bakeoff only: print calls and cost, call nothing"
    )
    commands.add_parser(
        "smoke", parents=[live], help="one text and one image document through all vendors"
    )
    return parser


def run_pipeline(config: Config, last: str, *, live: bool, limit: int | None) -> None:
    """Run the stages in order up to and including `last`."""
    from competesignal import benchmark, extract, normalise, report, simulate, winmodel
    from competesignal.ingest import ingest
    from competesignal.master import load_master
    from eval.truth import truth_readings

    steps = list(STAGES)
    wanted = steps[: steps.index(last) + 1]
    documents = ingest(config, limit)
    print(f"ingest: {len(documents)} documents")
    if "extract" not in wanted:
        return

    client = LLMClient(config, live=live)
    master = load_master(config)
    texts = [document for document in documents if document.route == "text"]
    summary = extract.run(config, client, documents, truth_readings(texts), master.quotes)
    print("extract:", json.dumps(summary, indent=2))
    if "normalise" not in wanted:
        return

    import pandas as pd

    rows = pd.read_parquet(config.paths.outputs / "extract" / "accepted_rows.parquet")
    offers = normalise.run(config, rows, master)
    print(f"normalise: {len(offers)} competitor offers")
    if "benchmark" not in wanted:
        return
    market = benchmark.run(config, offers, master)
    print("benchmark: done")
    if "winmodel" not in wanted:
        return
    win = winmodel.run(config, master, market)
    print("winmodel: done")
    if "simulate" not in wanted:
        return
    scenarios = simulate.run(config, master, market, win)
    print("simulate: done")
    if "report" not in wanted:
        return
    report.run(config, market, win, scenarios, provisional=False, production_keys=client.used_keys)
    print(f"report: tables and figures are in {config.paths.outputs}")


def run_evaluation(config: Config, name: str, *, live: bool, estimate: bool) -> None:
    from competesignal.ingest import ingest
    from eval import bakeoff, calibrate, render, truth

    if name == "parsers":
        truth.run(config)
        return
    documents = ingest(config)
    if name == "render":
        images = render.render_benchmark(config, truth.build_truth(documents))
        print(f"render: {len(images)} images")
    elif estimate:
        bakeoff.estimate(config, documents)
    elif name == "bakeoff":
        bakeoff.run(config, LLMClient(config, live=live), documents)
    else:
        calibrate.run(config, LLMClient(config, live=live), documents)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    limit = getattr(args, "limit", None)
    if getattr(args, "estimate", False) and args.name != "bakeoff":
        print("error: --estimate works only with bakeoff", file=sys.stderr)
        return 2
    if limit is not None and limit < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2
    # The eval package sits beside src, so it is importable only from the repository.
    sys.path.insert(0, str(ROOT))
    try:
        config = load_config()
        if args.command == "smoke":
            from competesignal import smoke

            return 0 if smoke.run(config, live=args.live) else 1
        if args.command == "eval":
            run_evaluation(config, args.name, live=args.live, estimate=args.estimate)
        else:
            last = "report" if args.command == "run" else args.command
            run_pipeline(config, last, live=args.live, limit=limit)
    except (BudgetExceeded, ConfigError, CacheMiss, DataError, VendorError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
