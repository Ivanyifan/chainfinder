"""Command line entry points; run from the project directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .server import Application, PROJECT_ROOT, read_json, serve


def main():
    parser = argparse.ArgumentParser(description="ChainFinder local research prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    web = commands.add_parser("serve", help="Run the local web interface")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--corpus", type=Path)
    web.add_argument("--entities", type=Path)
    web.add_argument("--run-dir", type=Path)
    web.add_argument("--demo", action="store_true", help="Use the bundled synthetic offline demonstration")

    fetch = commands.add_parser("fetch", help="Download the manifest's real public HTML sources")
    fetch.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "source_manifest.json")
    fetch.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "corpus.json")
    fetch.add_argument("--timeout", type=float, default=12)

    evaluate = commands.add_parser("evaluate", help="Compare retrieval baselines on development seed queries")
    evaluate.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data" / "corpus.json")
    evaluate.add_argument("--entities", type=Path, default=PROJECT_ROOT / "data" / "entities.json")
    evaluate.add_argument("--qrels", type=Path, default=PROJECT_ROOT / "data" / "seed_qrels.json")
    evaluate.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "seed_evaluation.json")

    args = parser.parse_args()
    try:
        if args.command == "serve":
            if not 1 <= args.port <= 65535:
                parser.error("port must be between 1 and 65535")
            app = Application.from_run(args.run_dir) if args.run_dir else Application.from_files(args.corpus, args.entities, args.demo)
            serve(app, args.port)
        elif args.command == "fetch":
            from .ingestion import fetch_manifest
            if args.timeout <= 0:
                parser.error("timeout must be positive")
            report = fetch_manifest(args.manifest, args.output, timeout=args.timeout)
            report_path = args.output.with_name("fetch_report.json")
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            from .evaluate import evaluate_corpus
            report = evaluate_corpus(args.corpus, args.entities, args.qrels, args.output)
            print(json.dumps(report, indent=2, ensure_ascii=False))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
