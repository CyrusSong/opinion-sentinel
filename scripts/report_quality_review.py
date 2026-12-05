import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.evaluation import load_risk_events, load_sentiment_samples
from app.report_quality import prepare_blind_review, review_status, score_blind_review
from app.reporting import OllamaNarrativeProvider

ROOT = Path(__file__).parents[1]


async def prepare(args: argparse.Namespace) -> None:
    samples = load_sentiment_samples(args.dataset_dir / "sentiment_labeled.jsonl")
    events = load_risk_events(args.dataset_dir / "risk_events.json")[: args.limit]
    narrative_provider = None
    provider_name = "template"
    if args.provider == "ollama":
        settings = get_settings()
        narrative_provider = OllamaNarrativeProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_template=False,
        )
        provider_name = f"ollama:{settings.ollama_model}"
    review_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{args.provider}"
    output_dir = ROOT / "evaluation" / "report-quality" / review_id
    manifest = await prepare_blind_review(
        output_dir,
        events,
        samples,
        narrative_provider=narrative_provider,
        provider_name=provider_name,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Blind tasks: {output_dir / 'blind_tasks.jsonl'}")
    print(f"Score template: {output_dir / 'scores.csv'}")
    print("Do not open answer_key.json until scoring is complete.")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets", help="Directory containing your labeled evaluation files")
    prepare_parser.add_argument(
        "--provider",
        choices=["template", "ollama"],
        default="ollama",
    )
    prepare_parser.add_argument("--limit", type=int, default=2)
    prepare_parser.add_argument("--seed", type=int, default=42)
    for command in ("score", "status"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--review-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if not 1 <= args.limit <= 10:
            raise ValueError("--limit must be between 1 and 10")
        asyncio.run(prepare(args))
    elif args.command == "score":
        score_blind_review(args.review_dir)
        print((args.review_dir / "summary.md").read_text(encoding="utf-8"))
        print(f"Scored report: {args.review_dir / 'report.json'}")
    else:
        print(json.dumps(review_status(args.review_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
