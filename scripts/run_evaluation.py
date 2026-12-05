import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from app.annotation import load_aspect_samples
from app.aspect_sentiment import OllamaAspectSentimentAnalyzer
from app.config import get_settings
from app.evaluation import (
    compare_agent_variants,
    evaluate_aspect_sentiments,
    evaluate_risk_rules,
    evaluate_sentiment,
    load_risk_events,
    load_sentiment_samples,
    write_evaluation_reports,
)
from app.sentiment import (
    HeuristicSentimentAnalyzer,
    HybridSentimentAnalyzer,
    TransformersSentimentAnalyzer,
)

ROOT = Path(__file__).parents[1]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["heuristic", "transformers", "ollama"],
        default="heuristic",
    )
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    settings = get_settings()
    samples = load_sentiment_samples(args.dataset_dir / "sentiment_labeled.jsonl")
    events = load_risk_events(args.dataset_dir / "risk_events.json")
    if args.provider == "transformers":
        analyzer = HybridSentimentAnalyzer(
            TransformersSentimentAnalyzer(settings.sentiment_model_name)
        )
    elif args.provider == "ollama":
        analyzer = OllamaAspectSentimentAnalyzer(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_heuristic=settings.aspect_ollama_fallback_to_heuristic,
        )
    else:
        analyzer = HeuristicSentimentAnalyzer()

    aspect_samples = load_aspect_samples(args.dataset_dir / "aspect_sentiment_labeled.jsonl")
    sentiment = await evaluate_sentiment(analyzer, samples)
    risk = evaluate_risk_rules(events, samples)
    agents = await compare_agent_variants(events, samples)
    aspect_sentiments = await evaluate_aspect_sentiments(analyzer, aspect_samples)
    output_dir = args.output_dir or (
        ROOT
        / "evaluation"
        / "reports"
        / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{args.provider}"
    )
    write_evaluation_reports(
        output_dir,
        args.provider,
        sentiment,
        risk,
        agents,
        aspect_sentiments=aspect_sentiments,
    )
    print(
        f"Evaluation reports: {output_dir}\n"
        f"Sentiment accuracy: {sentiment['metrics']['accuracy']:.4f}\n"
        f"Sentiment macro-F1: {sentiment['metrics']['macro_f1']:.4f}\n"
        f"Negative recall: {sentiment['metrics']['negative_recall']:.4f}\n"
        f"Aspect sentiment pair F1: {aspect_sentiments['pair_f1']:.4f}\n"
        f"Bad cases: {sentiment['bad_case_count']}\n"
        f"Risk macro-F1: {risk['metrics']['macro_f1']:.4f}\n"
        f"Multi-agent evidence grouping: "
        f"{agents['multi_agent']['evidence_grouping_accuracy']:.4f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
