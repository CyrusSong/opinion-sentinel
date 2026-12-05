import argparse
import asyncio
import json
from pathlib import Path

from app.annotation import load_aspect_samples
from app.aspect_sentiment import OllamaAspectSentimentAnalyzer
from app.config import get_settings
from app.evaluation import evaluate_aspect_sentiments
from app.sentiment import HeuristicSentimentAnalyzer, HybridSentimentAnalyzer, TransformersSentimentAnalyzer

ROOT = Path(__file__).parents[1]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets", help="Directory containing your labeled evaluation files")
    parser.add_argument("--provider", choices=["heuristic", "transformers", "ollama"], default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "reports" / "aspect-latest.json")
    args = parser.parse_args()
    settings = get_settings()

    if args.provider == "ollama":
        analyzer = OllamaAspectSentimentAnalyzer(
            base_url=settings.ollama_base_url,
            model=args.model or settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_heuristic=settings.aspect_ollama_fallback_to_heuristic,
        )
    elif args.provider == "transformers":
        analyzer = HybridSentimentAnalyzer(
            TransformersSentimentAnalyzer(args.model or settings.sentiment_model_name)
        )
    else:
        analyzer = HeuristicSentimentAnalyzer()

    samples = load_aspect_samples(args.dataset_dir / "aspect_sentiment_labeled.jsonl")
    if args.limit is not None:
        samples = samples[: args.limit]
    result = await evaluate_aspect_sentiments(analyzer, samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        key: value
        for key, value in result.items()
        if key not in {"bad_cases", "errors", "per_aspect"}
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
