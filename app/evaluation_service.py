import json
from datetime import UTC, datetime
from pathlib import Path

from app.annotation import load_aspect_samples
from app.aspect_sentiment import OllamaAspectSentimentAnalyzer
from app.config import Settings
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
    SentimentAnalyzer,
    TransformersSentimentAnalyzer,
)


class EvaluationService:
    def __init__(self, settings: Settings, analyzer: SentimentAnalyzer) -> None:
        self._settings = settings
        self._analyzer = analyzer
        self._project_root = settings.project_root.resolve()
        self._root = Path(settings.evaluation_report_root)
        if not self._root.is_absolute():
            self._root = self._project_root / self._root
        self._root = self._root.resolve()

    def _report_path(self, report_id: str) -> Path:
        if not report_id or Path(report_id).name != report_id:
            raise ValueError("Invalid report ID")
        path = (self._root / report_id).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError("Invalid report path")
        if not path.is_dir():
            raise FileNotFoundError(f"Report {report_id} does not exist")
        return path

    def get_report(self, report_id: str) -> dict:
        path = self._report_path(report_id)
        report = {
            "report_id": report_id,
            "summary_markdown": (path / "summary.md").read_text(encoding="utf-8"),
            "sentiment": json.loads((path / "sentiment.json").read_text(encoding="utf-8")),
            "risk": json.loads((path / "risk.json").read_text(encoding="utf-8")),
            "agent_comparison": json.loads(
                (path / "agent_comparison.json").read_text(encoding="utf-8")
            ),
        }
        aspect_path = path / "aspect_sentiment.json"
        if aspect_path.exists():
            report["aspect_sentiment"] = json.loads(aspect_path.read_text(encoding="utf-8"))
        return report

    def list_reports(self) -> list[dict]:
        if not self._root.exists():
            return []
        reports = []
        for path in self._root.iterdir():
            if not path.is_dir() or not (path / "sentiment.json").exists():
                continue
            sentiment = json.loads((path / "sentiment.json").read_text(encoding="utf-8"))
            reports.append(
                {
                    "report_id": path.name,
                    "sample_count": sentiment["sample_count"],
                    "accuracy": sentiment["metrics"]["accuracy"],
                    "macro_f1": sentiment["metrics"]["macro_f1"],
                    "negative_recall": sentiment["metrics"]["negative_recall"],
                    "aspect_f1": sentiment["metrics"]["aspect_f1"],
                    "modified_at": datetime.fromtimestamp(
                        path.stat().st_mtime,
                        tz=UTC,
                    ).isoformat(),
                }
            )
        return sorted(reports, key=lambda item: item["modified_at"], reverse=True)

    async def run(self, provider: str) -> dict:
        if provider not in {"heuristic", "transformers", "ollama"}:
            raise ValueError(f"Unsupported evaluation provider: {provider}")
        dataset_dir = self._project_root / "datasets"
        required = ("sentiment_labeled.jsonl", "risk_events.json", "aspect_sentiment_labeled.jsonl")
        missing = [name for name in required if not (dataset_dir / name).is_file()]
        if missing:
            raise ValueError("请在 PROJECT_ROOT/datasets 中准备自有评测数据。缺少 " + ", ".join(missing))
        samples = load_sentiment_samples(dataset_dir / "sentiment_labeled.jsonl")
        events = load_risk_events(dataset_dir / "risk_events.json")
        if provider == self._settings.sentiment_provider:
            analyzer = self._analyzer
        elif provider == "heuristic":
            analyzer = HeuristicSentimentAnalyzer()
        elif provider == "ollama":
            analyzer = OllamaAspectSentimentAnalyzer(
                base_url=self._settings.ollama_base_url,
                model=self._settings.ollama_model,
                timeout_seconds=self._settings.ollama_timeout_seconds,
                fallback_to_heuristic=self._settings.aspect_ollama_fallback_to_heuristic,
            )
        else:
            analyzer = HybridSentimentAnalyzer(
                TransformersSentimentAnalyzer(self._settings.sentiment_model_name)
            )

        aspect_samples = load_aspect_samples(
            dataset_dir / "aspect_sentiment_labeled.jsonl"
        )
        sentiment = await evaluate_sentiment(analyzer, samples)
        risk = evaluate_risk_rules(events, samples)
        agents = await compare_agent_variants(events, samples)
        aspect_sentiments = await evaluate_aspect_sentiments(analyzer, aspect_samples)
        report_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{provider}"
        output_dir = self._root / report_id
        write_evaluation_reports(
            output_dir,
            provider,
            sentiment,
            risk,
            agents,
            aspect_sentiments=aspect_sentiments,
        )
        return {"report_id": report_id, "report": self.get_report(report_id)}
