"""Turn results/metrics.json into a Markdown table (results/metrics.md)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    lines = ["| Model | NDCG@10 (95% CI) | Recall@10 | Precision@10 | MAP@10 | Hit rate@10 | Coverage | Pop. percentile |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in m["test"].items():
        lo, hi = r["ndcg_ci95"]
        lines.append(f"| {name} | {r['ndcg']:.3f} ({lo:.3f}-{hi:.3f}) | {r['recall']:.3f} | {r['precision']:.3f} | "
                     f"{r['map']:.3f} | {r['hit_rate']:.3f} | {r['coverage']:.3f} | {r['popularity_percentile']:.3f} |")
    (ROOT / "results" / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
