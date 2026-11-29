import json
from pathlib import Path

import pandas as pd
from .metrics import scores


def evaluate(actual, predicted, groups):
    result = {"overall": scores(actual, predicted)}
    result["horizons"] = [scores(actual[:, h], predicted[:, h]) for h in range(5)]
    result["groups"] = {}
    for group in ("complete", "interior", "first", "last"):
        selected = groups == group
        if selected.any():
            result["groups"][group] = dict(count=int(selected.sum()),
                                          **scores(actual[selected], predicted[selected]))
    return result


def print_comparison(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        rows = []
        for name, result in report[split].items():
            coverage = result.get("coverage") or report["test_coverage"]
            rows.append({
                "Configuration": name,
                **result["overall"],
                "Windows": coverage["evaluable"],
                "Coverage": f"{coverage['evaluable'] / coverage['candidates']:.1%}",
            })
        print(f"\n{split.upper()}")
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    print("\nSelected:", report["selected"])


if __name__ == "__main__":
    path = Path(__file__).parent / "artifacts/comparison.json"
    if not path.exists():
        raise SystemExit(f"No completed experiment at {path}")
    print_comparison(path)
