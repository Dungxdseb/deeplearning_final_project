import json
from pathlib import Path

import pandas as pd
from .metrics import scores


def evaluate(actual, predicted, groups):
    result = {
        "overall": scores(actual, predicted),
        "horizons": [scores(actual[:, step], predicted[:, step])
                     for step in range(actual.shape[1])],
        "groups": {},
    }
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
                "Selection MAE": result.get("selection_MAE"),
                "Selection windows": result.get("selection_windows"),
                "Windows": coverage["evaluable"],
                "Coverage": f"{coverage['evaluable'] / coverage['candidates']:.1%}",
            })
        print(f"\n{split.upper()}")
        table = pd.DataFrame(rows)
        print(table.to_string(index=False, float_format="{:.3f}".format))
    print("\nSelected:", report["selected"])


if __name__ == "__main__":
    path = Path(__file__).parent / "artifacts/comparison.json"
    print_comparison(path)
