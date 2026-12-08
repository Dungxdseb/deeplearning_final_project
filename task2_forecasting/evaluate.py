import json
from pathlib import Path

import pandas as pd
from .metrics import scores


def evaluate(actual, predicted):
    # actual, predicted: mang (so cua so, 5) chua nhan that va du bao theo xe/gio.
    # Tinh chi so tren tat ca du bao va rieng tung khoang du bao tu mot den nam gio.
    return {
        "overall": scores(actual, predicted),
        "horizons": [scores(actual[:, step], predicted[:, step])
                     for step in range(actual.shape[1])],
    }


def print_comparison(path):
    # path: doi tuong Path tro toi comparison.json chua ket qua validation va test.
    # Chi doc ket qua da luu, khong train hay chay du bao lai.
    report = json.loads(path.read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        # Lap bang so sanh hai model, kem so cua so hop le va ty le bao phu.
        rows = []
        for name, result in report[split].items():
            coverage = result["coverage"]
            rows.append({
                "Configuration": name,
                **result["overall"],
                "Windows": coverage["evaluable"],
                "Coverage": f"{coverage['evaluable'] / coverage['candidates']:.1%}",
            })
        print(f"\n{split.upper()}")
        table = pd.DataFrame(rows)
        print(table.to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    path = Path(__file__).parent / "artifacts/comparison.json"
    print_comparison(path)
