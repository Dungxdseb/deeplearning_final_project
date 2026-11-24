import numpy as np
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
