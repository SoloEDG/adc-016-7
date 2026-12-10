"""Complete-label evaluation at the selected observation cutoff."""
import math


def evaluate(rows, scores):
    rows, scores = list(rows), list(scores)
    if len(rows) != len(scores):
        raise ValueError("prediction count mismatch")
    losses = []
    squared = []
    for row, score in zip(rows, scores):
        if not 0 <= score <= 1:
            raise ValueError("score must be a probability")
        if row.label is None:
            continue
        probability = score if row.label == 1 else 1 - score
        losses.append(-math.log(max(probability, 1e-15)))
        squared.append((score - row.label) ** 2)
    size = len(losses)
    return {"labelled":size, "unlabelled":len(rows)-size,
            "brier":math.fsum(squared)/size if size else None,
            "log_loss":math.fsum(losses)/size if size else None}
