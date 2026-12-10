"""One synchronous sparse logistic step with mergeable worker contributions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
import hashlib
from itertools import chain
import math


@dataclass
class Model:
    weights: dict = field(default_factory=dict)
    accumulation: dict = field(default_factory=dict)
    step: int = 0


def vector(row):
    value = row.feature.value if row.feature else 0
    entity = int.from_bytes(hashlib.blake2b(row.entity.encode(), digest_size=8).digest(), "big")
    return {0: 1, 1: value, 2 + entity % 65536: 1}


def logistic(logit):
    if logit < 0:
        tail = math.exp(logit)
        return tail / (1 + tail)
    return 1 / (1 + math.exp(-logit))


def predict(model, row):
    return logistic(math.fsum(model.weights.get(key,0)*v for key,v in vector(row).items()))


def contribution(rows, weights):
    gradients = defaultdict(list)
    losses = []
    for row in rows:
        features = vector(row)
        logit = math.fsum(weights.get(key,0)*v for key,v in features.items())
        signed = logit if row.label == 0 else -logit
        losses.append(max(signed,0) + math.log1p(math.exp(-abs(signed))))
        residual = logistic(logit) - row.label
        for key, value in features.items():
            gradients[key].append(residual * value)
    return gradients, math.fsum(losses)


def train_step(model, rows, workers=1, rate=0.1, parallel=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    labelled = [row for row in rows if row.label is not None]
    if not labelled:
        return {"step":model.step,"samples":[],"loss":None}
    shards = [labelled[index::workers] for index in range(workers)]
    run = partial(contribution, weights=model.weights)
    if parallel and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(run, shards))
    else:
        results = [run(shard) for shard in shards]
    keys = set().union(*(gradient for gradient, _ in results))
    for key in sorted(keys):
        gradient = math.fsum(chain.from_iterable(part.get(key, ()) for part, _ in results)) / len(labelled)
        square = model.accumulation.get(key,0) + gradient * gradient
        model.accumulation[key] = square
        model.weights[key] = model.weights.get(key,0) - rate * gradient / (math.sqrt(square) + 1e-8)
    model.step += 1
    return {"step":model.step, "samples":[row.sample for row in labelled],
            "loss":math.fsum(loss for _, loss in results) / len(labelled)}
