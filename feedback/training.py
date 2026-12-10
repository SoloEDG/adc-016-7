"""One synchronous sparse logistic step with mergeable worker contributions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
import hashlib
from itertools import chain
import math

STATISTICS = ("accumulation", "energy")


@dataclass
class Model:
    weights: dict = field(default_factory=dict)
    accumulation: dict = field(default_factory=dict)
    step: int = 0
    # Appended after ``step`` so positional construction of older callers keeps working.
    energy: dict = field(default_factory=dict)
    statistic: str = "accumulation"

    def __post_init__(self):
        if self.statistic not in STATISTICS:
            raise ValueError(f"unknown statistic {self.statistic!r}")


def vector(row):
    """Aggregate the sparse fields into the coordinates this exposure uses.

    A row may expose an optional ``sparse`` mapping (or iterable of pairs) for
    layouts with several sparse fields.  Fields hitting the same coordinate are
    summed first, so the exposure contributes that coordinate exactly once.
    """
    sparse = getattr(row, "sparse", None)
    if sparse is None:
        value = row.feature.value if row.feature else 0
        entity = int.from_bytes(hashlib.blake2b(row.entity.encode(), digest_size=8).digest(), "big")
        return {0: 1, 1: value, 2 + entity % 65536: 1}
    grouped = defaultdict(list)
    for key, value in (sparse.items() if hasattr(sparse, "items") else sparse):
        grouped[key].append(value)
    return {key: math.fsum(values) for key, values in grouped.items()}


def logistic(logit):
    if logit < 0:
        tail = math.exp(logit)
        return tail / (1 + tail)
    return 1 / (1 + math.exp(-logit))


def predict(model, row):
    return logistic(math.fsum(model.weights.get(key,0)*v for key,v in vector(row).items()))


def contribution(rows, weights, measure_energy=False):
    """Per-sample worker contribution.

    ``gradients`` keeps one signed term per sparse field that hits a
    coordinate.  ``energy`` keeps one non-negative term per exposure and
    coordinate, using the aggregated value the exposure actually uses; a
    coordinate the exposure does not hit contributes nothing.  Retaining the
    per-sample/per-exposure terms lets the merge preserve every signed update
    and every exposure's energy even when a coordinate cancels.
    """
    gradients = defaultdict(list)
    energy = defaultdict(list)
    losses = []
    exposures = 0
    for row in rows:
        features = vector(row)
        logit = math.fsum(weights.get(key,0)*v for key,v in features.items())
        signed = logit if row.label == 0 else -logit
        losses.append(max(signed,0) + math.log1p(math.exp(-abs(signed))))
        residual = logistic(logit) - row.label
        exposures += 1
        for key, value in features.items():
            term = residual * value
            gradients[key].append(term)
            if measure_energy:
                energy[key].append(term * term)
    return gradients, energy, losses, exposures


def statistic_mode(model, energy):
    """Resolve the requested statistic and reject mixed accumulation state."""
    requested = model.statistic if energy is None else ("energy" if energy else "accumulation")
    if requested not in STATISTICS:
        raise ValueError(f"unknown statistic {requested!r}")
    if requested == "energy" and model.accumulation:
        raise ValueError("cannot enable exposure energy after gradient-square accumulation")
    if requested == "accumulation" and (model.statistic == "energy" or model.energy):
        raise ValueError("cannot resume gradient-square accumulation after exposure energy")
    model.statistic = requested
    return requested


def train_step(model, rows, workers=1, rate=0.1, parallel=False, energy=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    mode = statistic_mode(model, energy)
    labelled = [row for row in rows if row.label is not None]
    if not labelled:
        return {"step":model.step,"samples":[],"loss":None,"statistic":mode}
    shards = [labelled[index::workers] for index in range(workers)]
    run = partial(contribution, weights=model.weights, measure_energy=(mode == "energy"))
    if parallel and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(run, shards))
    else:
        results = [run(shard) for shard in shards]
    size = len(labelled)
    keys = set().union(*(gradient for gradient, _, _, _ in results))
    for key in sorted(keys):
        # One compensated sum over all per-sample terms keeps tiny same-sign
        # updates from disappearing next to large opposite ones.
        gradient = math.fsum(chain.from_iterable(part.get(key, ()) for part, _, _, _ in results)) / size
        if mode == "energy":
            measured = math.fsum(chain.from_iterable(part.get(key, ()) for _, part, _, _ in results)) / size
            model.energy[key] = model.energy.get(key, 0) + measured
            denominator = math.sqrt(model.energy[key]) + 1e-8
        else:
            square = model.accumulation.get(key,0) + gradient * gradient
            model.accumulation[key] = square
            denominator = math.sqrt(square) + 1e-8
        model.weights[key] = model.weights.get(key,0) - rate * gradient / denominator
    model.step += 1
    return {"step":model.step, "samples":[row.sample for row in labelled],
            "loss":math.fsum(chain.from_iterable(part for _, _, part, _ in results)) / size,
            "statistic":mode}
