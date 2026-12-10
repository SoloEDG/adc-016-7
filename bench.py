"""Record repeatable baseline workload timings and reference discrepancies."""
import json
import statistics
import subprocess
import time
import tracemalloc

from feedback.events import EventReader, encode
from feedback.metrics import evaluate
from feedback.replay import Replay
from feedback.training import Model, train_step
from feedback.workload import generate


def measure(run, repeats=7):
    run()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = run()
        samples.append(time.perf_counter_ns()-start)
    tracemalloc.start()
    try:
        run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, {"median_ns":int(statistics.median(samples)),"samples_ns":samples,
                    "python_traced_peak":peak}


def main():
    count = 8000
    events = list(generate(count))
    data = encode(events)
    cutoff = count+100

    def parse():
        reader = EventReader()
        parsed = [row for offset in range(0,len(data),4096)
                  for row in reader.feed(data[offset:offset+4096])]
        reader.finish()
        return parsed

    parsed, parser = measure(parse)
    assert parsed == events

    replay = Replay(parsed)
    rows, join = measure(lambda: replay.rows(cutoff))
    expected_scores = [row.score for row in rows]
    metrics, quality = measure(lambda: evaluate(rows, expected_scores))

    def fit(workers, energy=None):
        model = Model()
        for _ in range(3):
            train_step(model,rows,workers,energy=energy)
        return model

    reference, single = measure(lambda:fit(1))
    sharded, split = measure(lambda:fit(7))
    weight_error = max(abs(sharded.weights[k]-v) for k,v in reference.weights.items())
    square_error = max(abs(sharded.accumulation[k]-v) for k,v in reference.accumulation.items())
    assert weight_error < 1e-12 and square_error < 1e-12

    truth, energy_single = measure(lambda:fit(1, True))
    measured, energy_split = measure(lambda:fit(7, True))
    energy_weight_error = max(abs(measured.weights[k]-v) for k,v in truth.weights.items())
    energy_error = max(abs(measured.energy[k]-v) for k,v in truth.energy.items())
    assert energy_weight_error < 1e-12 and energy_error < 1e-12
    assert measured.statistic == "energy" and not measured.accumulation

    # The budget applies to one step across seven logical shards.
    single_model = Model(statistic="energy")

    def one_energy_step():
        return train_step(single_model, rows, 7, energy=True)

    step_result, energy_step = measure(one_energy_step)
    assert step_result["statistic"] == "energy"
    assert energy_step["median_ns"] < 30_000_000, energy_step["median_ns"]

    history = [e for e in events if e["type"]=="feature" and e["seen"] <= cutoff]
    impressions = [e for e in events if e["type"]=="impression" and e["seen"] <= cutoff]
    entity_ids = {name:i for i,name in enumerate(sorted({e["entity"] for e in impressions}))}
    version_ids = {e["id"]:i for i,e in enumerate(sorted(history,key=lambda x:x["id"]))}
    versions = [f'{entity_ids[e["entity"]]} {e["effective"]} {e["seen"]} {version_ids[e["id"]]}' for e in history]
    requests = [f'{entity_ids[e["entity"]]} {e["time"]}' for e in impressions]
    wire = "\n".join([f"{len(versions)} {len(requests)}",*versions,*requests])+"\n"

    def native_lookup():
        return subprocess.run(["build/feedback-native","lookup"], input=wire, capture_output=True,
                              text=True, check=True).stdout.splitlines()

    results, native = measure(native_lookup)
    assert results == [str(version_ids[r.feature.event]) if r.feature else "-" for r in rows]
    print(json.dumps({"size":count,"seed":16,"event_bytes":len(data),"cutoff":cutoff,
                      "parse":parser,"replay":join,"metrics":quality,"scores":metrics,
                      "training_1":single,"training_7":split,"maximum_weight_difference":weight_error,
                      "maximum_square_difference":square_error,
                      "energy_training_1":energy_single,"energy_training_7":energy_split,
                      "maximum_energy_weight_difference":energy_weight_error,
                      "maximum_energy_difference":energy_error,
                      "energy_step_7":energy_step,"energy_step_budget_ns":30_000_000,"native_lookup":native,
                      "native_memory_note":"python_traced_peak measures parent only"},indent=2))


if __name__ == "__main__":
    main()
