import json
import os
import math
import random
import subprocess
import unittest
from dataclasses import replace

from feedback.events import EventReader, encode
from feedback.replay import Replay
from feedback.training import Model, train_step, vector
from feedback.metrics import evaluate
from feedback.workload import example


class ReaderTests(unittest.TestCase):
    def parse(self, chunks, limit=4096):
        reader = EventReader(limit)
        result = [item for chunk in chunks for item in reader.feed(chunk)]
        reader.finish()
        return result

    def test_every_cut(self):
        expected = example()
        data = encode(expected)
        for split in range(len(data) + 1):
            self.assertEqual(self.parse([data[:split], b"", data[split:]]), expected)
        self.assertEqual(self.parse(bytes([b]) for b in data), expected)
        randomizer = random.Random(16)
        for _ in range(40):
            cuts = sorted([0, len(data)] + randomizer.choices(range(len(data)), k=21))
            self.assertEqual(self.parse(data[a:b] for a,b in zip(cuts,cuts[1:])), expected)

    def test_reject_tail_and_invalid_encoding(self):
        data = encode(example()[:1])
        with self.assertRaisesRegex(ValueError, "truncated.*byte 0"):
            self.parse([data[:-1]])
        with self.assertRaisesRegex(ValueError, "invalid.*byte 0"):
            self.parse([b"\xff\n"])
        with self.assertRaisesRegex(ValueError, "record too long"):
            self.parse([data], limit=8)
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.parse([bytes([11, 10])])
        with self.assertRaisesRegex(ValueError, "invalid"):
            event = dict(example()[0], entity=chr(0xd800))
            self.parse([json.dumps(event).encode() + b"\n"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.parse([b'{"type":1,"type":2}\n'])


class PipelineTests(unittest.TestCase):
    def test_report_excludes_unseen_label_and_future_feature_time(self):
        replay = Replay(example())
        rows = replay.rows(20)
        self.assertEqual([row.sample for row in rows], ["a", "b", "c"])
        self.assertEqual([row.label for row in rows], [1, 0, None])
        self.assertEqual([row.feature.value for row in rows], [3.0, 4.0, 3.0])
        self.assertEqual(evaluate(rows, [0.75,0.25,0.0]),
                         {"labelled":2, "unlabelled":1, "brier":0.0625, "log_loss":-math.log(0.75)})
        self.assertEqual(replay.rows(40)[2].label, 1)

    def test_retries_and_conflicts(self):
        events = example()
        self.assertEqual(Replay(events + [events[0]]).rows(20), Replay(events).rows(20))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            Replay(events + [{**events[0], "value":0.0}])

    def test_extra_field_values_keep_json_type(self):
        events = example()
        with self.assertRaisesRegex(ValueError, "conflicting"):
            Replay([{**events[0], "trace": True}, {**events[0], "trace": 1}])

    def test_training_retains_small_term_across_shards(self):
        events = []
        for i,value in enumerate((1e100,1,-1e100)):
            f = dict(example()[0], id=f"f{i}", entity=str(i), value=value)
            impression = dict(example()[3], id=f"s{i}", entity=str(i))
            label = dict(example()[7], id=f"l{i}", sample=f"s{i}")
            events.extend((f,impression,label))
        rows = Replay(events).rows(20)
        for workers in (1,2,3):
            model = Model()
            train_step(model, rows, workers)
            self.assertAlmostEqual(model.accumulation[1], (1/6)**2)

    def test_training_with_shared_sparse_coordinate(self):
        rows = Replay(example()).rows(20)
        model = Model()
        # Both labels contribute to shared coordinate 0 and cancel there.
        stats = train_step(model, rows, workers=3)
        self.assertEqual(stats["samples"], ["a","b"])
        self.assertAlmostEqual(stats["loss"], math.log(2))
        self.assertEqual(model.weights[0], 0)
        self.assertAlmostEqual(model.accumulation[1], 0.25 ** 2)
        self.assertAlmostEqual(model.weights[1], -0.1 * 0.25 / (0.25 + 1e-8))

    def test_training_distribution_agrees_to_roundoff(self):
        rows = Replay(example()).rows(40)
        first, second = Model(), Model()
        for _ in range(8):
            train_step(first, rows, workers=1)
            train_step(second, rows, workers=4, parallel=True)
        for key,val in first.weights.items():
            self.assertAlmostEqual(second.weights[key], val, places=14)


class EnergyTests(unittest.TestCase):
    def fixture(self):
        # Two opposite-direction exposures share coordinate 0 and cancel in the
        # merged gradient; each still has to keep its own energy.  One exposure
        # hits coordinate 5 through two sparse fields whose values add to 3.
        # The third exposure is unlabelled and only creates an empty shard.
        rows = Replay(example()).rows(20)[:2]
        shared = replace(rows[0], sample="x", entity="same", sparse=((0, 1), (5, 2), (5, 1)))
        opposite = replace(rows[1], sample="y", entity="same", sparse=((0, 1),))
        blank = replace(rows[0], sample="z", label=None, sparse=((0, 1),))
        return [shared, opposite, blank]

    def test_coordinate_repetition_uses_aggregated_value(self):
        row = self.fixture()[0]
        self.assertEqual(vector(row), {0: 1, 5: 3})

    def test_energy_keeps_both_signs_and_cancelled_gradient(self):
        model = Model()
        stats = train_step(model, self.fixture(), workers=7, energy=True)
        self.assertEqual(stats["statistic"], "energy")
        self.assertEqual(stats["samples"], ["x", "y"])
        self.assertAlmostEqual(stats["loss"], math.log(2))
        self.assertEqual(model.weights[0], 0)
        self.assertEqual(model.accumulation, {})
        # Row x has residual -0.5 and aggregated value 3 => term -1.5.
        # Row y has residual +0.5 => term +0.5 on coordinate 0.
        self.assertAlmostEqual(model.energy[0], (0.5 ** 2 + 0.5 ** 2) / 2)
        self.assertAlmostEqual(model.energy[5], 1.5 ** 2 / 2)

    def test_same_energy_with_one_and_many_workers(self):
        rows = self.fixture()
        single, sharded = Model(statistic="energy"), Model(statistic="energy")
        for _ in range(4):
            train_step(single, rows, workers=1, energy=True)
            train_step(sharded, rows, workers=7, parallel=True, energy=True)
        for key, value in single.weights.items():
            self.assertAlmostEqual(sharded.weights[key], value, places=15)
        for key, value in single.energy.items():
            self.assertAlmostEqual(sharded.energy[key], value, places=15)
        self.assertEqual(set(sharded.energy), set(single.energy))

    def multi_step_rows(self):
        # Cancellation, a repeated coordinate and unlabelled rows (empty shards)
        # all appear in one batch.
        batch = Replay(example()).rows(40)[:2]
        special = self.fixture()
        return [replace(batch[0], sample="p", sparse=((0, 1), (5, 2), (5, 1))),
                replace(batch[1], sample="q", sparse=((0, 1),)),
                replace(batch[0], sample="r"),
                special[2]]

    def test_multi_step_against_single_batch_reference(self):
        # A multi-step, one-worker run on the whole batch is the reference for
        # weights, losses and per-exposure energy after every step.
        rows = self.multi_step_rows()
        reference, sharded = Model(statistic="energy"), Model(statistic="energy")
        for step in range(1, 6):
            expected = train_step(reference, rows, workers=1, energy=True)
            actual = train_step(sharded, rows, workers=7, energy=True)
            self.assertEqual(actual["step"], step)
            self.assertEqual(actual["samples"], expected["samples"])
            self.assertAlmostEqual(actual["loss"], expected["loss"], places=14)
        for key, value in reference.weights.items():
            self.assertAlmostEqual(sharded.weights[key], value, places=14)
        for key, value in reference.energy.items():
            self.assertAlmostEqual(sharded.energy[key], value, places=14)
        self.assertEqual(set(sharded.energy), set(reference.energy))

    def test_rejects_mixed_statistic_state(self):
        rows = self.fixture()
        with self.assertRaisesRegex(ValueError, "exposure energy"):
            train_step(Model(accumulation={0:1.0}), rows, energy=True)
        with self.assertRaisesRegex(ValueError, "gradient-square"):
            train_step(Model(energy={0:1.0}), rows, energy=False)
        with self.assertRaisesRegex(ValueError, "gradient-square"):
            train_step(Model(energy={0:1.0}), rows)
        with self.assertRaisesRegex(ValueError, "unknown statistic"):
            Model(statistic="bogus")

    def test_accumulation_mode_can_be_requested_explicitly(self):
        model = Model()
        stats = train_step(model, self.fixture(), workers=3, energy=False)
        self.assertEqual(stats["statistic"], "accumulation")
        self.assertIn(0, model.accumulation)
        self.assertEqual(model.energy, {})

    def test_energy_survives_an_empty_batch_and_keeps_its_caliber(self):
        model = Model(statistic="energy")
        first = train_step(model, self.fixture(), workers=3, energy=True)
        accrued = dict(model.energy)
        empty_rows = [replace(row, label=None) for row in self.fixture()]
        stats = train_step(model, empty_rows, workers=7)
        self.assertEqual(stats["samples"], [])
        self.assertIsNone(stats["loss"])
        self.assertEqual(stats["statistic"], "energy")
        self.assertEqual(stats["step"], first["step"])
        self.assertEqual(model.energy, accrued)


class NativeTests(unittest.TestCase):
    def command(self, command, data):
        return subprocess.run([os.getenv("FEEDBACK_NATIVE", "build/feedback-native"), command], input=data,
                              text=True, capture_output=True, check=True).stdout.splitlines()

    def test_lookup_tie_and_missing(self):
        data = "3 4\n2 5 7 101\n2 5 9 102\n2 10 11 103\n2 5\n9 20\n2 4\n2 10\n"
        self.assertEqual(self.command("lookup", data), ["102","-","-","103"])

    def test_rank_preserves_input_order_for_score_ties(self):
        self.assertEqual(self.command("rank","4 4\n7 2\n2 3\n8 2\n1 -3\n"),
                         ["2","7","8","1"])
