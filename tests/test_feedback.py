import json
import os
import math
import random
import subprocess
import unittest

from feedback.events import EventReader, encode
from feedback.replay import Replay
from feedback.training import Model, train_step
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
