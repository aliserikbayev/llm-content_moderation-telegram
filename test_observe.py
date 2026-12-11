import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import observe
from bubble import read_report


LOG = Path(__file__).resolve().parent / "log"


class ObservationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = observe.connect(Path(tmp.name))
        self.addCleanup(self.db.close)
        self.capture = observe.Capture(self.db)

    def test_receipt_for_previous_report_and_blind_model_input(self):
        first = (LOG / "20261031_005147.png").read_bytes()
        second = (LOG / "20261031_005152.png").read_bytes()
        for png in (first, first, second, second):
            self.capture.frame(png)
        cards = self.db.execute("SELECT * FROM cards ORDER BY id").fetchall()
        self.assertEqual([c["vote"] for c in cards], ["spam", None])
        report = read_report(first)
        predict = Mock(return_value={"label": "clear"})
        self.assertTrue(observe.process_one(self.db, predict, "qwen3.8-27b"))
        submitted = predict.call_args.args[0]
        self.assertEqual((submitted.message, submitted.title), (report.message, report.title))
        result = self.db.execute("SELECT prediction,vote FROM cards WHERE id=?", (cards[0]["id"],)).fetchone()
        self.assertEqual((json.loads(result["prediction"])["label"], result["vote"]), ("clear", "spam"))

    def test_old_receipt_does_not_become_vote_for_new_card(self):
        self.capture.frame((LOG / "20261031_005152.png").read_bytes())
        self.capture.frame((LOG / "20261031_005217.png").read_bytes())
        self.assertEqual(self.db.execute("SELECT count(vote) FROM cards").fetchone()[0], 0)

    def test_compact_layout_and_recoverable_inference(self):
        self.capture.frame((LOG / "20261101_135416.png").read_bytes())
        with self.assertRaises(ConnectionError):
            observe.process_one(self.db, Mock(side_effect=ConnectionError), "qwen3.8-27b")
        self.capture.frame((LOG / "20261101_135443.png").read_bytes())
        self.assertEqual(self.db.execute("SELECT vote FROM cards ORDER BY id LIMIT 1").fetchone()[0], "spam")
        self.assertTrue(observe.process_one(self.db, Mock(return_value={"label": "clear"}), "qwen3.8-27b"))
        self.assertTrue(observe.process_one(self.db, Mock(return_value={"label": "unrecognized"}), "qwen3.8-27b"))
        self.assertFalse(observe.process_one(self.db, Mock(), "qwen3.8-27b"))


if __name__ == "__main__":
    unittest.main()
