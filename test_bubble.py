"""Regression checks against the report screenshots distributed with the project."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from bubble import BACKGROUND, decode, earlier_fragment, encode, read_report


CARDS = Path(__file__).resolve().parent / "datasets" / "moderation_review_2026-12-03" / "cards"


def card(name):
    return (CARDS / f"{name}.png").read_bytes()


class ReportCropTest(unittest.TestCase):
    def test_latest_report_and_context_isolation(self):
        old = decode(card("C100"))
        latest = decode(card("C014"))
        image = np.full((old.shape[0]+latest.shape[0], 400, 3), BACKGROUND, np.uint8)
        image[:len(old), :old.shape[1]] = old
        image[len(old):, :latest.shape[1]] = latest
        report = read_report(encode(image))
        single = read_report(card("C014"))
        self.assertEqual(report.message, single.message)
        self.assertEqual(report.title, single.title)
        image[len(old)+115:] = (45, 140, 62)
        self.assertEqual(read_report(encode(image)).message, single.message)
        self.assertFalse(single.clipped)

    def test_sender_name_is_removed_in_both_layouts(self):
        for name, first_body_row in (("C014", 22), ("C100", 32)):
            frame = decode(card(name))
            original = read_report(card(name))
            self.assertGreaterEqual(original.bounds[1], first_body_row)
            # Overwrite the sender, leaving the fixed forward prefix intact.
            frame[9:first_body_row-2, 100:140] = (82, 78, 74)
            self.assertEqual(read_report(encode(frame)).message, original.message)

    def test_missing_report_or_body_never_sends_a_frame(self):
        with patch.object(main, "visual_decision") as model:
            for png in (card("C012"), encode(np.zeros((100, 200, 3), np.uint8))):
                self.assertEqual(main.classify(png)["label"], "unsure")
            model.assert_not_called()

    def test_button_stack_and_multiple_views(self):
        buttons = read_report(card("C027"))
        self.assertTrue(buttons.clipped)
        self.assertEqual(buttons.bounds[1], 0)
        self.assertGreater(decode(buttons.message).shape[0], 250)
        last = read_report(card("C080b"))
        self.assertTrue(last.clipped)
        self.assertIsNotNone(earlier_fragment(card("C080a"), last.layout))
        self.assertIsNone(earlier_fragment(card("C014"), last.layout))

    def test_title_is_sent_on_first_call_when_available(self):
        for card_id in ("C100", "C103"):
            report = read_report(card(card_id))
            with patch.object(main, "visual_decision", return_value={"label": "clear"}) as model:
                result = main.classify(card(card_id))
                self.assertEqual(result["context_used"], bool(report.title))
                model.assert_called_once_with([report.message], report.clipped, title=report.title)


if __name__ == "__main__":
    unittest.main()
