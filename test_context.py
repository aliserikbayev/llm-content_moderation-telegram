import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import compare_replay
import main
import observe
import replay
from bubble import read_report
from evaluation import load_cards, metrics
from moderation import DECISION, validate, with_history
from repeats import WINDOW, candidate, capture_times, count_groups, earlier

DATASET = Path(__file__).resolve().parent / "datasets" / "moderation_review_2026-12-03"
TEXT = "Требуются помощники на вечер для сортировки писем, пишите нам"
CASE = dict(text=TEXT, group="Работа", intent="вакансия", relevance="relevant",
            evidence="Требуются помощники", reason="Вакансия по теме", label="clear", confidence=.8)
READ = dict(CASE, clipped=False, context_used=True)


class PolicyTest(unittest.TestCase):
    def test_visual_input_and_schema(self):
        image = (DATASET / "cards/C041.png").read_bytes()
        report = read_report(image)
        with patch.object(main, "chat", return_value=json.dumps(CASE)) as chat:
            result = main.classify(image)
        self.assertEqual(result["label"], "clear")
        chat.assert_called_once()
        content = chat.call_args.args[0][1]["content"]
        self.assertEqual([part for part in content if part["type"] == "image_url"],
                         [main.image_part(report.message), main.image_part(report.title)])
        schema = chat.call_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertEqual(list(schema["properties"])[:4], ["text", "group", "intent", "relevance"])
        self.assertEqual(set(schema["required"]), set(CASE))

    def test_grounding_for_all_decisions(self):
        for label in ("spam", "clear", "illegal"):
            for bad in ({"evidence": " "}, {"reason": ""}, {"intent": ""},
                        {"evidence": "Работа"}, {"evidence": "цитата из другого сообщения"}):
                result = validate(dict(CASE, label=label, **bad), True)
                self.assertEqual((result["label"], result["raw_label"], result["confidence"]),
                                 ("unsure", label, 0))
        self.assertEqual(validate(dict(CASE, text="", evidence="значок"), True)["label"], "unsure")
        self.assertEqual(validate(dict(CASE, text="👍", evidence="👍"), True)["label"], "clear")
        self.assertEqual(validate(dict(CASE, text="你好", evidence="你好"), True)["label"], "clear")

    def test_group_cannot_be_invented(self):
        result = validate(CASE, False)
        self.assertEqual((result["group"], result["label"]), ("", "unsure"))
        free = validate(dict(CASE, text="3", evidence="3", relevance="independent"), False)
        self.assertEqual(free["label"], "clear")

    def test_corrupt_output(self):
        for change in (dict(label="yes"), dict(confidence=float("nan")), dict(confidence=True),
                       dict(confidence=2), dict(text=None), dict(relevance="maybe")):
            with self.assertRaises(ValueError):
                validate(dict(CASE, **change), True)


class HistoryTest(unittest.TestCase):
    def test_filter_same_group_duplicates_short_and_clipped(self):
        old = [dict(READ, group=" РАБОТА! "), dict(READ, group="Новая группа", text=TEXT+"!"),
               dict(READ, group="новая  группа"), dict(READ, group="Клуб", text=TEXT.replace("нам","мне")),
               dict(READ, group="Другой", clipped=True), dict(READ, group="")]
        self.assertEqual(count_groups(READ, old), 2)
        self.assertEqual(count_groups(dict(READ, clipped=True), old), 0)
        self.assertEqual(count_groups(dict(READ, group=""), old), 0)
        for text in ("hi", "привет", "Всем добрый день, друзья!", "😀", "12345678901234567890"):
            self.assertFalse(candidate(text))
        self.assertTrue(candidate("限时邀请参加活动马上领取奖励"))

    def test_no_future_or_late_data(self):
        times = {"later": 2, "same": 1, "now": 1, "then": 0, "old": -WINDOW, "edge": 1-WINDOW}
        self.assertEqual(list(earlier({k: k for k in times}, times, "now")), ["then", "edge"])

    def test_no_prior_text_or_vote_in_history_request(self):
        old = dict(READ, group="PrivateOldTitle", vote="private-vote", text=TEXT+"abc")
        answer = {k: CASE[k] for k in DECISION}
        review = Mock(return_value=answer)
        self.assertEqual(with_history(READ, [], review)["label"], "clear")
        review.assert_not_called()
        result = with_history(READ, [old], review)
        self.assertEqual((result["other_groups"], result["label"]), (1, "clear"))
        case = json.loads(review.call_args.args[0][1]["content"])
        self.assertEqual(set(case), {"text", "group", "intent", "relevance", "clipped", "other_groups"})
        self.assertEqual(case["other_groups"], 1)
        self.assertNotIn("PrivateOldTitle", str(case))
        self.assertNotIn("abc", str(case))
        review.return_value = dict(answer, label="spam", evidence="выдуманная цитата")
        self.assertEqual(with_history(READ, [old], review)["label"], "unsure")

    def test_observer_excludes_later_votes_wrong_model_and_stale_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = observe.connect(Path(tmp))
            try:
                before = [(1, 0, "q"), (2, 1, "q"), (3, 2, "q"), (4, -WINDOW, "q"),
                          (5, 0, "other"), (7, 0, "q")]
                db.executemany("""INSERT INTO cards(id, captured_at, model, message, clipped, prediction, vote)
                                  VALUES (?,?,?,x'01',0,?,'spam')""",
                               [(idx, ts, model, json.dumps(dict(READ, group=str(idx))))
                                for idx, ts, model in before])
                db.execute("INSERT INTO cards(id,captured_at,message,clipped) VALUES (6,1,x'01',0)")
                review = Mock(return_value={k: CASE[k] for k in DECISION})
                self.assertTrue(observe.process_one(db, Mock(return_value=READ), "q", review))
                saved = db.execute("SELECT prediction FROM cards WHERE id=6").fetchone()[0]
                self.assertEqual(json.loads(saved)["other_groups"], 1)
            finally:
                db.close()


class ReplayTest(unittest.TestCase):
    def test_order_and_prompt_exclusion(self):
        cards, skipped = load_cards(DATASET)
        times = capture_times(DATASET / "sources.csv", cards)
        self.assertEqual((len(times), skipped), (95, 4))
        self.assertLess(times["C090"], times["C001"])
        self.assertEqual(metrics([dict(expected="spam", predicted="clear", seconds=1)])["spam_as_clear"], 1)

    def test_paired_run_and_resume(self):
        def job(t):
            return dict(time=t, info=dict(context_used=True, clipped=False), messages=["test"])
        jobs = {"C001": job(2), "C002": job(1)}
        ask = Mock(side_effect=[dict(CASE, group="группа А"), dict(CASE, group="группа Б"),
                                dict(CASE, label="spam")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            replay.run(jobs, path, ask)
            replay.run(jobs, path, ask)
            self.assertEqual(ask.call_count, 3)
            result = json.loads((path / "history/C001.json").read_text())
            self.assertEqual((result["other_groups"], result["base_label"], result["label"]), (1, "clear", "spam"))
            self.assertEqual(json.loads((path / "history/C002.json").read_text())["other_groups"], 0)

    def test_compare_skips_old_errors_and_incomplete_history(self):
        baseline = DATASET / "baseline_27b.csv"
        rows = [dict(card_id="C077", label="spam", seconds=1),
                dict(card_id="C041", label="unsure", seconds=2),
                dict(card_id="C083", label="error", seconds=3)]

        def report():
            return compare_replay.compare(baseline, None, io.StringIO("\n".join(map(json.dumps, rows))))

        stats = report()
        self.assertEqual((stats["processed"], stats["paired"]), (2, 1))
        self.assertEqual(stats["errors"]["context"], ["C083"])
        self.assertEqual(stats["unflagged"]["qwen_27b"]["spam_clear"], 1)
        self.assertEqual(stats["stages"]["context"]["spam_unsure"], 1)
        self.assertNotIn("history", stats["stages"])
        for row in rows:
            row["history"] = dict(label="spam", seconds=4)
        self.assertEqual(report()["history_changes"], ["C041"])

    def test_retry_before_history(self):
        jobs = {"C001": dict(time=1, info=dict(context_used=True, clipped=False), messages=["test"])}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(RuntimeError):
                replay.run(jobs, path, Mock(side_effect=TimeoutError))
            self.assertFalse((path / "history").exists())
            replay.run(jobs, path, Mock(return_value=CASE))
            self.assertEqual(json.loads((path / "history/C001.json").read_text())["label"], "clear")


if __name__ == "__main__":
    unittest.main()
