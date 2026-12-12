"""Passive Field Bot observation. Only pre-vote crops enter the inference queue."""
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from collections import Counter
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import cv2

from moderation import with_history
from repeats import WINDOW
from bubble import BACKGROUND, LAYOUTS, Report, decode, encode, matches, read_report, template

VOTES = ("spam", "unsure", "illegal", "clear")
DB_NAME = "observations.sqlite3"


def state_dir():
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    path = root / "telegram-moderation"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


@contextmanager
def one_observer(path):
    with (path / "observe.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Уже работает другой режим модерации.")
        yield


def connect(path):
    db = sqlite3.connect(path / DB_NAME, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS cards (
        id INTEGER PRIMARY KEY, captured_at REAL NOT NULL,
        message BLOB NOT NULL, title BLOB, clipped INTEGER NOT NULL,
        vote TEXT, voted_at REAL, prediction TEXT, model TEXT, predicted_at REAL,
        error TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS cards_by_capture ON cards(captured_at)")
    return db


def identity(report):
    if not report.message:
        return None
    return (hashlib.sha256(report.message).digest(),
            hashlib.sha256(report.title or b"").digest())


@lru_cache(maxsize=2)
def vote_templates(layout):
    sheet = cv2.imread(str(Path(__file__).with_name("ui_templates") / f"{layout}_vote.png"))
    if sheet is None:
        raise RuntimeError(f"Нет шаблона квитанции {layout}")
    width = 47 if layout == "regular" else 42
    prefix = cv2.cvtColor(sheet[:15, :width], cv2.COLOR_BGR2GRAY)
    icons = [sheet[:, width+i*15:width+(i+1)*15] for i in range(4)]
    return prefix, icons, sheet[:, width+60:]


def pending_buttons(image):
    bottom = image[-130:]
    for layout in LAYOUTS:
        _, icons, clear = vote_templates(layout)
        _, score, _, (_, y) = cv2.minMaxLoc(cv2.matchTemplate(bottom, clear, cv2.TM_CCOEFF_NORMED))
        if score <= .94 or y < 20:
            continue
        row = bottom[max(0, y-40):y]
        if all(cv2.matchTemplate(row, icon, cv2.TM_CCOEFF_NORMED).max() > .94 for icon in icons[:3]):
            return True
    return False


def receipts(image):
    """Bind a vote only to the immediately preceding report in the same frame."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = set()
    for layout in LAYOUTS:
        prefix, icons, _ = vote_templates(layout)
        for y, score, x in matches(gray, prefix):
            if score < .94 or y < 20:
                continue
            left = x + prefix.shape[1] - 1
            roi = image[y-4:y+22, left:left+25]
            if roi.shape[:2] != (26, 25):
                continue
            scores = [cv2.matchTemplate(roi, icon, cv2.TM_CCOEFF_NORMED).max() for icon in icons]
            best = max(scores)
            if best < .90 or sum(s > best - .05 for s in scores) != 1:
                continue
            # Find the bubble directly above the receipt, skipping only chat background.
            column = (image[:y, x] == BACKGROUND).all(axis=1)
            gaps = column.nonzero()[0]
            if not len(gaps):
                continue
            end = int(gaps[-1])
            occupied = (~column[:end]).nonzero()[0]
            if not len(occupied):
                continue
            bottom = int(occupied[-1]) + 1
            if y - bottom > 22:
                continue
            prev_gaps = column[:bottom].nonzero()[0]
            top = int(prev_gaps[-1])+1 if len(prev_gaps) else 0
            if not matches(gray[top:bottom], template(layout, "report")):
                continue
            report = read_report(encode(image[:bottom]))
            key = identity(report)
            if key:
                found.add((key, VOTES[scores.index(best)]))
    return found


class Capture:
    def __init__(self, db):
        self.db = db
        self.reset()

    def reset(self):
        self.current = self.card_id = None
        self.prior_receipts = set()

    def frame(self, png):
        image = decode(png)
        votes = receipts(image)
        if self.current is not None:
            new_votes = [v for key, v in votes - self.prior_receipts if key == self.current]
            if len(new_votes) == 1:
                with self.db:
                    self.db.execute("UPDATE cards SET vote=?, voted_at=? WHERE id=? AND vote IS NULL",
                                    (new_votes[0], time.time(), self.card_id))
        if not pending_buttons(image):
            # Keep waiting for the acknowledgement if the buttons vanished first.
            self.prior_receipts |= votes
            return
        report = read_report(png)
        key = identity(report)
        # The latest report may already be historical while buttons are updating.
        if key is None or any(old == key for old, _ in votes):
            return
        if key == self.current:
            self.prior_receipts |= votes
            return
        with self.db:
            self.card_id = self.db.execute(
                "INSERT INTO cards(captured_at,message,title,clipped) VALUES(?,?,?,?)",
                (time.time(), report.message, report.title, report.clipped)).lastrowid
        self.current, self.prior_receipts = key, votes


def prior_predictions(db, row, model):
    query = """SELECT prediction FROM cards WHERE id < ? AND captured_at >= ?
               AND captured_at < ? AND model = ? AND prediction IS NOT NULL"""
    now = row["captured_at"]
    for (prediction,) in db.execute(query, (row["id"], now - WINDOW, now, model)):
        yield json.loads(prediction)


def process_one(db, predict, model, review=None):
    row = db.execute("""SELECT id,message,title,clipped,captured_at FROM cards
                        WHERE prediction IS NULL AND error IS NULL ORDER BY id LIMIT 1""").fetchone()
    if row is None:
        return False
    rep = Report(message=row["message"], title=row["title"], clipped=bool(row["clipped"]), status="ok")
    # No human label, receipt, or later screenshot enters predict().
    from openai import BadRequestError, UnprocessableEntityError
    try:
        result = predict(rep)
        if review is not None:
            result = with_history(result, prior_predictions(db, row, model), review)
        if result["label"] not in VOTES:
            raise ValueError("Недопустимый ответ модели")
    except (ValueError, TypeError, KeyError, IndexError, BadRequestError, UnprocessableEntityError) as exc:
        with db:
            db.execute("UPDATE cards SET error=? WHERE id=?", (str(exc)[:250], row["id"]))
    else:
        with db:
            db.execute("UPDATE cards SET prediction=?,model=?,predicted_at=? WHERE id=?",
                       (json.dumps(result, ensure_ascii=False), model, time.time(), row["id"]))
    return True


def process_queue(path, app, stop, once=False):
    from openai import APIConnectionError, APIStatusError
    db = connect(path)
    verified = False
    try:
        while not stop.is_set():
            try:
                if not db.execute("SELECT 1 FROM cards WHERE prediction IS NULL AND error IS NULL LIMIT 1").fetchone():
                    if once:
                        return
                    stop.wait(1)
                    continue
                if not verified:
                    ids = {record.id for record in app.client.models.list().data}
                    if app.MODEL not in ids:
                        msg = f"Endpoint не содержит настроенную модель {app.MODEL}"
                        if once:
                            raise RuntimeError(msg)
                        print(msg, flush=True)
                        stop.wait(30)
                        continue
                    verified = True
                review = app.ask_json if os.getenv("QWEN_HISTORY", "1") != "0" else None
                process_one(db, app.classify_report, app.MODEL, review)
            except (APIConnectionError, APIStatusError, OSError) as exc:
                if once:
                    raise
                verified = False
                print(f"Запрос к Qwen не прошёл ({type(exc).__name__}). Карточка в очереди.", flush=True)
                stop.wait(30)
    finally:
        db.close()


def run(app, mode):
    path = state_dir()
    db = connect(path)
    try:
        if mode == "observe-stats":
            all_rows, votes, predictions, errors = db.execute(
                "SELECT count(*),count(vote),count(prediction),count(error) FROM cards").fetchone()
            print(f"Карточек {all_rows}, голосов {votes}, прогнозов {predictions}, ошибок {errors}.")
            pairs = db.execute("SELECT prediction,vote FROM cards WHERE prediction IS NOT NULL AND vote IS NOT NULL")
            counts = Counter((json.loads(p)["label"], v) for p, v in pairs)
            print(f"Совпадений {sum(n for (p,v), n in counts.items() if p == v)} из {sum(counts.values())} пар.")
            for (pred, vote), n in sorted(counts.items()):
                print(f"{pred} → {vote}: {n}")
            return
        stop = threading.Event()
        with one_observer(path):
            if mode == "observe-drain":
                process_queue(path, app, stop, once=True)
                return
            if app.get_active_window_name() in ("Unknown", ""):
                raise SystemExit("Нет доступа к активному окну. Запусти наблюдение из графической сессии Telegram.")
            watcher = Capture(db)
            worker = threading.Thread(target=process_queue,
                                      args=(path, app, stop), daemon=True)
            worker.start()
            print("Наблюдение. Голосуй в Telegram как обычно. Остановка: Ctrl+C.", flush=True)
            with tempfile.TemporaryDirectory(prefix="qwen-observe-") as temp:
                capture_path = Path(temp) / "screen.png"
                try:
                    while worker.is_alive():
                        if Path("STOP").exists() or app.FOCUS_NEEDLE.lower() not in app.get_active_window_name().lower():
                            watcher.reset()
                        else:
                            png = app.grab(capture_path)
                            if app.active_window_ok():
                                watcher.frame(png)
                            else:
                                watcher.reset()
                        time.sleep(.4)
                    raise RuntimeError("Обработчик прогнозов завершился.")
                except KeyboardInterrupt:
                    pass
                finally:
                    stop.set()
    finally:
        db.close()
