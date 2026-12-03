"""Replay saved moderation cards with the same classifier as the desktop workflow."""
import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from PIL import Image


LABELS = ("clear", "spam", "illegal", "unsure")
FIELDS = ("card_id", "expected", "predicted", "needs_review", "seconds", "confidence", "reason")


def load_cards(dataset):
    with (dataset / "labels.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    cards = {}
    skipped = 0
    seen = set()
    for row in rows:
        card_id = row["card_id"]
        if not card_id or card_id in seen:
            raise ValueError(f"Отсутствующий или повторный card_id: {card_id}")
        seen.add(card_id)
        if row["example_in_current_prompt"] not in ("0", "1") or row["needs_review"] not in ("0", "1"):
            raise ValueError(f"{card_id}: неверный флаг в labels.csv")
        if row["example_in_current_prompt"] == "1":
            skipped += 1
            continue
        if row["label"] not in LABELS:
            raise ValueError(f"{card_id}: неизвестная метка {row['label']}")
        files = [Path(name) for name in row["files"].split("|")]
        for path in files:
            if path.is_absolute() or ".." in path.parts or not (dataset / path).is_file():
                raise ValueError(f"{card_id}: неверный путь к кадру {path}")
        cards[card_id] = (row, [dataset / path for path in files])
    if not cards:
        raise ValueError("Нет карточек для eval")
    return cards, skipped


def card_png(files):
    if len(files) == 1:
        return files[0].read_bytes()
    frames = []
    for path in files:
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    canvas = Image.new("RGB", (max(f.width for f in frames), sum(f.height for f in frames)), "#0e1621")
    y = 0
    for frame in frames:
        canvas.paste(frame, (0, y))
        y += frame.height
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def metrics(rows):
    pairs = Counter((r["expected"], r["predicted"]) for r in rows)
    timed = [float(r["seconds"]) for r in rows]
    errors = sum(r["predicted"] == "error" for r in rows)
    scored = len(rows) - errors
    matches = sum(pairs[label, label] for label in LABELS)
    return {
        "processed": len(rows), "scored": scored, "errors": errors, "matches": matches,
        "agreement": matches / scored if scored else None,
        "clear_as_spam": pairs["clear", "spam"], "clear_as_illegal": pairs["clear", "illegal"],
        "predicted_unsure": sum(r["predicted"] == "unsure" for r in rows),
        "mean_seconds": round(mean(timed), 3) if timed else None,
        "median_seconds": round(median(timed), 3) if timed else None,
        "confusion": {e: {p: pairs[e, p] for p in (*LABELS, "error")} for e in LABELS},
    }


def save_progress(directory, results, cards, identity, skipped):
    ordered = [results[c] for c in cards if c in results]
    with (directory / "predictions.tmp").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    os.replace(directory / "predictions.tmp", directory / "predictions.csv")
    summary = dict(identity, eligible=len(cards), excluded_prompt_examples=skipped,
                   complete=len(ordered) == len(cards) and all(r["predicted"] != "error" for r in ordered),
                   overall=metrics(ordered),
                   unflagged=metrics([r for r in ordered if r["needs_review"] == "0"]),
                   needs_review=metrics([r for r in ordered if r["needs_review"] == "1"]))
    temporary = directory / "summary.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, directory / "summary.json")
    return summary


def run_evaluation(argv, default_dataset, classify, client, model, base_url, classifier_source):
    import fcntl

    parser = argparse.ArgumentParser(prog="main.py eval", description=__doc__)
    parser.add_argument("--dataset", type=Path, default=default_dataset, help="Каталог с labels.csv")
    parser.add_argument("--resume", type=Path, help="Продолжить сохранённый прогон, повторив ошибки")
    args = parser.parse_args(argv)
    cards, skipped = load_cards(args.dataset)
    fingerprint = hashlib.sha256()
    for path in (classifier_source, Path(__file__), args.dataset / "labels.csv"):
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    for _, files in cards.values():
        for path in files:
            fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    identity = dict(model=model, base_url=base_url, fingerprint=fingerprint.hexdigest())
    if args.resume:
        directory = args.resume
        if not (directory / "summary.json").is_file():
            parser.error("Для --resume укажи каталог предыдущего прогона с summary.json")
    else:
        root = Path.cwd() / "eval-results"
        root.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Этот прогон уже выполняется.\n")
        results = {}
        if args.resume:
            old = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            if any(old.get(k) != v for k, v in identity.items()):
                parser.error("Модель, код или набор изменились. Начни новый прогон без --resume.")
            with (directory / "predictions.csv").open(encoding="utf-8-sig", newline="") as source:
                results = {r["card_id"]: r for r in csv.DictReader(source)}
        summary = save_progress(directory, results, cards, identity, skipped)
        print(f"Eval: {len(cards)} карточек, исключено примеров: {skipped}. Отчёт: {directory}", flush=True)
        pending = [c for c in cards if c not in results or results[c]["predicted"] == "error"]
        if pending:
            try:
                client.with_options(max_retries=0, timeout=8).models.list()
            except Exception as exc:
                parser.exit(1, f"Нет доступа к моделям на {base_url}: {exc}\n")
        try:
            for card_id in pending:
                row, files = cards[card_id]
                start = time.monotonic()
                try:
                    response = classify(card_png(files))
                except (OSError, ValueError) as exc:
                    response = {"label": "error", "reason": str(exc)}
                predicted = response["label"]
                elapsed = time.monotonic() - start
                results[card_id] = dict(card_id=card_id, expected=row["label"], predicted=predicted,
                                        needs_review=row["needs_review"], seconds=round(elapsed, 3),
                                        confidence=response.get("confidence"), reason=response.get("reason", ""))
                summary = save_progress(directory, results, cards, identity, skipped)
                print(f"{len(results)}/{len(cards)} {card_id} {row['label']} → {predicted} ({elapsed:.1f} с)", flush=True)
        except KeyboardInterrupt:
            parser.exit(130, f"Прогресс сохранён. Для продолжения: python main.py eval --resume {directory}\n")
        for key in ("overall", "unflagged", "needs_review"):
            group = summary[key]
            print(f"{key}: совпадений {group['matches']}/{group['scored']}, ошибок {group['errors']}, "
                  f"clear → spam {group['clear_as_spam']}, clear → illegal {group['clear_as_illegal']}, "
                  f"unsure {group['predicted_unsure']}, медиана {group['median_seconds']} с")
        if not summary["complete"]:
            parser.exit(1, f"Есть пропуски или ошибки. Повторить: python main.py eval --resume {directory}\n")
