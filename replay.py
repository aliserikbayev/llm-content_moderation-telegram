"""Export blind requests or run them on a loopback llama.cpp server using only the stdlib."""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from moderation import FIELDS, output_format, validate, with_history
from repeats import capture_times, earlier


def export(dataset, target):
    from bubble import read_report
    from evaluation import load_cards
    from main import prepare_report, visual_messages
    cards, _ = load_cards(dataset)
    times = capture_times(dataset / "sources.csv", cards)
    jobs = {}
    for key in sorted(cards, key=times.get):
        _, paths = cards[key]
        report = read_report(paths[-1].read_bytes())
        info, frames = prepare_report(report, [p.read_bytes() for p in paths[:-1]])
        messages = visual_messages(frames, report.clipped, report.title) if frames else []
        jobs[key] = dict(time=times[key], info=info, messages=messages)
    with target.open("x", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False)
    print(f"Exported {len(jobs)} cards")


def model_api(port, model):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/v1/"
    with opener.open(url + "models", timeout=10) as response:
        if model not in {entry["id"] for entry in json.load(response)["data"]}:
            raise ValueError("Unexpected model")

    def ask(messages, max_tokens, **options):
        payload = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=0,
                       chat_template_kwargs={"enable_thinking": False}, **options)
        request = urllib.request.Request(url + "chat/completions", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        with opener.open(request, timeout=900) as response:
            choice = json.load(response)["choices"][0]
        if choice["finish_reason"] == "length":
            raise ValueError("Truncated answer")
        return json.loads(choice["message"]["content"])
    return ask


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run(jobs, directory, ask):
    """Finish the baseline first. Only repeat candidates incur a second request."""
    times = {key: j["time"] for key, j in jobs.items()}
    rows = {}
    for mode in ("context", "history"):
        folder = directory / mode
        folder.mkdir(parents=True, exist_ok=True)
        failures = 0
        for key in sorted(jobs, key=times.get):
            if not key.isalnum():
                raise ValueError("Invalid card ID")
            path = folder / (key + ".json")
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["label"] != "error":
                    if mode == "context":
                        rows[key] = data
                    continue
            job = jobs[key]
            start = time.monotonic()
            try:
                if mode == "context":
                    data = job["info"].copy()
                    if job["messages"]:
                        raw = ask(job["messages"], 640, response_format=output_format(FIELDS))
                        data.update(validate(raw, data["context_used"]))
                else:
                    data = with_history(rows[key], earlier(rows, times, key), ask)
            except (KeyError, IndexError, ValueError, TypeError, OSError) as exc:
                failures += 1
                data = dict(label="error", reason=str(exc)[:250])
            elapsed = time.monotonic() - start
            data.update(card_id=key, seconds=round(elapsed + (rows[key]["seconds"] if mode == "history" else 0), 3))
            save(path, data)
            if mode == "context":
                rows[key] = data
            print(mode, key, data["label"], data["seconds"], flush=True)
            if failures >= 5:
                raise RuntimeError("Five failures, check server before resuming")
        if failures:
            raise RuntimeError(f"{failures} errors in {mode}. Resume to retry before continuing.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--export", type=Path, metavar="DATASET")
    parser.add_argument("--out", type=Path, default=Path("replay-results"))
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--port", default=18274, type=int)
    args = parser.parse_args()
    if args.export:
        return export(args.export, args.jobs)
    raw = args.jobs.read_bytes()
    fingerprint = hashlib.sha256(raw)
    for name in ("moderation.py", "repeats.py", "replay.py"):
        fingerprint.update(Path(__file__).with_name(name).read_bytes())
    identity = dict(model=args.model, fingerprint=fingerprint.hexdigest())
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = args.out / "run.json"
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        parser.error("New code, jobs or model. Use a fresh --out directory.")
    save(metadata, identity)
    run(json.loads(raw), args.out, model_api(args.port, args.model))


if __name__ == "__main__":
    main()
