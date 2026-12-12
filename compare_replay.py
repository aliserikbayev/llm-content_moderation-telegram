"""Compare previous Qwen 27B, context and history on the same successful cards."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

VALID = ("clear", "spam", "illegal", "unsure")


def decisions(base, rows, keys, stage):
    def prediction(key):
        return base[key][stage] if stage == "qwen_27b" else rows[stage][key]["label"]

    def elapsed(key):
        return base[key]["seconds_27b"] if stage == "qwen_27b" else rows[stage][key]["seconds"]

    pairs = Counter((base[key]["preliminary_label"], prediction(key)) for key in keys)
    return dict(
        paired=len(keys),
        spam=sum(n for (a, b), n in pairs.items() if a == "spam"),
        spam_clear=pairs["spam", "clear"], spam_spam=pairs["spam", "spam"],
        spam_unsure=pairs["spam", "unsure"], spam_illegal=pairs["spam", "illegal"],
        clear=sum(n for (a, b), n in pairs.items() if a == "clear"),
        clear_clear=pairs["clear", "clear"], clear_spam=pairs["clear", "spam"],
        clear_illegal=pairs["clear", "illegal"],
        unsure=sum(n for (a, b), n in pairs.items() if b == "unsure"),
        matches=sum(n for (a, b), n in pairs.items() if a == b),
        median_seconds=round(median(float(elapsed(k)) for k in keys), 2) if keys else None)


def compare(baseline, out, stream=None):
    with baseline.open(encoding="utf-8-sig", newline="") as source:
        base = {r["card_id"]: r for r in csv.DictReader(source)}
    if stream is None:
        rows = {mode: {p.stem: json.loads(p.read_text(encoding="utf-8"))
                       for p in (out / mode).glob("*.json")} for mode in ("context", "history")}
    else:
        context = {r["card_id"]: r for r in map(json.loads, stream)}
        rows = {"context": context, "history": {k: r["history"] for k, r in context.items() if "history" in r}}
    if (set(rows["context"]) | set(rows["history"])) - set(base):
        raise ValueError("Unexpected card IDs in replay")
    available = [k for k in base if rows["context"].get(k, {}).get("label") in VALID]
    stages = ["qwen_27b", "context"]
    if available and all(rows["history"].get(k, {}).get("label") in VALID for k in available):
        stages.append("history")
    common = [k for k in available if base[k]["qwen_27b"] in VALID]
    unflagged = [k for k in common if base[k]["flagged_for_review"] == "False"]
    errors = {stage: [k for k, r in items.items() if r["label"] not in VALID]
              for stage, items in rows.items()}
    errors["qwen_27b"] = [k for k in base if base[k]["qwen_27b"] not in VALID]
    return dict(total=len(base), processed=len(available), paired=len(common), errors=errors,
                history_done=len(rows["history"]), complete=len(available) == len(base) and "history" in stages,
                stages={s: decisions(base, rows, common, s) for s in stages},
                unflagged={s: decisions(base, rows, unflagged, s) for s in stages},
                history_changes=[k for k in common if "history" in stages
                                 and rows["context"][k]["label"] != rows["history"][k]["label"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--out", type=Path, default=Path("replay-results"))
    parser.add_argument("--jsonl", type=argparse.FileType("r", encoding="utf-8"), help="qwen-eval results or -")
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.out, args.jsonl), indent=2))
