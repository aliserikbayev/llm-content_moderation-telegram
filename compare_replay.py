"""Compare three decisions on the same successfully processed cards."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def compare(baseline, out):
    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        base = {r["card_id"]: r for r in csv.DictReader(stream)}
    modes = ("context", "history")
    rows = {}
    for mode in modes:
        rows[mode] = {path.stem: json.loads(path.read_text(encoding="utf-8"))
                      for path in (out / mode).glob("*.json")}
    valid = {"clear", "spam", "illegal", "unsure"}
    available = [key for key in base if rows["context"].get(key, {}).get("label") in valid]
    stages = ["qwen_27b", "context"]
    if available and all(rows["history"].get(key, {}).get("label") in valid for key in available):
        stages.append("history")
    common = [key for key in available if base[key]["qwen_27b"] in valid]
    report = dict(total=len(base), processed=len(available), paired=len(common),
                  history_done=len(rows["history"]), stages={})
    for stage in stages:
        def prediction(k):
            return base[k][stage] if stage == "qwen_27b" else rows[stage][k]["label"]
        pairs = Counter((base[k]["preliminary_label"], prediction(k)) for k in common)
        report["stages"][stage] = dict(
            spam=sum(n for (a, b), n in pairs.items() if a == "spam"),
            spam_clear=pairs["spam", "clear"], spam_spam=pairs["spam", "spam"],
            spam_unsure=pairs["spam", "unsure"], spam_illegal=pairs["spam", "illegal"],
            clear=sum(n for (a, b), n in pairs.items() if a == "clear"),
            clear_clear=pairs["clear", "clear"], clear_spam=pairs["clear", "spam"],
            clear_illegal=pairs["clear", "illegal"],
            unsure=sum(n for (a, b), n in pairs.items() if b == "unsure"),
            agreement=sum(n for (a, b), n in pairs.items() if a == b))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--out", type=Path, default=Path("replay-results"))
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.out), indent=2))
