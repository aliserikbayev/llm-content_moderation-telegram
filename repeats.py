"""Search only preceding observations within a 24-hour window."""
import csv
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher

from moderation import compact

WINDOW = 86400
GREETING = re.compile(
    r"(?:(?:всем|всех|друзья|ребята|привет|здравствуйте|доброеутро|добрыйдень|добрыйвечер|"
    r"какдела|добройночи|спокойнойночи|спасибо|hello|hi|everyone|friends|goodmorning|"
    r"goodnight|howareyou|大家好|你好|早上好|晚上好|谢谢))+"
)


def normalize(value):
    return "".join(c for c in compact(value) if c.isalnum())


def candidate(text):
    key = normalize(text)
    # Short CJK ads contain more information per character than Latin phrases.
    minimum = 9 if len(re.findall(r"[一-鿿]", key)) >= 8 else 18
    if len(key) < minimum or len(set(key)) < 5 or key.isdigit() or GREETING.fullmatch(key):
        return ""
    return key[:500]


def similar(a, b):
    if a == b:
        return True
    if 2 * min(len(a), len(b)) < .88 * (len(a) + len(b)):
        return False
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return matcher.quick_ratio() >= .88 and matcher.ratio() >= .88


def count_groups(current, previous):
    text = candidate(current.get("text", ""))
    group = normalize(current.get("group", ""))
    if not text or not group or current.get("clipped"):
        return 0
    seen = {group}
    for old in previous:
        other = normalize(old.get("group", ""))
        if not other or other in seen or old.get("clipped"):
            continue
        key = candidate(old.get("text", ""))
        if key and similar(text, key):
            seen.add(other)
    return len(seen) - 1


def capture_times(source, ids):
    """Use the last required screenshot, never the card number or the label."""
    times = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["card_id"]
            if key not in ids or row["status"] not in ("primary", "additional_view"):
                continue
            stamp = re.search(r"(\d{8}_\d{6})[.]png$", row["filename"])
            if not stamp:
                raise ValueError(f"No capture time for {key}")
            dt = datetime.strptime(stamp[1], "%Y%m%d_%H%M%S")
            times[key] = max(times.get(key, 0), dt.replace(tzinfo=timezone.utc).timestamp())
    if set(times) != set(ids):
        raise ValueError(f"Missing capture times: {sorted(set(ids) - set(times))}")
    return times


def earlier(rows, times, key):
    return (row for k, row in rows.items() if 0 < times[key] - times[k] <= WINDOW)
