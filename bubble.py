"""Locate the current Field Bot report on the two recorded Telegram Desktop layouts."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


TEMPLATE_DIR = Path(__file__).resolve().parent / "ui_templates"
LAYOUTS = {"regular": (28, 58, 14), "compact": (24, 50, 12)}
BACKGROUND = (33, 22, 14)  # BGR, Telegram's recorded dark theme
BUTTONS = ((132, 107, 43), (49, 117, 55), (54, 66, 145))


@dataclass
class Report:
    message: bytes | None = None
    title: bytes | None = None
    clipped: bool = False
    status: str = "missing_report"
    # Positions are relative to the supplied frame. They also make crop checks reproducible.
    bounds: tuple | None = None
    layout: str | None = None


@lru_cache(maxsize=None)
def template(layout, name):
    path = TEMPLATE_DIR / f"{layout}_{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def decode(png):
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid screenshot")
    return image


def encode(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode screenshot crop")
    return data.tobytes()


def matches(gray, pattern):
    if any(a < b for a, b in zip(gray.shape, pattern.shape)):
        return []
    scores = cv2.matchTemplate(gray, pattern, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(scores >= 0.88)
    return [(int(y), float(scores[y, x]), int(x)) for y, x in zip(ys, xs)]


def near(gray, pattern, x, y, radius=2):
    h, w = pattern.shape
    roi = gray[max(0, y-radius):y+h+radius, max(0, x-radius):x+w+radius]
    return bool(matches(roi, pattern))


def background_rows(image, x):
    strip = image[:, x:x+20]
    return np.all(strip == BACKGROUND, axis=(1, 2))


def occupied_bounds(gaps, end):
    # Walk to the nearest occupied row, then up through that single bubble.
    occupied = np.flatnonzero(~gaps[:end])
    if not len(occupied):
        return None
    bottom = int(occupied[-1]) + 1
    before = np.flatnonzero(gaps[:bottom])
    return (int(before[-1])+1 if len(before) else 0, bottom)


def is_button(image, x, top, bottom):
    column = image[top:bottom, x]
    return any(np.mean(np.all(column == color, axis=1)) > 0.40 for color in BUTTONS)


def right_edge(image, x, top, bottom):
    # Ignore detached UI at the right (scrollbar, scroll-to-bottom button).
    scan_start = 2 if top == 0 and bottom > 3 else top
    bg_columns = np.all(image[scan_start:bottom, x+14:] == BACKGROUND, axis=(0, 2))
    stop = np.flatnonzero(bg_columns)
    return min(image.shape[1], x+14+int(stop[0])+1) if len(stop) else image.shape[1]


def body_start(image, header_y, line_height, left, right, bottom):
    # Forwarded names can wrap. This is the sender label's foreground colour in
    # both recorded layouts. Ordinary text and message links have different colours.
    start = header_y + line_height
    while start + line_height < bottom:
        line = image[start+1:start+line_height-2, left:right]
        if np.count_nonzero(np.all(line == (250, 186, 113), axis=2)) < 3:
            break
        start += line_height
    return start


def message_png(image):
    if image.shape[0] < 60:
        # A single text line otherwise occupies very few visual tokens.
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        image = cv2.copyMakeBorder(image, 10, 10, 6, 6, cv2.BORDER_CONSTANT, value=BACKGROUND)
    return encode(image)


def read_report(png):
    image = decode(png)
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    anchors = [(y, score, x, layout) for layout in LAYOUTS
               for y, score, x in matches(gray, template(layout, "report"))]
    if not anchors:
        return Report()
    y, _, x, layout = max(anchors)
    chat_dy, title_dy, line_height = LAYOUTS[layout]
    if not near(gray, template(layout, "chat"), x, y+chat_dy):
        return Report()
    gaps = background_rows(image, x)
    separators = np.flatnonzero(gaps[max(0, y-18):y])
    missing = Report(status="missing_message", layout=layout)
    if not len(separators):
        return missing
    start_of_report = max(0, y-18) + int(separators[-1])
    bounds = occupied_bounds(gaps, start_of_report)
    if not bounds:
        return missing
    top, bottom = bounds
    if start_of_report-bottom > 10:
        return missing
    while is_button(image, x, top, bounds[1]):
        bounds = occupied_bounds(gaps, top)
        if not bounds or top-bounds[1] > 4:
            break
        top = bounds[0]
    left = max(0, x-11)
    prefix = template(layout, "forward")
    forwards = matches(gray[top:bottom, max(x-5, 0):x+prefix.shape[1]+5], prefix)
    clipped = not forwards
    if clipped and top > 2:
        # In uncropped desktop captures, a top toolbar can precede the visible fragment.
        # Only accept a fragment that meets the top of the chat viewport.
        return missing
    right = right_edge(image, x, top, bottom)
    if forwards:
        top = body_start(image, top+max(forwards)[0], line_height, left, right, bottom)
        if top >= bottom:
            return missing
    title_y = y + title_dy
    title = None
    if near(gray, template(layout, "title"), x-1, title_y) and title_y+line_height <= h:
        title_right = right_edge(image, x, title_y, title_y+line_height)
        title = encode(image[title_y:title_y+line_height, left:title_right])
    return Report(message_png(image[top:bottom, left:right]), title, clipped,
                  "ok", (left, top, right, bottom), layout)


def earlier_fragment(png, layout):
    """A manifest-linked earlier view may start at the forward header and end mid-message."""
    image = decode(png)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    prefix = template(layout, "forward")[2:]  # first padding row may be clipped
    headers = matches(gray[:25], prefix)
    if len(headers) != 1 or matches(gray, template(layout, "report")):
        return None
    y, _, x = headers[0]
    gaps = background_rows(image, x)
    if np.any(gaps[y:]):
        return None
    left = max(0, x-10)
    right = right_edge(image, x, y, len(image))
    top = body_start(image, y-2, LAYOUTS[layout][-1], left, right, len(image))
    if top < len(image):
        return message_png(image[top:, left:right])
    return None
