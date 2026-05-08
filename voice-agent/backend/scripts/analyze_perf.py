"""
Voice agent turn-level performance analyzer.

Parses backend.log and prints a table of per-turn latencies so you can see
exactly where time is going. Reads structlog key=value lines.

Usage:
    python scripts/analyze_perf.py              # show last 10 turns
    python scripts/analyze_perf.py --last 20    # show last 20 turns
    python scripts/analyze_perf.py --log path/to/backend.log

Each row shows the budget for one turn:

    stt_ms     — Sarvam STT round-trip
    kb_ms      — KB retrieval (embedding + vector search + BM25)
    llm_ttft   — LLM time-to-first-token (Groq direct)
    tts_first  — TTS synth time for the first audio chunk
    pipe_first — pipeline_timing.tts_first_audio_ms (LLM-to-TTS handoff)
    e2e_ms     — speech_end to last audio chunk sent
    words      — assistant response word count

Anything noticeably out of pattern (e.g. one stage 3-5x normal) is the
bottleneck for that turn. Compare across turns to spot patterns vs noise.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

# Structlog default format:
#   2026-05-07T11:43:42.488680Z [info     ] kb_retrieval_done    [app.core.kb_retriever] key1=val1 key2=val2
_LINE_RE = re.compile(
    r"^(?P<ts>\S+)\s+\[\w+\s*\]\s+(?P<event>\S+)\s+\[(?P<module>[^\]]+)\]\s*(?P<rest>.*)$"
)
# Structlog renders values as repr() so floats look like np.float64(...) or plain floats.
# This regex pulls key=<anything-up-to-next-key-or-EOL>.
_KV_RE = re.compile(r"(\w+)=([^\s][^=]*?)(?=\s+\w+=|\s*$)")
_NUM_RE = re.compile(r"-?\d+\.?\d*")


def _parse_value(raw: str) -> float | str | None:
    """Best-effort parse of a structlog value string into a number or stripped str."""
    raw = raw.strip()
    # Handle np.float64(0.343) → 0.343
    if raw.startswith("np.float64(") and raw.endswith(")"):
        raw = raw[len("np.float64("):-1]
    m = _NUM_RE.match(raw)
    if m and m.end() == len(raw):
        try:
            return float(raw)
        except ValueError:
            return raw
    return raw


def parse_events(log_path: Path) -> list[dict]:
    """Parse all known events from the log. Returns list of {ts, event, **kvs}."""
    events: list[dict] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LINE_RE.match(line.rstrip())
            if not m:
                continue
            event = m.group("event")
            kvs = {k: _parse_value(v) for k, v in _KV_RE.findall(m.group("rest"))}
            kvs["_ts"] = m.group("ts")
            kvs["_event"] = event
            events.append(kvs)
    return events


def group_into_turns(events: list[dict]) -> list[dict]:
    """
    Group events into turns chronologically. A turn is bounded by
    `turn_complete`; we accumulate the most recent contributing events
    (across modules, regardless of session_id presence) and snapshot them
    when `turn_complete` fires.

    Some events (kb_retrieval_done, llm_first_token, tts_api_success) do
    not include session_id in their log fields, so we cannot key by it.
    Chronological accumulation works correctly for single-user testing,
    which is the intended use case for this analyzer.
    """
    turns: list[dict] = []
    pending: dict = {}

    for ev in events:
        name = ev["_event"]

        if name == "stt_api_success":
            pending["stt_ms"] = ev.get("latency_ms")
        elif name == "kb_retrieval_done":
            pending["kb_ms"] = ev.get("latency_ms")
        elif name == "llm_first_token":
            pending["llm_ttft"] = ev.get("ttft_ms")
        elif name == "tts_api_success":
            # TTS fires once per chunk — capture only the first per turn.
            pending.setdefault("tts_first", ev.get("latency_ms"))
        elif name == "pipeline_timing":
            pending["pipe_first"] = ev.get("tts_first_audio_ms")
        elif name == "turn_complete":
            row = dict(pending)
            row["e2e_ms"] = ev.get("e2e_ms")
            row["words"] = ev.get("response_word_count")
            row["stt_ms"] = row.get("stt_ms") or ev.get("stt_ms")
            row["ts"] = ev["_ts"]
            sid = ev.get("session_id") or ""
            row["session_id"] = sid[:8] if sid else "—"
            turns.append(row)
            # Clear contributors for next turn — don't bleed across turns.
            pending = {}

    return turns


def _fmt(v: float | str | None, width: int = 8) -> str:
    if v is None:
        return "—".rjust(width)
    if isinstance(v, float):
        return f"{int(round(v))}".rjust(width)
    return str(v).rjust(width)


def print_table(turns: Iterable[dict], n: int) -> None:
    rows = list(turns)[-n:]
    if not rows:
        print("No completed turns found in log.")
        return

    headers = ["#", "session", "stt_ms", "kb_ms", "llm_ttft", "tts_first", "pipe_first", "e2e_ms", "words"]
    widths = [3, 9, 8, 8, 9, 10, 11, 8, 6]

    def line(cells: list[str]) -> str:
        return " | ".join(c.rjust(w) for c, w in zip(cells, widths))

    print(line(headers))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    for i, row in enumerate(rows, start=1):
        cells = [
            str(i),
            row.get("session_id", "—"),
            _fmt(row.get("stt_ms")),
            _fmt(row.get("kb_ms")),
            _fmt(row.get("llm_ttft")),
            _fmt(row.get("tts_first")),
            _fmt(row.get("pipe_first")),
            _fmt(row.get("e2e_ms")),
            _fmt(row.get("words"), 6),
        ]
        # Don't right-pad already-padded cells; just join.
        print(" | ".join(c.rjust(w) for c, w in zip(cells, widths)))

    # Quick aggregate at the bottom.
    def avg(key: str) -> float | None:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else None

    print()
    print(f"Turns analysed: {len(rows)}")
    for k in ("stt_ms", "kb_ms", "llm_ttft", "tts_first", "pipe_first", "e2e_ms"):
        a = avg(k)
        if a is not None:
            print(f"  avg {k}: {a:.0f}ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-turn voice latency analyzer.")
    ap.add_argument("--log", type=Path, default=Path("logs/backend.log"))
    ap.add_argument("--last", type=int, default=10, help="Show last N turns")
    args = ap.parse_args()

    if not args.log.exists():
        raise SystemExit(f"Log not found: {args.log}")

    events = parse_events(args.log)
    turns = group_into_turns(events)
    print_table(turns, args.last)


if __name__ == "__main__":
    main()
