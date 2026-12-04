# -*- coding: utf-8 -*-
"""主对话实时流 dialogue 的时间寻址与检索。

职责：
1. 追加用户 / 主模型可见输出到 memory/dialogue.ndjson；一行一条，带时间戳。
2. 按时间戳、时间范围、关键词或全量取回；主模型通过 read_dialogue 工具调用。
3. 记忆量小时自动全量返回；找不到时返回最近候选，不编造。

dialogue 只存用户与主模型可见输出，不存思考、工具调用、工具结果。
工具调用 / 结果与最终正文归 actions；self / actions 由主意识与潜意识写。
"""

import argparse
import json
import os
import re
import threading
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
MEM_DIR = os.path.join(ROOT, "memory")
DIALOGUE_PATH = os.path.join(MEM_DIR, "dialogue.ndjson")

# 记忆量小，auto/all 可直接全量返回；显式 time / range / search 始终过滤，不受此阈值影响。
SMALL_MEMORY_CHARS = 20000
# 单次工具输出上限，避免把主模型上下文撑爆。
MAX_OUTPUT_CHARS = 12000
DEFAULT_WINDOW_SEC = 300
DEFAULT_LIMIT = 8

_APPEND_LOCK = threading.Lock()


# ---------------------------------------------------------------- 时间
def now_ts():
    """本地时区的 ISO 8601 时间戳，精确到秒。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _parse_ts(value):
    """接受 ISO 8601 / 'YYYY-MM-DD HH:MM[:SS]' / epoch 秒或毫秒。"""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, bool):
        return None
    elif isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:  # 毫秒
            ts /= 1000.0
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            dt = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if dt is None:
                return None
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt


def _format_ts(dt):
    return dt.astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- 写入
def append(role, content, ts=None, path=None):
    """追加一条对话。role 只允许 user / assistant；返回落盘条目。"""
    role = (role or "").strip()
    if role not in ("user", "assistant"):
        raise ValueError("role 只能是 user 或 assistant")
    content = (content or "").strip()
    if not content:
        return None
    dt = _parse_ts(ts) if ts else datetime.now().astimezone()
    if dt is None:
        raise ValueError("无法解析时间戳：%r" % (ts,))
    entry = {"ts": _format_ts(dt), "role": role, "content": content}
    path = path or DIALOGUE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False)
    with _APPEND_LOCK:
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return entry


# ---------------------------------------------------------------- 读取
def _read_entries(path=None):
    path = path or DIALOGUE_PATH
    if not os.path.exists(path):
        return []
    entries = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            ts = obj.get("ts")
            content = obj.get("content")
            if not isinstance(ts, str) or not isinstance(content, str):
                continue
            dt = _parse_ts(ts)
            if dt is None:
                continue
            entries.append({
                "ts": _format_ts(dt),
                "role": str(obj.get("role") or ""),
                "content": content,
            })
    return entries


def _total_chars(entries):
    return sum(len(e.get("content") or "") for e in entries)


def _truncate(entries, max_chars, keep_tail=False):
    """按字符预算截断。

    keep_tail=True：保留最新条目（all / time / range）；否则保留最相关的前几条（search）。
    返回 (entries, truncated)，entries 始终按原顺序。
    """
    entries = list(entries or [])
    if not max_chars or max_chars <= 0:
        return entries, False
    if keep_tail:
        out = []
        used = 0
        for entry in reversed(entries):
            content = entry.get("content") or ""
            remaining = max_chars - used
            if remaining <= 0:
                return list(reversed(out)), True
            if len(content) > remaining:
                if not out:
                    trimmed = dict(entry)
                    trimmed["content"] = "…" + content[-remaining:]
                    out.append(trimmed)
                return list(reversed(out)), True
            out.append(entry)
            used += len(content)
        return list(reversed(out)), False

    out = []
    used = 0
    for entry in entries:
        content = entry.get("content") or ""
        remaining = max_chars - used
        if remaining <= 0:
            return out, True
        if len(content) > remaining:
            trimmed = dict(entry)
            trimmed["content"] = content[:remaining] + "…"
            out.append(trimmed)
            return out, True
        out.append(entry)
        used += len(content)
    return out, False


def _nearest(entries, target_dt, limit):
    scored = []
    for entry in entries:
        dt = _parse_ts(entry.get("ts"))
        if dt is None:
            continue
        scored.append((abs((dt - target_dt).total_seconds()), entry))
    scored.sort(key=lambda pair: pair[0])
    return [entry for _, entry in scored[:max(1, limit)]]


def _query_terms(query):
    parts = [p for p in re.split(r"[\s,，。；;：:/\\|]+", query or "") if p]
    terms = []
    for part in parts:
        if part not in terms:
            terms.append(part)
        # 中文短句补 2-gram，避免整句太长时一个都不命中。
        if len(part) >= 3 and any("一" <= ch <= "鿿" for ch in part):
            for i in range(len(part) - 1):
                gram = part[i:i + 2]
                if gram not in terms:
                    terms.append(gram)
    return terms


def _score_entry(entry, query, terms):
    content = (entry.get("content") or "").lower()
    q = (query or "").lower()
    score = content.count(q) * 3
    for term in terms:
        term_l = term.lower()
        if term_l != q:
            score += content.count(term_l)
    return score


def _result(status, mode, entries, note="", truncated=False, total_chars=0,
            hit=None):
    entries = list(entries or [])
    ts_values = [entry.get("ts") for entry in entries if entry.get("ts")]
    first_ts = min(ts_values) if ts_values else None
    last_ts = max(ts_values) if ts_values else None
    coverage = ("%s ~ %s" % (first_ts, last_ts)) if first_ts else "—"
    return {
        "status": status,
        "mode": mode,
        "count": len(entries),
        "entries": entries,
        "note": note,
        "truncated": truncated,
        "total_chars": total_chars,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "coverage": coverage,
        "hit": hit,
    }


def read_dialogue(mode="auto", timestamp=None, query=None, start=None, end=None,
                  window_sec=DEFAULT_WINDOW_SEC, limit=DEFAULT_LIMIT,
                  max_chars=MAX_OUTPUT_CHARS, path=None,
                  small_chars=SMALL_MEMORY_CHARS, force_all_if_small=True):
    """取回旧对话。

    mode:
      time   - 按 timestamp + window_sec
      range  - 按 start / end
      search - 按 query 关键词
      all    - 全量
      auto   - 有 timestamp 用 time，有 query 用 search，有 start/end 用 range，否则 all

    记忆量 <= small_chars 时，只有 auto/all 会全量返回；显式 time / range / search 始终过滤。
    返回带 coverage（实际返回的首末 ts）与 hit；找不到时返回最近候选。
    """
    entries = _read_entries(path)
    if not entries:
        return _result("empty", mode, [], "dialogue 还是空的。")

    total_chars = _total_chars(entries)
    raw_mode = (mode or "auto").strip().lower()

    if raw_mode == "auto":
        if timestamp:
            mode = "time"
        elif query:
            mode = "search"
        elif start or end:
            mode = "range"
        else:
            mode = "all"
    else:
        mode = raw_mode

    # 小记忆全量只用于没有过滤条件的 auto/all；显式过滤模式不被覆盖。
    if (force_all_if_small and small_chars > 0 and total_chars <= small_chars
            and mode == "all" and raw_mode == "auto"):
        selected, truncated = _truncate(entries, max_chars, keep_tail=True)
        note = "记忆量小（%d 字），已全量返回；coverage 是实际返回区间。" % total_chars
        if truncated:
            note += " 只保留了最近一段，输出已截断。"
        return _result("ok_small", mode, selected, note, truncated, total_chars)

    if mode == "time":
        target = _parse_ts(timestamp)
        if target is None:
            return _result("error", mode, [], "time 模式需要可解析的 timestamp。",
                           total_chars=total_chars, hit=False)
        selected = []
        for entry in entries:
            dt = _parse_ts(entry.get("ts"))
            if dt is not None and abs((dt - target).total_seconds()) <= window_sec:
                selected.append(entry)
        if selected:
            selected, truncated = _truncate(selected, max_chars, keep_tail=True)
            return _result("ok", mode, selected,
                           "时间窗 ±%d 秒；coverage 是实际返回区间。" % window_sec,
                           truncated, total_chars, hit=True)
        nearest = _nearest(entries, target, limit)
        nearest, truncated = _truncate(nearest, max_chars)
        return _result("nearest", mode, nearest,
                       "窗口内没有命中，返回最近 %d 条；coverage 是候选区间，不是命中。" % len(nearest),
                       truncated, total_chars, hit=False)

    if mode == "range":
        start_dt = _parse_ts(start)
        end_dt = _parse_ts(end)
        if start_dt is None or end_dt is None:
            return _result("error", mode, [], "range 模式需要可解析的 start 与 end。",
                           total_chars=total_chars, hit=False)
        if start_dt > end_dt:
            start_dt, end_dt = end_dt, start_dt
        selected = []
        for entry in entries:
            dt = _parse_ts(entry.get("ts"))
            if dt is not None and start_dt <= dt <= end_dt:
                selected.append(entry)
        if selected:
            selected, truncated = _truncate(selected, max_chars, keep_tail=True)
            return _result("ok", mode, selected,
                           "时间范围 %s ~ %s；coverage 是实际返回区间。"
                           % (_format_ts(start_dt), _format_ts(end_dt)),
                           truncated, total_chars, hit=True)
        nearest = _nearest(entries, start_dt, limit)
        nearest, truncated = _truncate(nearest, max_chars)
        return _result("nearest", mode, nearest,
                       "范围内没有条目，返回最近 %d 条；coverage 是候选区间，不是命中。" % len(nearest),
                       truncated, total_chars, hit=False)

    if mode == "search":
        q = (query or "").strip()
        if not q:
            return _result("error", mode, [], "search 模式需要 query。",
                           total_chars=total_chars, hit=False)
        terms = _query_terms(q)
        scored = []
        for entry in entries:
            score = _score_entry(entry, q, terms)
            if score > 0:
                scored.append((score, entry))
        if scored:
            scored.sort(key=lambda pair: -pair[0])
            selected = [entry for _, entry in scored[:max(1, limit)]]
            selected, truncated = _truncate(selected, max_chars)
            return _result("ok", mode, selected,
                           "按关键词命中排序，取前 %d 条；coverage 是命中条目的时间范围。"
                           % len(selected),
                           truncated, total_chars, hit=True)
        recent = entries[-max(1, min(limit, 5)):]
        recent, truncated = _truncate(recent, max_chars, keep_tail=True)
        return _result("not_found", mode, recent,
                       "没有命中关键词；下面是最近条目，只用于推断时间，不是命中。建议换关键词或 mode=all。",
                       truncated, total_chars, hit=False)

    if mode == "all":
        selected, truncated = _truncate(entries, max_chars, keep_tail=True)
        note = "按 mode=all 全量返回；coverage 是实际返回区间。"
        if truncated:
            note += " 只保留了最近一段，输出已截断。"
        return _result("ok_all", mode, selected, note, truncated, total_chars)

    return _result("error", mode, [], "未知 mode：%s" % mode,
                   total_chars=total_chars, hit=False)


def format_result(result):
    """把结果转成主模型可读的文本。"""
    head = "[read_dialogue] mode=%s status=%s count=%s coverage=%s" % (
        result.get("mode"), result.get("status"), result.get("count"),
        result.get("coverage") or "—")
    if result.get("hit") is not None:
        head += " hit=%s" % ("yes" if result.get("hit") else "no")
    lines = [head]
    note = (result.get("note") or "").strip()
    if note:
        lines.append("note: " + note)
    if result.get("truncated"):
        lines.append("note: 输出已截断；coverage 只是实际返回区间，不是全量。")
    lines.append("判据：先看 coverage 是否覆盖目标时间；status 不是命中判据。")
    for entry in result.get("entries") or []:
        content = (entry.get("content") or "").replace("\r", "")
        content = content.replace("\n", "\n  ")
        lines.append("- %s | %s | %s" % (entry.get("ts"), entry.get("role"), content))
    if result.get("status") == "not_found":
        lines.append("建议：换关键词 / 扩大时间窗 / mode=all；仍找不到就如实告诉用户没找到，不要编。")
    return "\n".join(lines)


def tool_read_dialogue(args):
    """controller 的工具入口：接收模型给的 JSON 参数，返回文本。"""
    args = args or {}

    def as_int(value, default):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    result = read_dialogue(
        mode=args.get("mode") or "auto",
        timestamp=args.get("timestamp"),
        query=args.get("query"),
        start=args.get("start"),
        end=args.get("end"),
        window_sec=as_int(args.get("window_sec"), DEFAULT_WINDOW_SEC),
        limit=as_int(args.get("limit"), DEFAULT_LIMIT),
        max_chars=as_int(args.get("max_chars"), MAX_OUTPUT_CHARS),
    )
    return format_result(result)


def main():
    parser = argparse.ArgumentParser(description="按时间 / 关键词取回 dialogue")
    parser.add_argument("--mode", default="auto",
                        choices=["auto", "time", "range", "search", "all"])
    parser.add_argument("--timestamp")
    parser.add_argument("--query")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--window-sec", type=int, default=DEFAULT_WINDOW_SEC)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--max-chars", type=int, default=MAX_OUTPUT_CHARS)
    parser.add_argument("--path", default=DIALOGUE_PATH)
    parser.add_argument("--small-chars", type=int, default=SMALL_MEMORY_CHARS)
    parser.add_argument("--append-role", choices=["user", "assistant"])
    parser.add_argument("--append-content")
    parser.add_argument("--append-ts")
    args = parser.parse_args()

    if args.append_role:
        entry = append(args.append_role, args.append_content or "",
                       ts=args.append_ts, path=args.path)
        print(json.dumps(entry, ensure_ascii=False))
        return

    result = read_dialogue(
        mode=args.mode,
        timestamp=args.timestamp,
        query=args.query,
        start=args.start,
        end=args.end,
        window_sec=args.window_sec,
        limit=args.limit,
        max_chars=args.max_chars,
        path=args.path,
        small_chars=args.small_chars,
    )
    print(format_result(result))


if __name__ == "__main__":
    main()
