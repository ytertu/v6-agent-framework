# -*- coding: utf-8 -*-
"""网络层旁路录制代理。

本机起一个 HTTP 服务，把 SDK 的请求原样转发给 api.deepseek.com，
同时把每条响应的 SSE 帧拼成一条记录，落到 captures/stream-YYYYMMDD.ndjson。

注意：
- 不碰 TLS，客户端连本地 http，代理自己走 https。
- 不记录任何请求头，Authorization 不会进日志。
- 只监听 127.0.0.1。
"""

import json
import os
import socket
import threading
import time
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "api.deepseek.com"
PORT = 8787

ROOT = os.path.dirname(os.path.abspath(__file__))
CAP_DIR = os.path.join(ROOT, "captures")

_lock = threading.Lock()
_server = None


# ---------------------------------------------------------------- 日志
def log_path(ts=None):
    ts = ts or time.time()
    return os.path.join(CAP_DIR, "stream-%s.ndjson" % time.strftime("%Y%m%d", time.localtime(ts)))


def _append(rec):
    os.makedirs(CAP_DIR, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False)
    with _lock:
        with open(log_path(rec.get("ts0", time.time())), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_digest(since, role="main", max_chars=6000):
    """取某个时间点之后、某个角色的全部响应记录，拼成人类/模型可读的流水。"""
    paths = {log_path(since), log_path()}
    recs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("ts0", 0) >= since and r.get("role") == role:
                    recs.append(r)
    recs.sort(key=lambda r: r.get("ts0", 0))

    parts = []
    for r in recs:
        seg = []
        if r.get("reasoning"):
            seg.append("思考：" + r["reasoning"].strip())
        if r.get("content"):
            seg.append("输出：" + r["content"].strip())
        for tc in r.get("tool_calls") or []:
            seg.append("工具：%s(%s)" % (tc.get("name"), (tc.get("arguments") or "")[:200]))
        if seg:
            parts.append("【第 %d 次请求】\n%s" % (len(parts) + 1, "\n".join(seg)))

    text = "\n\n".join(parts)
    if len(text) > max_chars:
        text = "…（前略）\n" + text[-max_chars:]
    return text


# ---------------------------------------------------------------- 代理
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/__v6/health"):
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length else b""

        role = self.headers.get("X-V6-Role", "unknown")
        try:
            model = json.loads(body.decode("utf-8")).get("model", "?")
        except (ValueError, UnicodeDecodeError):
            model = "?"

        ts0 = time.time()
        conn = HTTPSConnection(UPSTREAM, 443, timeout=600)
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Accept-Encoding": "identity",   # 不要压缩，否则录到的是 gzip 字节
        }
        if self.headers.get("Authorization"):
            headers["Authorization"] = self.headers["Authorization"]

        try:
            conn.request("POST", self.path, body=body, headers=headers)
            resp = conn.getresponse()
        except Exception as exc:
            try:
                self.send_error(502, "upstream: %s" % exc)
            except Exception:
                pass
            conn.close()
            return

        ctype = resp.getheader("Content-Type", "application/json")
        self.send_response(resp.status)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")   # 一请求一连接，避免 keep-alive 复位噪声
        self.end_headers()
        self.close_connection = True

        content, reasoning, raw = [], [], []
        calls = {}
        finish = None
        buf = b""

        try:
            while True:
                chunk = resp.read1(8192)
                if not chunk:
                    break
                raw.append(chunk)
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                self.wfile.flush()

                # SSE 行会跨 chunk，必须用持久缓冲切行
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload or payload == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    if not obj.get("choices"):
                        continue
                    choice = obj["choices"][0]
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    for tc in (delta.get("tool_calls") or []):
                        idx = tc.get("index", 0)
                        slot = calls.setdefault(idx, {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        except Exception:
            pass
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:
                pass
            conn.close()

        # 非流式响应没有 SSE 帧，整包解析一次
        if not content and not reasoning and raw:
            try:
                obj = json.loads(b"".join(raw).decode("utf-8", "replace"))
                msg = (obj.get("choices") or [{}])[0].get("message") or {}
                if msg.get("content"):
                    content.append(msg["content"])
                if msg.get("reasoning_content"):
                    reasoning.append(msg["reasoning_content"])
            except ValueError:
                pass

        _append({
            "ts0": ts0,
            "ts1": time.time(),
            "role": role,
            "model": model,
            "status": resp.status,
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "tool_calls": [calls[i] for i in sorted(calls)],
            "finish": finish,
        })


# ---------------------------------------------------------------- 生命周期
def _alive(port=PORT):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4) as s:
            s.sendall(b"GET /__v6/health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
            return b"ok" in s.recv(200)
    except OSError:
        return False


def ensure_running(port=PORT):
    """没起就起，已经起了就复用。返回 True 表示代理可用。"""
    global _server
    if _server is not None:
        return True
    with _lock:
        if _server is not None:
            return True
        if _alive(port):
            return True
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            return _alive(port)
        srv.daemon_threads = True
        _server = srv
        threading.Thread(target=srv.serve_forever, daemon=True, name="v6-proxy").start()
        return True


def base_url():
    """代理可用就走本地，否则直连（录制失效，但不影响主流程）。"""
    return "http://127.0.0.1:%d" % PORT if ensure_running() else "https://api.deepseek.com"


if __name__ == "__main__":
    print("listening on 127.0.0.1:%d -> %s" % (PORT, UPSTREAM))
    ensure_running()
    while True:
        time.sleep(3600)
