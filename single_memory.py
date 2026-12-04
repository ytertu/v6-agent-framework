# -*- coding: utf-8 -*-
"""V6.0 单模型架构 · 五类记忆文件层。

五类文件（全部位于 memory/）：
    self.md         主观：我是谁、语气、边界、感受、对用户的印象
    actions.md      主观：我的认知、我的所作所为、我认可的信息、我做过什么（无时间轴）
    actions.copy    客观：做过什么的记录，由潜意识整理，带时间戳；主模型只读
    dialogue.ndjson 客观：用户与主意识可见输出，带时间戳；只经 read_dialogue 读取
    user.md         客观：用户原话，只读

写入权限：
    主意识：self / actions
    潜意识：self / actions / actions.copy（只追加）
    控制器：dialogue / user / actions.copy 的编号与时间戳

本模块不做模型调用，只做文件事实。
"""

import json
import os
import re
import threading
import time

import dialogue_store

ROOT = os.path.dirname(os.path.abspath(__file__))
MEM_DIR = os.path.join(ROOT, "memory")

SELF = "self"
ACTIONS = "actions"
ACTIONS_COPY = "actions_copy"
DIALOGUE = "dialogue"
USER = "user"

FILE_NAMES = {
    SELF: "self.md",
    ACTIONS: "actions.md",
    ACTIONS_COPY: "actions.copy",
    DIALOGUE: "dialogue.ndjson",
    USER: "user.md",
}

MAIN_WRITABLE = {SELF, ACTIONS}
MANAGER_WRITABLE = {SELF, ACTIONS}

_U_RE = re.compile(r"(?m)^##\s+U(\d+)\s*$")
_A_RE = re.compile(r"(?m)^##\s+A(\d+)\b")

USER_HEADER = "# 用户原话\n\n"
COPY_HEADER = "# 客观记录\n\n"


def _atomic_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return default


def _next_number(text, pattern):
    nums = [int(m.group(1)) for m in pattern.finditer(text or "")]
    return (max(nums) + 1) if nums else 1


class Memory:
    def __init__(self, base_dir=None):
        self.base = base_dir or MEM_DIR
        self.paths = {name: os.path.join(self.base, filename)
                      for name, filename in FILE_NAMES.items()}
        self._lock = threading.RLock()

    # ------------------------------------------------------------ 初始化
    def ensure_files(self):
        os.makedirs(self.base, exist_ok=True)
        for name in (SELF, ACTIONS, ACTIONS_COPY, DIALOGUE, USER):
            path = self.paths[name]
            if not os.path.exists(path):
                _atomic_write(path, "")

    def reset(self):
        """清空五类记忆文件；其他项目素材不动。"""
        with self._lock:
            for name in (SELF, ACTIONS, ACTIONS_COPY, DIALOGUE, USER):
                _atomic_write(self.paths[name], "")

    # ------------------------------------------------------------ 读 / 写
    def read(self, name):
        if name not in self.paths:
            raise KeyError("未知记忆文件：%s" % name)
        return _read_text(self.paths[name], "")

    def write(self, name, text):
        if name not in self.paths:
            raise KeyError("未知记忆文件：%s" % name)
        with self._lock:
            _atomic_write(self.paths[name], text or "")

    def append(self, name, text):
        if name not in self.paths:
            raise KeyError("未知记忆文件：%s" % name)
        with self._lock:
            old = _read_text(self.paths[name], "")
            _atomic_write(self.paths[name], old + (text or ""))

    def is_empty(self, name):
        return not self.read(name).strip()

    def cold_start(self):
        return self.is_empty(SELF) and self.is_empty(ACTIONS)

    # ------------------------------------------------------------ 客观记录
    def append_dialogue(self, role, content, ts=None):
        dialogue_store.append(role, content, ts=ts, path=self.paths[DIALOGUE])

    def append_user_word(self, text):
        """用户原话只追加，不改写；U 编号由控制器补。"""
        text = (text or "").strip()
        if not text:
            return None
        with self._lock:
            old = _read_text(self.paths[USER], "")
            if not old.strip():
                old = USER_HEADER
            n = _next_number(old, _U_RE)
            block = "## U%03d\n%s\n\n" % (n, text)
            _atomic_write(self.paths[USER], old + block)
            return n

    def append_actions_copy(self, text, ts=None):
        """客观记录只追加；A 编号与时间戳由控制器补。"""
        text = (text or "").strip()
        if not text:
            return None
        ts = ts or dialogue_store.now_ts()
        with self._lock:
            old = _read_text(self.paths[ACTIONS_COPY], "")
            if not old.strip():
                old = COPY_HEADER
            n = _next_number(old, _A_RE)
            block = "## A%03d | %s\n%s\n\n" % (n, ts, text)
            _atomic_write(self.paths[ACTIONS_COPY], old + block)
            return {"id": "A%03d" % n, "ts": ts}

    # ------------------------------------------------------------ 事务快照
    def snapshot(self, names=(SELF, ACTIONS, ACTIONS_COPY)):
        with self._lock:
            return {name: _read_text(self.paths[name], "") for name in names}

    def restore(self, snap):
        with self._lock:
            for name, text in (snap or {}).items():
                if name in self.paths:
                    _atomic_write(self.paths[name], text)

    # ------------------------------------------------------------ 状态
    def status(self):
        rows = []
        for name in (SELF, ACTIONS, ACTIONS_COPY, DIALOGUE, USER):
            path = self.paths[name]
            try:
                stat = os.stat(path)
                rows.append((FILE_NAMES[name], stat.st_size,
                             time.strftime("%m-%d %H:%M:%S", time.localtime(stat.st_mtime))))
            except OSError:
                rows.append((FILE_NAMES[name], 0, "—"))
        return rows


MEM = Memory()


def ensure_files():
    MEM.ensure_files()
