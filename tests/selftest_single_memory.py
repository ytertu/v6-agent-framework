# -*- coding: utf-8 -*-
"""单模型架构 · 五类记忆文件层自检。"""

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import single_memory


def main():
    tmp = tempfile.mkdtemp(prefix="v6_single_mem_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()

    for name in (single_memory.SELF, single_memory.ACTIONS,
                 single_memory.ACTIONS_COPY, single_memory.DIALOGUE,
                 single_memory.USER):
        assert os.path.exists(mem.paths[name]), name
        assert mem.read(name) == "", name

    assert mem.cold_start() is True

    mem.append_user_word("第一句用户原话")
    mem.append_user_word("第二句用户原话")
    user_text = mem.read(single_memory.USER)
    assert "## U001" in user_text and "第一句用户原话" in user_text
    assert "## U002" in user_text and "第二句用户原话" in user_text

    mem.append_actions_copy("用户说第一句；我回应了。", ts="2026-11-22T20:00:00+08:00")
    mem.append_actions_copy("用户说第二句；我回应了。", ts="2026-11-22T20:01:00+08:00")
    copy_text = mem.read(single_memory.ACTIONS_COPY)
    assert "## A001 | 2026-11-22T20:00:00+08:00" in copy_text
    assert "## A002 | 2026-11-22T20:01:00+08:00" in copy_text

    mem.write(single_memory.SELF, "## S001｜我是谁\n我是测试。\n")
    mem.write(single_memory.ACTIONS, "## A001\n做了测试。\n")
    assert "我是测试" in mem.read(single_memory.SELF)
    assert mem.cold_start() is False

    mem.append_dialogue("user", "你好", ts="2026-11-22T20:02:00+08:00")
    mem.append_dialogue("assistant", "你好。", ts="2026-11-22T20:02:01+08:00")
    lines = [json.loads(x) for x in mem.read(single_memory.DIALOGUE).splitlines() if x.strip()]
    assert len(lines) == 2
    assert lines[0]["role"] == "user" and lines[0]["content"] == "你好"
    assert lines[1]["role"] == "assistant"
    assert "ts" in lines[0] and "ts" in lines[1]

    snap = mem.snapshot()
    mem.write(single_memory.SELF, "坏数据")
    mem.append_actions_copy("坏记录", ts="2026-11-22T20:03:00+08:00")
    mem.restore(snap)
    assert mem.read(single_memory.SELF) == snap[single_memory.SELF]
    assert mem.read(single_memory.ACTIONS_COPY) == snap[single_memory.ACTIONS_COPY]

    mem.reset()
    for name in (single_memory.SELF, single_memory.ACTIONS,
                 single_memory.ACTIONS_COPY, single_memory.DIALOGUE,
                 single_memory.USER):
        assert mem.read(name) == "", name

    print("ALL_OK", tmp)


if __name__ == "__main__":
    main()
