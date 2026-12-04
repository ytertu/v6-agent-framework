# -*- coding: utf-8 -*-
"""单模型架构 · 主意识 / 潜意识两次激活自检（假客户端，不调用真实 API）。"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import dialogue_store
import single_controller
import single_memory


def tc(name, args, call_id="call_1"):
    return NS(id=call_id, function=NS(name=name, arguments=args))


def stream_chunk(content=None, reasoning=None, tool_calls=None):
    delta = NS(content=content, reasoning_content=reasoning, tool_calls=tool_calls)
    return NS(choices=[NS(delta=delta, finish_reason=None)])


def stream_tool(name, args, call_id="call_1"):
    return stream_chunk(tool_calls=[
        NS(index=0, id=call_id, function=NS(name=name, arguments=args))])


def resp_msg(content=None, tool_calls=None, reasoning=None, finish_reason=None):
    return NS(choices=[NS(
        message=NS(content=content, tool_calls=tool_calls, reasoning_content=reasoning),
        finish_reason=finish_reason)])


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        if self.calls >= len(self.script):
            raise RuntimeError("fake script exhausted")
        item = self.script[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def _main_script():
    return [
        [stream_tool("write_memory", json.dumps({
            "name": "self",
            "content": "## S001｜我是谁\n我是测试。\n",
            "append": False,
        }))],
        [stream_chunk(content="你好，我是测试。")],
    ]


def _manager_script():
    return [
        resp_msg(tool_calls=[tc("read_dialogue", json.dumps({"mode": "all", "limit": 10}))]),
        resp_msg(tool_calls=[tc("read_memory", json.dumps({"name": "self"}))]),
        resp_msg(tool_calls=[
            tc("edit_memory", json.dumps({
                "file": "actions",
                "upserts": [{"head": "A001", "body": "我完成了测试。"}],
            }), "call_2"),
            tc("append_actions_copy", json.dumps({
                "content": "用户：你好；主意识：你好，我是测试。",
            }), "call_3"),
        ]),
        resp_msg(content="归档完成"),
    ]


def _bind(mem):
    single_memory.MEM = mem
    single_controller.MEM = mem
    dialogue_store.DIALOGUE_PATH = mem.paths[single_memory.DIALOGUE]


def case_ok():
    tmp = tempfile.mkdtemp(prefix="v6_single_ctl_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    scripts = {"main": _main_script(), "manager": _manager_script()}
    clients = {}

    def factory(api_key, role):
        clients[role] = FakeClient(scripts[role])
        return clients[role]

    events = list(single_controller.run_turn(
        "你好", api_key="sk-test", client_factory=factory))

    kinds = [ev["type"] for ev in events]
    assert "done" in kinds, kinds
    assert any(ev["type"] == "done" and ev["text"] == "你好，我是测试。" for ev in events)
    assert any(ev["type"] == "turn_closed" and ev["status"] == "done" for ev in events), kinds
    assert not any(ev["type"] == "error" for ev in events), events

    self_text = mem.read(single_memory.SELF)
    actions_text = mem.read(single_memory.ACTIONS)
    copy_text = mem.read(single_memory.ACTIONS_COPY)
    user_text = mem.read(single_memory.USER)
    dialogue_text = mem.read(single_memory.DIALOGUE)

    assert "我是测试" in self_text, self_text
    assert "我完成了测试" in actions_text, actions_text
    assert "## A001 | " in copy_text and "用户：你好" in copy_text, copy_text
    assert "## U001" in user_text and "你好" in user_text, user_text

    lines = [json.loads(x) for x in dialogue_text.splitlines() if x.strip()]
    assert len(lines) == 2, lines
    assert lines[0]["role"] == "user" and lines[0]["content"] == "你好"
    assert lines[1]["role"] == "assistant" and lines[1]["content"] == "你好，我是测试。"
    print("CASE_OK done")
    return tmp


def case_rollback():
    tmp = tempfile.mkdtemp(prefix="v6_single_rollback_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    manager_script = [
        resp_msg(tool_calls=[tc("write_memory", json.dumps({
            "name": "actions", "content": "坏动作", "append": False}))]),
        RuntimeError("boom"),
    ]
    scripts = {"main": _main_script(), "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    events = list(single_controller.run_turn(
        "你好", api_key="sk-test", client_factory=factory))

    assert any(ev["type"] == "manager" and ev["state"] == "error" for ev in events), events
    assert any(ev["type"] == "turn_closed" and ev["status"] == "archive_error"
               for ev in events), events

    assert "我是测试" in mem.read(single_memory.SELF)
    assert mem.read(single_memory.ACTIONS) == "", repr(mem.read(single_memory.ACTIONS))
    assert mem.read(single_memory.ACTIONS_COPY) == "", repr(mem.read(single_memory.ACTIONS_COPY))
    print("CASE_ROLLBACK_OK", tmp)


def case_read_dialogue():
    tmp = tempfile.mkdtemp(prefix="v6_single_readdlg_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    mem.append_dialogue("user", "旧问题：我们上次聊了什么？", ts="2026-11-22T19:00:00+08:00")
    mem.append_dialogue("assistant", "上次聊了测试。", ts="2026-11-22T19:00:05+08:00")

    main_script = [
        [stream_tool("read_dialogue", json.dumps({"mode": "all", "limit": 10}))],
        [stream_chunk(content="我记得。")],
    ]
    manager_script = [resp_msg(content="归档完成")]
    scripts = {"main": main_script, "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    events = list(single_controller.run_turn(
        "我们上次聊了什么？", api_key="sk-test", client_factory=factory))
    tool_events = [ev for ev in events
                   if ev["type"] == "tool" and ev["name"] == "read_dialogue"]
    assert tool_events, events
    result = tool_events[0]["result"]
    assert "旧问题" in result and "上次聊了测试" in result, result

    # dialogue 只有 read_dialogue 一个读取入口；read_memory 明确拒绝它。
    reject = single_controller.exec_main_tool("read_memory", {"name": "dialogue"})
    assert "read_dialogue" in reject, reject

    print("CASE_READ_DIALOGUE_OK", tmp)


def case_handoff():
    start = "2026-11-22T20:00:00+08:00"
    end = "2026-11-22T20:05:00+08:00"
    msgs = single_controller.build_manager_messages(start, end)
    assert msgs[0]["role"] == "system"
    task = msgs[1]["content"]
    assert "本轮时间范围" in task, task
    assert start in task and end in task, task
    assert 'mode="range"' in task, task
    assert "read_dialogue" in task, task
    assert "用户原话：" not in task, task
    assert "主意识最终回复：" not in task, task
    print("CASE_HANDOFF_OK")


def case_edit_memory():
    tmp = tempfile.mkdtemp(prefix="v6_single_edit_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    mem.write(single_memory.SELF,
              "# 自我\n\n## S001｜我是谁\n旧的我\n\n## S002｜旧块\n要被删掉\n")
    out = single_controller.exec_manager_tool("edit_memory", {
        "file": "self",
        "upserts": [
            {"head": "S001｜我是谁", "body": "新的我"},
            {"head": "S003｜新块", "body": "新增内容"},
        ],
        "deletes": ["S002｜旧块"],
    }, ts="2026-11-22T20:00:00+08:00")
    self_text = mem.read(single_memory.SELF)
    assert "新的我" in self_text and "旧的我" not in self_text, self_text
    assert "新增内容" in self_text, self_text
    assert "要被删掉" not in self_text and "S002｜旧块" not in self_text, self_text
    assert "已编辑" in out, out

    big = "x" * (single_controller.MEMORY_EDIT_MAX_CHARS + 1)
    out = single_controller.exec_manager_tool("edit_memory", {
        "file": "actions",
        "upserts": [{"head": "ABIG", "body": big}],
    }, ts="2026-11-22T20:00:00+08:00")
    assert "过大" in out, out
    print("CASE_EDIT_MEMORY_OK", tmp)


def case_truncation():
    tmp = tempfile.mkdtemp(prefix="v6_single_trunc_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    main_script = [
        [stream_tool("write_memory", json.dumps({
            "name": "self", "content": "## S001｜我是谁\n我是测试。\n", "append": False}))],
        [stream_chunk(content="你好。")],
    ]
    # 初次 + 两次重试都截断，才应报 archive_error。
    manager_script = [
        resp_msg(tool_calls=[tc("edit_memory", json.dumps({
            "file": "actions",
            "upserts": [{"head": "A001", "body": "坏写入"}],
        }))], finish_reason="length"),
        resp_msg(tool_calls=[tc("edit_memory", json.dumps({
            "file": "actions",
            "upserts": [{"head": "A001", "body": "坏写入"}],
        }))], finish_reason="length"),
        resp_msg(tool_calls=[tc("edit_memory", json.dumps({
            "file": "actions",
            "upserts": [{"head": "A001", "body": "坏写入"}],
        }))], finish_reason="length"),
    ]
    scripts = {"main": main_script, "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    events = list(single_controller.run_turn(
        "测试截断", api_key="sk-test", client_factory=factory))
    assert any(ev["type"] == "manager" and ev["state"] == "error" for ev in events), events
    assert any(ev["type"] == "turn_closed" and ev["status"] == "archive_error"
               for ev in events), events
    assert "我是测试" in mem.read(single_memory.SELF)
    assert mem.read(single_memory.ACTIONS) == "", repr(mem.read(single_memory.ACTIONS))
    print("CASE_TRUNCATION_OK", tmp)


def case_truncation_retry_ok():
    tmp = tempfile.mkdtemp(prefix="v6_single_trunc_ok_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    main_script = [
        [stream_tool("write_memory", json.dumps({
            "name": "self", "content": "## S001｜我是谁\n我是测试。\n", "append": False}))],
        [stream_chunk(content="你好。")],
    ]
    manager_script = [
        resp_msg(tool_calls=[tc("edit_memory", json.dumps({
            "file": "actions",
            "upserts": [{"head": "A001", "body": "被截断的坏写入"}],
        }))], finish_reason="length"),
        resp_msg(tool_calls=[tc("edit_memory", json.dumps({
            "file": "actions",
            "upserts": [{"head": "A001", "body": "重试后的小块"}],
        }), "call_2")]),
        resp_msg(content="归档完成"),
    ]
    scripts = {"main": main_script, "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    events = list(single_controller.run_turn(
        "测试截断重试", api_key="sk-test", client_factory=factory))
    assert any(ev["type"] == "turn_closed" and ev["status"] == "done"
               for ev in events), events
    actions = mem.read(single_memory.ACTIONS)
    assert "重试后的小块" in actions, actions
    assert "被截断的坏写入" not in actions, actions
    print("CASE_TRUNCATION_RETRY_OK", tmp)


def case_extra_memory():
    tmp = tempfile.mkdtemp(prefix="v6_single_extra_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    os.makedirs(os.path.join(mem.base, "lore"), exist_ok=True)
    with open(os.path.join(mem.base, "lore", "01_总纲.md"), "w", encoding="utf-8") as fh:
        fh.write("旧记忆：太虚城。\n")

    listing = single_controller.exec_main_tool("list_memory", {"dir": ""})
    assert "lore/" in listing, listing
    sub = single_controller.exec_main_tool("list_memory", {"dir": "lore"})
    assert "01_总纲.md" in sub, sub

    text = single_controller.exec_main_tool("read_memory", {"name": "lore/01_总纲.md"})
    assert "太虚城" in text, text

    # 越界与 dialogue 仍被拒绝
    bad = single_controller.exec_main_tool("read_memory", {"name": "../outside.md"})
    assert "不允许越界" in bad, bad
    dlg = single_controller.exec_main_tool("read_memory", {"name": "./dialogue.ndjson"})
    assert "read_dialogue" in dlg, dlg
    print("CASE_EXTRA_MEMORY_OK", tmp)


def case_visible_all_steps():
    tmp = tempfile.mkdtemp(prefix="v6_single_visible_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    main_script = [
        [
            stream_chunk(content="正文第一段。"),
            stream_tool("write_memory", json.dumps({
                "name": "actions",
                "content": "## A001\n正文写进记忆。\n",
                "append": False,
            })),
        ],
        [stream_chunk(content="结尾。")],
    ]
    manager_script = [resp_msg(content="归档完成")]
    scripts = {"main": main_script, "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    events = list(single_controller.run_turn(
        "测试", api_key="sk-test", client_factory=factory))
    done = [ev for ev in events if ev["type"] == "done"]
    assert done and done[0]["text"] == "正文第一段。\n\n结尾。", done

    lines = [json.loads(x) for x in mem.read(single_memory.DIALOGUE).splitlines() if x.strip()]
    assert len(lines) == 2, lines
    assert lines[1]["role"] == "assistant"
    assert lines[1]["content"] == "正文第一段。\n\n结尾。", lines[1]
    print("CASE_VISIBLE_ALL_STEPS_OK", tmp)


def case_workspace():
    tmp = tempfile.mkdtemp(prefix="v6_single_ws_")
    old_ws = single_controller.WORKSPACE
    single_controller.WORKSPACE = tmp
    try:
        out = single_controller.exec_main_tool("write_file", {
            "path": "revisions/notes.md", "content": "第一版意见。\n"})
        assert "已写入" in out, out

        out = single_controller.exec_main_tool("read_file", {"path": "revisions/notes.md"})
        assert "第一版意见" in out, out

        out = single_controller.exec_main_tool("edit_file", {
            "path": "revisions/notes.md", "old": "第一版", "new": "第二版"})
        assert "已替换" in out, out

        out = single_controller.exec_main_tool("search_files", {"query": "第二版"})
        assert "revisions/notes.md" in out, out

        out = single_controller.exec_main_tool("list_files", {"path": ""})
        assert "revisions/" in out, out

        bad = single_controller.exec_main_tool("read_file", {"path": "../outside.md"})
        assert "不允许越界" in bad, bad
        print("CASE_WORKSPACE_OK", tmp)
    finally:
        single_controller.WORKSPACE = old_ws


def case_aux_memory():
    tmp = tempfile.mkdtemp(prefix="v6_single_aux_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    out = single_controller.exec_main_tool("list_aux", {"path": ""})
    assert "aux 为空" in out, out

    out = single_controller.exec_main_tool("write_aux", {
        "path": "novel/notes.md", "content": "第一章要补一句。\n"})
    assert "已写入" in out, out

    out = single_controller.exec_main_tool("read_aux", {"path": "novel/notes.md"})
    assert "第一章要补一句" in out, out

    out = single_controller.exec_main_tool("edit_aux", {
        "path": "novel/notes.md", "old": "补一句", "new": "补两处"})
    assert "已替换" in out, out

    out = single_controller.exec_main_tool("search_aux", {"query": "补两处"})
    assert "aux/novel/notes.md" in out, out

    out = single_controller.exec_main_tool("list_aux", {"path": ""})
    assert "aux/novel/" in out, out

    bad = single_controller.exec_main_tool("read_aux", {"path": "../outside.md"})
    assert "不允许越界" in bad, bad

    # 潜意识不能读 aux
    mgr = single_controller.exec_manager_tool(
        "read_memory", {"name": "aux/novel/notes.md"}, "ts")
    assert "潜意识只读核心记忆文件" in mgr, mgr
    print("CASE_AUX_MEMORY_OK", tmp)


def case_max_steps():
    tmp = tempfile.mkdtemp(prefix="v6_single_maxsteps_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    manager_script = [
        resp_msg(tool_calls=[tc("read_memory", json.dumps({"name": "self"}))]),
        resp_msg(tool_calls=[tc("read_memory", json.dumps({"name": "actions"}))]),
    ]
    scripts = {"main": _main_script(), "manager": manager_script}

    def factory(api_key, role):
        return FakeClient(scripts[role])

    old = single_controller.MANAGER_MAX_STEPS
    single_controller.MANAGER_MAX_STEPS = 2
    try:
        events = list(single_controller.run_turn(
            "测试最大步数", api_key="sk-test", client_factory=factory))
    finally:
        single_controller.MANAGER_MAX_STEPS = old

    assert any(ev["type"] == "manager" and ev["state"] == "error"
               and "最大步数（2）" in (ev.get("text") or "") for ev in events), events
    assert any(ev["type"] == "turn_closed" and ev["status"] == "archive_error"
               for ev in events), events
    assert "我是测试" in mem.read(single_memory.SELF)
    assert mem.read(single_memory.ACTIONS) == "", repr(mem.read(single_memory.ACTIONS))
    print("CASE_MAX_STEPS_OK", tmp)


def case_memory_dialogue():
    tmp = tempfile.mkdtemp(prefix="v6_single_channel_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    out = single_controller.exec_main_tool(
        "send_to_subconscious", {"content": "主意识留言"})
    assert "已写入" in out, out

    out = single_controller.exec_manager_tool("read_memory_dialogue", {}, "ts")
    assert "主意识" in out and "主意识留言" in out, out

    out = single_controller.exec_manager_tool(
        "reply_to_main", {"content": "潜意识回复"}, "ts")
    assert "已写入" in out, out

    out = single_controller.exec_main_tool("read_memory_dialogue", {})
    assert "潜意识" in out and "潜意识回复" in out, out
    assert single_controller.DIALOGUE_HEAD in out, out
    assert single_controller.DIALOGUE_HEAD_REPLY in out, out

    # 对话块受保护：edit_memory 不能删、不能整块改写。
    bad = single_controller.exec_manager_tool("edit_memory", {
        "file": "actions", "deletes": [single_controller.DIALOGUE_HEAD]}, "ts")
    assert "受保护" in bad, bad
    bad = single_controller.exec_manager_tool("edit_memory", {
        "file": "actions",
        "upserts": [{"head": single_controller.DIALOGUE_HEAD, "body": "覆盖"}]}, "ts")
    assert "受保护" in bad, bad

    # 整文件写入 actions 时，对话块自动保留。
    single_controller.exec_main_tool("write_memory", {
        "name": "actions", "content": "## A001\n新内容\n", "append": False})
    out = single_controller.exec_main_tool("read_memory_dialogue", {})
    assert "主意识留言" in out and "潜意识回复" in out, out
    assert single_controller.DIALOGUE_HEAD in out, out
    assert single_controller.DIALOGUE_HEAD_REPLY in out, out
    print("CASE_MEMORY_DIALOGUE_OK", tmp)


def case_arrange_memory():
    tmp = tempfile.mkdtemp(prefix="v6_single_arrange_")
    mem = single_memory.Memory(tmp)
    mem.ensure_files()
    _bind(mem)

    mem.write(single_memory.SELF,
              "# 自我\n\n## S001｜一\n甲\n\n## S002｜二\n乙\n\n## S003｜三\n丙\n")

    out = single_controller.exec_main_tool("arrange_memory", {
        "file": "self", "action": "rename",
        "old_head": "S002｜二", "new_head": "S002｜二改"})
    assert "已调整" in out, out

    out = single_controller.exec_main_tool("arrange_memory", {
        "file": "self", "action": "move",
        "head": "S003｜三", "before": "S001｜一"})
    assert "已调整" in out, out
    text = mem.read(single_memory.SELF)
    assert "## S002｜二改" in text and "乙" in text, text
    assert text.index("## S003｜三") < text.index("## S001｜一"), text

    out = single_controller.exec_main_tool("arrange_memory", {
        "file": "self", "action": "delete", "heads": ["S001｜一"]})
    assert "已调整" in out, out
    text = mem.read(single_memory.SELF)
    assert "## S001｜一" not in text and "甲" not in text, text

    # 同名块可以一次删净。
    mem.write(single_memory.SELF,
              "# 自我\n\n## S009｜重复\nx\n\n## S009｜重复\ny\n")
    out = single_controller.exec_main_tool("arrange_memory", {
        "file": "self", "action": "delete", "heads": ["S009｜重复"]})
    assert "已调整" in out, out
    assert "## S009｜重复" not in mem.read(single_memory.SELF)

    # 对话块受保护。
    single_controller.exec_main_tool("send_to_subconscious", {"content": "hi"})
    bad = single_controller.exec_main_tool("arrange_memory", {
        "file": "actions", "action": "rename",
        "old_head": single_controller.DIALOGUE_HEAD, "new_head": "改"})
    assert "受保护" in bad, bad
    bad = single_controller.exec_main_tool("arrange_memory", {
        "file": "actions", "action": "delete",
        "heads": [single_controller.DIALOGUE_HEAD_REPLY]})
    assert "受保护" in bad, bad
    print("CASE_ARRANGE_MEMORY_OK", tmp)


def main():
    case_ok()
    case_rollback()
    case_read_dialogue()
    case_handoff()
    case_edit_memory()
    case_truncation()
    case_truncation_retry_ok()
    case_extra_memory()
    case_visible_all_steps()
    case_workspace()
    case_aux_memory()
    case_max_steps()
    case_memory_dialogue()
    case_arrange_memory()
    print("ALL_OK")


if __name__ == "__main__":
    main()
