# -*- coding: utf-8 -*-
"""V6.0 单模型架构 · 主意识 / 潜意识两次激活控制器。

一轮：
1. 用户原话写入 dialogue.ndjson 与 user.md（控制器写，事实层）。
2. 第一次激活（主意识）：main_prompt + self.md + actions.md + 用户这一句。
   主意识可读写 self.md / actions.md，可读 actions.copy / user.md，
   dialogue 只能经 read_dialogue 读取。
3. 主意识最终正文写入 dialogue.ndjson。
4. 第二次激活（潜意识）：manager_prompt + 本轮对话 + 记忆文件。
   潜意识只读写 self.md / actions.md，并向 actions.copy 追加客观记录；
   dialogue.ndjson 与 user.md 只读。
5. 归档完成后本轮才结束；下一轮等待本轮归档（TURN_LOCK + 同步执行）。

两次激活共享同一个模型与同一把 Key，但上下文严格分离：
潜意识看不到主提示词、主意识思考过程和用户下一句。
"""

import json
import os
import re
import threading
import time

from openai import OpenAI

import dialogue_store
import single_memory
from single_memory import ACTIONS, ACTIONS_COPY, DIALOGUE, SELF, USER

MODEL_DEFAULT = "deepseek-flash"
DEFAULT_EFFORT = "high"
MANAGER_EFFORT = "low"
MANAGER_TIMEOUT_SEC = 240.0
MANAGER_MAX_TOKENS = 8000
MANAGER_RETRY_MAX_TOKENS = 12000
MANAGER_TRUNCATION_RETRIES = 2
MEMORY_EDIT_MAX_CHARS = 16000
MEMORY_WRITE_MAX_CHARS = 20000
DIALOGUE_HEAD = "对话｜主意识→潜意识"
DIALOGUE_HEAD_REPLY = "对话｜潜意识→主意识"
DIALOGUE_BLOCK_TITLE = "## " + DIALOGUE_HEAD
DIALOGUE_BLOCK_TITLE_REPLY = "## " + DIALOGUE_HEAD_REPLY
MAIN_MAX_STEPS = int(os.getenv("V6_MAIN_MAX_STEPS", "32"))
MANAGER_MAX_STEPS = 48

ROOT = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(ROOT, "prompts")
WORKSPACE = os.path.join(ROOT, "workspace")
os.makedirs(WORKSPACE, exist_ok=True)

# 同一时刻只允许一轮；下一轮等上一轮的潜意识归档结束。
TURN_LOCK = threading.Lock()

MEM = single_memory.MEM


# ---------------------------------------------------------------- 提示词与上下文
def _load_prompt(name):
    try:
        with open(os.path.join(PROMPT_DIR, name), "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        return text or "（提示词缺失）"
    except OSError:
        return "（提示词缺失：%s）" % name


def build_memory_block():
    self_text = MEM.read(SELF).strip() or "（空）"
    actions_text = MEM.read(ACTIONS).strip() or "（空）"
    return (
        "# 当前记忆\n\n"
        "## self.md\n" + self_text + "\n\n"
        "## actions.md\n" + actions_text + "\n\n"
        "（actions.copy 与 user.md 可经 read_memory 读取；"
        "dialogue.ndjson 只能经 read_dialogue 读取。\n"
        "memory/ 下的旧记忆与资料（novel/、lore/、novel_state.md、topic_*.md 等）"
        "也可经 list_memory 查看、read_memory(name=<相对路径>) 读取，只读。）\n\n"
        "时间约定：actions.copy 条目头是 A### | <ISO 8601 时间>；"
        "需要旧对话时用 read_dialogue(mode=\"time\", timestamp=<该时间>, window_sec=300)。"
    )


def build_main_messages(user_input):
    return [
        {"role": "system", "content": _load_prompt("main_prompt.txt")},
        {"role": "system", "content": build_memory_block()},
        {"role": "user", "content": user_input},
    ]


def build_manager_messages(start_ts, end_ts):
    task = (
        "[控制器 · 本轮归档]\n"
        "本轮时间范围：%s ~ %s\n\n"
        "主意识已结束。本轮用户原话已写入 user.md，用户与主意识的可见对话已写入 dialogue.ndjson。\n"
        "请先用 read_dialogue 读取本轮对话"
        "（mode=\"range\", start=\"%s\", end=\"%s\"）；"
        "range 无结果时用 mode=\"auto\" 兜底。"
        "再读取 self.md、actions.md、actions.copy、user.md。\n\n"
        "请按潜意识的职责处理：\n"
        "1. 修补 self.md 与 actions.md：缩减冗余、合并同类、清理污染；"
        "主意识留下的注解按其要求处理。\n"
        "   大文件修补用 edit_memory 块级修改，只提交新增/替换/删除的块；"
        "不要用 write_memory 整文件覆盖。\n"
        "2. 用 append_actions_copy 追加本轮客观记录；时间戳与编号由控制器补。\n"
        "3. 认知记忆（self.md / actions.md）不写显式时间戳；"
        "对话内容里提到的日期可以保留，但不要给条目加盖时间。\n"
        "只通过工具读写；不要与用户交流，不要输出给用户的正文。"
        % (start_ts, end_ts, start_ts, end_ts)
    )
    return [
        {"role": "system", "content": _load_prompt("manager_prompt.txt")},
        {"role": "user", "content": task},
    ]


# ---------------------------------------------------------------- 工具定义
READ_DIALOGUE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_dialogue",
        "description": "读取旧对话（dialogue.ndjson 的唯一读取方式）。"
                       "用户问起旧对话或需要精确旧事实时用：先在 actions.copy 里找条目头的时间"
                       "（A### | <ISO 8601>），再调 mode='time', timestamp=<该时间>, window_sec=300；"
                       "时间不确定用 mode='range'（start/end）或 mode='search'（query）；"
                       "记忆量小会自动全量，仍不够用 mode='all'。"
                       "结果含 coverage（首末时间）、hit、truncated：先核对 coverage 是否覆盖目标；"
                       "truncated=yes 表示只是部分区间；status=not_found 时 entries 是候选，不是答案。"
                       "最多试 3 次；找不到就如实说没找到，不要编造。默认窗口 300 秒、最多 8 条。",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string",
                         "enum": ["time", "range", "search", "all", "auto"]},
                "timestamp": {"type": "string",
                              "description": "time 模式：ISO 8601 时间戳"},
                "query": {"type": "string", "description": "search 模式：关键词"},
                "start": {"type": "string", "description": "range 模式：开始时间"},
                "end": {"type": "string", "description": "range 模式：结束时间"},
                "window_sec": {"type": "integer", "description": "time 窗口，默认 300 秒"},
                "limit": {"type": "integer", "description": "最多返回条数，默认 8"},
            },
            "required": ["mode"],
        },
    },
}

READ_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "read_memory",
        "description": "读取记忆文件（只读）。name 可以是 self / actions / actions_copy / user，"
                       "也可以是 memory/ 下的相对路径（如 novel/v1_ch71.md、lore/01_总纲.md、"
                       "novel_state.md、topic_traditional_culture.md）。"
                       "dialogue 只能用 read_dialogue。大文件用 offset/limit 分段读。",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "五类记忆名，或 memory/ 下的相对路径"},
                "offset": {"type": "integer",
                           "description": "按字符偏移，默认 0"},
                "limit": {"type": "integer",
                          "description": "最多返回字符数，默认 20000，最大 60000"},
            },
            "required": ["name"],
        },
    },
}

LIST_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "list_memory",
        "description": "列出 memory/ 下的文件与目录（只读），用于发现旧记忆/资料。"
                       "dir 是 memory/ 下的相对目录，默认根目录。",
        "parameters": {
            "type": "object",
            "properties": {
                "dir": {"type": "string",
                        "description": "memory/ 下的相对目录，默认根目录"},
            },
            "required": [],
        },
    },
}

WRITE_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "write_memory",
        "description": "整文件写入 self.md 或 actions.md（小文件/初始化用）。"
                       "大文件修补请用 edit_memory，避免整文件输出被长度上限截断。"
                       "append=false 覆盖全文，append=true 追加。actions.copy / dialogue / user 不可写。",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [SELF, ACTIONS]},
                "content": {"type": "string"},
                "append": {"type": "boolean", "description": "true 时追加，默认覆盖"},
            },
            "required": ["name", "content"],
        },
    },
}

EDIT_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_memory",
        "description": "按块修改 self.md 或 actions.md。文件以 '## 标题' 分块；"
                       "只提交要新增/替换/删除的块，未提到的块保持原样。"
                       "upserts 同标题替换正文、新标题追加；deletes 按标题删除。"
                       "大文件修补用这个，不要整文件覆盖。",
        "parameters": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "enum": [SELF, ACTIONS]},
                "upserts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "head": {"type": "string", "description": "块标题，如 S001｜我是谁"},
                            "body": {"type": "string", "description": "该块的完整新正文"},
                        },
                        "required": ["head", "body"],
                    },
                },
                "deletes": {
                    "type": "array",
                    "items": {"type": "string", "description": "要删除的块标题"},
                },
            },
            "required": ["file"],
        },
    },
}

APPEND_ACTIONS_COPY_TOOL = {
    "type": "function",
    "function": {
        "name": "append_actions_copy",
        "description": "向 actions.copy 追加一条客观记录；时间戳与编号由控制器补。",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
}

LIST_FILES_TOOL = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "列出工作目录下的文件与子目录（只读）。path 相对工作目录，默认根目录。"
                       "小说在 novel/，设定在 lore/。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "工作目录内的相对路径，默认根目录"},
            },
            "required": [],
        },
    },
}

READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "读取工作目录下的文本文件。path 相对工作目录；大文件用 offset/limit 分段读。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "工作目录内的相对路径"},
                "offset": {"type": "integer", "description": "按字符偏移，默认 0"},
                "limit": {"type": "integer", "description": "最多返回字符数，默认 20000，最大 60000"},
            },
            "required": ["path"],
        },
    },
}

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "写入工作目录下的文本文件：新建、覆盖或追加（append=true）。"
                       "会自动创建父目录。只允许写在工作目录内。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "工作目录内的相对路径"},
                "content": {"type": "string"},
                "append": {"type": "boolean", "description": "true 时追加，默认覆盖"},
            },
            "required": ["path", "content"],
        },
    },
}

EDIT_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "在工作目录下的文件里按精确文本替换。old 必须在文件中存在；"
                       "多处匹配时默认报错，all=true 才全部替换。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "工作目录内的相对路径"},
                "old": {"type": "string", "description": "要被替换的原文（精确匹配）"},
                "new": {"type": "string", "description": "替换后的文本；空字符串表示删除"},
                "all": {"type": "boolean", "description": "true 时替换全部匹配，默认只允许一处"},
            },
            "required": ["path", "old", "new"],
        },
    },
}

SEARCH_FILES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "在工作目录下搜索文本，返回文件路径与行号；用于查设定、数字、伏笔。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要搜索的文本"},
                "path": {"type": "string", "description": "搜索起点，相对工作目录，默认根目录"},
                "max_results": {"type": "integer", "description": "最多返回条数，默认 50"},
            },
            "required": ["query"],
        },
    },
}

MAKE_DIR_TOOL = {
    "type": "function",
    "function": {
        "name": "make_dir",
        "description": "在工作目录下新建目录（已存在则不动）。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "工作目录内的相对路径"},
            },
            "required": ["path"],
        },
    },
}

LIST_AUX_TOOL = {
    "type": "function",
    "function": {
        "name": "list_aux",
        "description": "列出 memory/aux/ 下你自建的记忆文件（只读）。path 相对于 aux/，默认根目录。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "aux/ 内的相对路径，默认根目录"},
            },
            "required": [],
        },
    },
}

READ_AUX_TOOL = {
    "type": "function",
    "function": {
        "name": "read_aux",
        "description": "读取 memory/aux/ 下的记忆文件。大文件用 offset/limit 分段读。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "aux/ 内的相对路径"},
                "offset": {"type": "integer", "description": "按字符偏移，默认 0"},
                "limit": {"type": "integer", "description": "最多返回字符数，默认 20000，最大 60000"},
            },
            "required": ["path"],
        },
    },
}

WRITE_AUX_TOOL = {
    "type": "function",
    "function": {
        "name": "write_aux",
        "description": "在 memory/aux/ 下新建、覆盖或追加（append=true）记忆文件；"
                       "自动创建父目录。只用于不适合放进 self/actions 的记忆。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "aux/ 内的相对路径"},
                "content": {"type": "string"},
                "append": {"type": "boolean", "description": "true 时追加，默认覆盖"},
            },
            "required": ["path", "content"],
        },
    },
}

EDIT_AUX_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_aux",
        "description": "按精确文本修改 memory/aux/ 下的记忆文件。old 必须存在；"
                       "多处匹配时默认报错，all=true 才全部替换。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "aux/ 内的相对路径"},
                "old": {"type": "string", "description": "要被替换的原文（精确匹配）"},
                "new": {"type": "string", "description": "替换后的文本；空字符串表示删除"},
                "all": {"type": "boolean", "description": "true 时替换全部匹配，默认只允许一处"},
            },
            "required": ["path", "old", "new"],
        },
    },
}

SEARCH_AUX_TOOL = {
    "type": "function",
    "function": {
        "name": "search_aux",
        "description": "在 memory/aux/ 下搜索文本，返回文件路径与行号。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要搜索的文本"},
                "path": {"type": "string", "description": "搜索起点，相对 aux/，默认根目录"},
                "max_results": {"type": "integer", "description": "最多返回条数，默认 50"},
            },
            "required": ["query"],
        },
    },
}

READ_MEMORY_DIALOGUE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_memory_dialogue",
        "description": "读取特定记忆块 ## 对话｜主意识→潜意识（主意识与潜意识之间的对话通道）。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

SEND_TO_SUBCONSCIOUS_TOOL = {
    "type": "function",
    "function": {
        "name": "send_to_subconscious",
        "description": "向特定记忆块 ## 对话｜主意识→潜意识 追加一条主意识消息（带时间）。"
                       "不要用 edit_memory 改这个块；其他记忆块不动。",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
}

REPLY_TO_MAIN_TOOL = {
    "type": "function",
    "function": {
        "name": "reply_to_main",
        "description": "向特定记忆块 ## 对话｜主意识→潜意识 追加一条潜意识回复（带时间）。"
                       "不要用 edit_memory 改这个块；其他记忆块不动。",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
}

ARRANGE_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "arrange_memory",
        "description": "调整 self/actions 的记忆块结构：rename 改名、delete 删块、move 移动（重排）。"
                       "只改标题/顺序/存在性，不改正文；对话块受保护。",
        "parameters": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "enum": [SELF, ACTIONS]},
                "action": {"type": "string", "enum": ["rename", "delete", "move"]},
                "old_head": {"type": "string", "description": "rename：原块标题（不含 ##）"},
                "new_head": {"type": "string", "description": "rename：新块标题（不含 ##）"},
                "heads": {"type": "array", "items": {"type": "string"},
                          "description": "delete：要删除的块标题"},
                "head": {"type": "string", "description": "move：要移动的块标题"},
                "before": {"type": "string", "description": "move：移到该块之前"},
                "after": {"type": "string", "description": "move：移到该块之后"},
            },
            "required": ["file", "action"],
        },
    },
}

MAIN_TOOLS = [READ_DIALOGUE_TOOL, READ_MEMORY_TOOL, LIST_MEMORY_TOOL,
              WRITE_MEMORY_TOOL, EDIT_MEMORY_TOOL,
              LIST_FILES_TOOL, READ_FILE_TOOL, WRITE_FILE_TOOL,
              EDIT_FILE_TOOL, SEARCH_FILES_TOOL, MAKE_DIR_TOOL,
              LIST_AUX_TOOL, READ_AUX_TOOL, WRITE_AUX_TOOL,
              EDIT_AUX_TOOL, SEARCH_AUX_TOOL,
              READ_MEMORY_DIALOGUE_TOOL, SEND_TO_SUBCONSCIOUS_TOOL,
              ARRANGE_MEMORY_TOOL]
MANAGER_TOOLS = [READ_DIALOGUE_TOOL, READ_MEMORY_TOOL, WRITE_MEMORY_TOOL,
                 EDIT_MEMORY_TOOL, APPEND_ACTIONS_COPY_TOOL,
                 READ_MEMORY_DIALOGUE_TOOL, REPLY_TO_MAIN_TOOL,
                 ARRANGE_MEMORY_TOOL]


# ---------------------------------------------------------------- 工具实现
def _read_dialogue(args):
    return dialogue_store.tool_read_dialogue(args)


_NAME_ALIASES = {
    "self": SELF, "self.md": SELF,
    "actions": ACTIONS, "actions.md": ACTIONS,
    "actions.copy": ACTIONS_COPY, "actions_copy": ACTIONS_COPY,
    "dialogue": DIALOGUE, "dialogue.ndjson": DIALOGUE,
    "user": USER, "user.md": USER,
}


def _normalize_name(name):
    return _NAME_ALIASES.get((name or "").strip().lower(), (name or "").strip().lower())


_EXTRA_MEMORY_BLOCKED = {"dist", "tasks", "main.cache", "__pycache__"}
_BINARY_EXT = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico",
    ".zip", ".7z", ".rar", ".tar", ".gz",
    ".mp4", ".mp3", ".wav", ".avi", ".mov",
    ".exe", ".dll", ".bin", ".pyc",
}
_MAX_EXTRA_BYTES = 5_000_000


def _extra_memory_path(name):
    raw = (name or "").strip().replace("\\", "/").lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts:
        return None, "路径为空"
    if any(p == ".." for p in parts):
        return None, "不允许越界路径：%s" % name
    if parts[0].startswith("_") or parts[0] in _EXTRA_MEMORY_BLOCKED:
        return None, "该目录是备份/缓存，不作为记忆读取：%s" % name
    root = os.path.realpath(MEM.base)
    target = os.path.realpath(os.path.join(root, *parts))
    try:
        if (os.path.commonpath([os.path.normcase(root), os.path.normcase(target)])
                != os.path.normcase(root)):
            return None, "不允许越界路径：%s" % name
    except ValueError:
        return None, "不允许越界路径：%s" % name
    canon = {os.path.normcase(os.path.realpath(p)): n for n, p in MEM.paths.items()}
    hit = canon.get(os.path.normcase(target))
    if hit == DIALOGUE:
        return None, "dialogue.ndjson 只能用 read_dialogue 读取。"
    if hit:
        return None, "这是记忆文件 %s，请直接用 name=%s 读取。" % (
            single_memory.FILE_NAMES[hit], hit)
    return target, None


def _read_memory(name, offset=0, limit=None, allow_extra=True):
    raw = (name or "").strip()
    key = _normalize_name(raw)
    if key in (SELF, ACTIONS, ACTIONS_COPY, USER):
        text = MEM.read(key)
        return text if text.strip() else "（%s 为空）" % single_memory.FILE_NAMES[key]
    if key == DIALOGUE:
        return "dialogue.ndjson 只能用 read_dialogue 读取。"
    if not allow_extra:
        return "潜意识只读核心记忆文件（self / actions / actions_copy / user）。"
    path, err = _extra_memory_path(raw)
    if err:
        return err
    if not os.path.isfile(path):
        return "不是可读文件：%s（目录请用 list_memory）" % raw
    if os.path.splitext(path)[1].lower() in _BINARY_EXT:
        return "不是文本文件，无法用 read_memory 读取：%s" % raw
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    if size > _MAX_EXTRA_BYTES:
        return "文件过大（%d B），read_memory 只读 5MB 以下的文本。" % size
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return "读取失败：%s" % exc
    try:
        offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        offset = 0
    try:
        limit = 20000 if limit is None else max(1, min(int(limit), 60000))
    except (TypeError, ValueError):
        limit = 20000
    chunk = text[offset:offset + limit]
    head = "文件：%s（共 %d 字符，本次 offset=%d, limit=%d）\n" % (
        raw, len(text), offset, limit)
    tail = ""
    if offset + limit < len(text):
        tail = "\n…（已截断；继续读用 offset=%d）" % (offset + limit)
    return head + chunk + tail


def _list_memory(dir_name=""):
    raw = (dir_name or "").strip().replace("\\", "/").lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return "不允许越界路径：%s" % dir_name
    root = os.path.realpath(MEM.base)
    target = os.path.realpath(os.path.join(root, *parts)) if parts else root
    try:
        if (os.path.commonpath([os.path.normcase(root), os.path.normcase(target)])
                != os.path.normcase(root)):
            return "不允许越界路径：%s" % dir_name
    except ValueError:
        return "不允许越界路径：%s" % dir_name
    if not os.path.isdir(target):
        return "不是目录：%s" % (dir_name or "（根）")
    lines = []
    for entry in sorted(os.listdir(target)):
        full = os.path.join(target, entry)
        rel = "/".join(parts + [entry])
        if not parts and (entry.startswith("_") or entry in _EXTRA_MEMORY_BLOCKED):
            continue
        if os.path.isdir(full):
            lines.append(rel + "/")
        else:
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            lines.append("%s  (%d B)" % (rel, size))
    if not lines:
        return "（空目录）"
    head = "memory/%s\n" % (("/".join(parts) + "/") if parts else "")
    note = ("\n读取用 read_memory(name=<相对路径>)；"
            "dialogue.ndjson 仍用 read_dialogue。")
    more = "\n…（只列前 200 项）" if len(lines) > 200 else ""
    return head + "\n".join(lines[:200]) + more + note


# ---------------------------------------------------------------- 辅助记忆（仅主意识）
def _aux_root():
    return os.path.join(MEM.base, "aux")


def _aux_path(path, must_exist=False):
    raw = (path or "").strip().replace("\\", "/").lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None, "不允许越界路径：%s" % path
    root = os.path.realpath(_aux_root())
    target = os.path.realpath(os.path.join(root, *parts)) if parts else root
    try:
        if (os.path.commonpath([os.path.normcase(root), os.path.normcase(target)])
                != os.path.normcase(root)):
            return None, "不允许越界路径：%s" % path
    except ValueError:
        return None, "不允许越界路径：%s" % path
    if must_exist and not os.path.exists(target):
        return None, "不存在：%s" % (raw or ".")
    return target, None


def _aux_rel(target):
    rel = os.path.relpath(target, os.path.realpath(_aux_root())).replace("\\", "/")
    return "aux" if rel == "." else "aux/" + rel


def _list_aux(path=""):
    target, err = _aux_path(path, must_exist=True)
    if err:
        if path in ("", ".") and not os.path.isdir(_aux_root()):
            return "（aux 为空）"
        return err
    if not os.path.isdir(target):
        return "不是目录：%s" % path
    lines = []
    for entry in sorted(os.listdir(target)):
        full = os.path.join(target, entry)
        rel = _aux_rel(full)
        if os.path.isdir(full):
            lines.append(rel + "/")
        else:
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            lines.append("%s  (%d B)" % (rel, size))
    if not lines:
        return "（aux 为空）"
    more = "\n…（只列前 200 项）" if len(lines) > 200 else ""
    return "\n".join(lines[:200]) + more


def _read_aux(path, offset=0, limit=None):
    target, err = _aux_path(path, must_exist=True)
    if err:
        return err
    if not os.path.isfile(target):
        return "不是可读文件：%s（目录用 list_aux）" % path
    if os.path.splitext(target)[1].lower() in _BINARY_EXT:
        return "不是文本文件：%s" % path
    try:
        size = os.path.getsize(target)
    except OSError:
        size = 0
    if size > _MAX_EXTRA_BYTES:
        return "文件过大（%d B），read_aux 只读 5MB 以下的文本。" % size
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return "读取失败：%s" % exc
    try:
        offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        offset = 0
    try:
        limit = 20000 if limit is None else max(1, min(int(limit), 60000))
    except (TypeError, ValueError):
        limit = 20000
    chunk = text[offset:offset + limit]
    head = "文件：%s（共 %d 字符，本次 offset=%d, limit=%d）\n" % (
        _aux_rel(target), len(text), offset, limit)
    tail = ""
    if offset + limit < len(text):
        tail = "\n…（已截断；继续读用 offset=%d）" % (offset + limit)
    return head + chunk + tail


def _write_aux(path, content, append=False):
    target, err = _aux_path(path)
    if err:
        return err
    if os.path.isdir(target):
        return "路径是目录：%s" % path
    content = content or ""
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "a" if append else "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    except OSError as exc:
        return "写入失败：%s" % exc
    return "已%s %s（%d 字符）" % ("追加" if append else "写入",
                                  _aux_rel(target), len(content))


def _edit_aux(path, old, new, replace_all=False):
    target, err = _aux_path(path, must_exist=True)
    if err:
        return err
    if not os.path.isfile(target):
        return "不是文件：%s" % path
    old = old or ""
    if not old:
        return "old 不能为空。"
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return "读取失败：%s" % exc
    count = text.count(old)
    if count == 0:
        return "未找到要替换的文本；文件未改。"
    if count > 1 and not replace_all:
        return "匹配到 %d 处；请提供更长的 old，或 all=true。" % count
    text = text.replace(old, new or "", -1 if replace_all else 1)
    try:
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    except OSError as exc:
        return "写入失败：%s" % exc
    return "已替换 %d 处：%s" % (count if replace_all else 1, _aux_rel(target))


def _search_aux(query, path="", max_results=50):
    query = (query or "").strip()
    if not query:
        return "query 不能为空。"
    target, err = _aux_path(path, must_exist=True)
    if err:
        if path in ("", ".") and not os.path.isdir(_aux_root()):
            return "没有找到：%s" % query
        return err
    if os.path.isfile(target):
        files = [target]
    else:
        files = []
        for root, dirs, names in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                files.append(os.path.join(root, name))
    hits = []
    truncated = False
    q = query.lower()
    try:
        max_results = max(1, min(int(max_results or 50), 200))
    except (TypeError, ValueError):
        max_results = 50
    for full in sorted(files):
        if len(hits) >= max_results:
            truncated = True
            break
        if os.path.splitext(full)[1].lower() in _BINARY_EXT:
            continue
        try:
            if os.path.getsize(full) > _MAX_EXTRA_BYTES:
                continue
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    if q in line.lower():
                        hits.append("%s:%d: %s" % (
                            _aux_rel(full), lineno, line.strip()[:200]))
                        if len(hits) >= max_results:
                            truncated = True
                            break
        except OSError:
            continue
        if truncated:
            break
    if not hits:
        return "没有找到：%s" % query
    return "\n".join(hits) + ("\n…（已截断）" if truncated else "")


# ---------------------------------------------------------------- 工作目录工具
def _workspace_path(path, must_exist=False):
    raw = (path or "").strip().replace("\\", "/").lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None, "不允许越界路径：%s" % path
    root = os.path.realpath(WORKSPACE)
    target = os.path.realpath(os.path.join(root, *parts)) if parts else root
    try:
        if (os.path.commonpath([os.path.normcase(root), os.path.normcase(target)])
                != os.path.normcase(root)):
            return None, "不允许越界路径：%s" % path
    except ValueError:
        return None, "不允许越界路径：%s" % path
    if must_exist and not os.path.exists(target):
        return None, "不存在：%s" % (raw or ".")
    return target, None


def _workspace_rel(target):
    return os.path.relpath(target, os.path.realpath(WORKSPACE)).replace("\\", "/")


def _list_files(path=""):
    target, err = _workspace_path(path, must_exist=True)
    if err:
        return err
    if not os.path.isdir(target):
        return "不是目录：%s" % (path or ".")
    lines = []
    for entry in sorted(os.listdir(target)):
        full = os.path.join(target, entry)
        rel = _workspace_rel(full)
        if os.path.isdir(full):
            lines.append(rel + "/")
        else:
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            lines.append("%s  (%d B)" % (rel, size))
    if not lines:
        return "（空目录）"
    more = "\n…（只列前 200 项）" if len(lines) > 200 else ""
    return "\n".join(lines[:200]) + more


def _read_file(path, offset=0, limit=None):
    target, err = _workspace_path(path, must_exist=True)
    if err:
        return err
    if not os.path.isfile(target):
        return "不是可读文件：%s（目录用 list_files）" % path
    if os.path.splitext(target)[1].lower() in _BINARY_EXT:
        return "不是文本文件：%s" % path
    try:
        size = os.path.getsize(target)
    except OSError:
        size = 0
    if size > _MAX_EXTRA_BYTES:
        return "文件过大（%d B），read_file 只读 5MB 以下的文本。" % size
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return "读取失败：%s" % exc
    try:
        offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        offset = 0
    try:
        limit = 20000 if limit is None else max(1, min(int(limit), 60000))
    except (TypeError, ValueError):
        limit = 20000
    chunk = text[offset:offset + limit]
    head = "文件：%s（共 %d 字符，本次 offset=%d, limit=%d）\n" % (
        _workspace_rel(target), len(text), offset, limit)
    tail = ""
    if offset + limit < len(text):
        tail = "\n…（已截断；继续读用 offset=%d）" % (offset + limit)
    return head + chunk + tail


def _write_file(path, content, append=False):
    target, err = _workspace_path(path)
    if err:
        return err
    if os.path.isdir(target):
        return "路径是目录：%s" % path
    content = content or ""
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "a" if append else "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    except OSError as exc:
        return "写入失败：%s" % exc
    return "已%s %s（%d 字符）" % ("追加" if append else "写入",
                                  _workspace_rel(target), len(content))


def _edit_file(path, old, new, replace_all=False):
    target, err = _workspace_path(path, must_exist=True)
    if err:
        return err
    if not os.path.isfile(target):
        return "不是文件：%s" % path
    old = old or ""
    if not old:
        return "old 不能为空。"
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return "读取失败：%s" % exc
    count = text.count(old)
    if count == 0:
        return "未找到要替换的文本；文件未改。"
    if count > 1 and not replace_all:
        return "匹配到 %d 处；请提供更长的 old，或 all=true。" % count
    text = text.replace(old, new or "", -1 if replace_all else 1)
    try:
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    except OSError as exc:
        return "写入失败：%s" % exc
    return "已替换 %d 处：%s" % (count if replace_all else 1, _workspace_rel(target))


def _search_files(query, path="", max_results=50):
    query = (query or "").strip()
    if not query:
        return "query 不能为空。"
    target, err = _workspace_path(path, must_exist=True)
    if err:
        return err
    if os.path.isfile(target):
        files = [target]
    else:
        files = []
        for root, dirs, names in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                files.append(os.path.join(root, name))
    hits = []
    truncated = False
    q = query.lower()
    try:
        max_results = max(1, min(int(max_results or 50), 200))
    except (TypeError, ValueError):
        max_results = 50
    for full in sorted(files):
        if len(hits) >= max_results:
            truncated = True
            break
        if os.path.splitext(full)[1].lower() in _BINARY_EXT:
            continue
        try:
            if os.path.getsize(full) > _MAX_EXTRA_BYTES:
                continue
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    if q in line.lower():
                        hits.append("%s:%d: %s" % (
                            _workspace_rel(full), lineno, line.strip()[:200]))
                        if len(hits) >= max_results:
                            truncated = True
                            break
        except OSError:
            continue
        if truncated:
            break
    if not hits:
        return "没有找到：%s" % query
    return "\n".join(hits) + ("\n…（已截断）" if truncated else "")


def _make_dir(path):
    target, err = _workspace_path(path)
    if err:
        return err
    try:
        os.makedirs(target, exist_ok=True)
    except OSError as exc:
        return "创建失败：%s" % exc
    return "已创建目录：%s" % _workspace_rel(target)


def _write_memory(name, content, append=False):
    name = _normalize_name(name)
    if name not in (SELF, ACTIONS):
        return "不可写：%s。只允许写 self.md 与 actions.md（name=self / actions）。" % name
    content = content or ""
    if len(content) > MEMORY_WRITE_MAX_CHARS:
        return "内容过大（%d 字符）；请用 edit_memory 分块修改。" % len(content)
    if name == ACTIONS and not append:
        _, old_blocks = _split_text_blocks(MEM.read(ACTIONS))
        old_map = {_norm_head(b["head"]): b for b in old_blocks}
        for head in (DIALOGUE_HEAD, DIALOGUE_HEAD_REPLY):
            old_block = old_map.get(head)
            if old_block and ("## " + head) not in content:
                content = (content.rstrip() + "\n\n## " + head + "\n"
                           + old_block["body"].strip("\n") + "\n")
    if append:
        MEM.append(name, ("\n\n" if MEM.read(name).strip() else "") + content.strip() + "\n")
        return "已追加到 %s（%d 字符）" % (single_memory.FILE_NAMES[name], len(content))
    MEM.write(name, content)
    return "已写入 %s（%d 字符）" % (single_memory.FILE_NAMES[name], len(content))


_BLOCK_HEAD_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")


def _split_text_blocks(text):
    """按 '## 标题' 切块；返回 (preamble, [{head, body}, ...])。"""
    matches = list(_BLOCK_HEAD_RE.finditer(text or ""))
    if not matches:
        return (text or "").rstrip(), []
    preamble = (text or "")[:matches[0].start()].rstrip()
    blocks = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks.append({"head": match.group(1).strip(),
                       "body": (text or "")[start:end].strip("\n")})
    return preamble, blocks


def _render_text_blocks(preamble, blocks):
    parts = []
    if preamble:
        parts.append(preamble.rstrip())
    for block in blocks:
        parts.append("## " + block["head"])
        if block["body"]:
            parts.append(block["body"].rstrip())
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def _norm_head(head):
    return (head or "").strip().lstrip("#").strip()


def _is_dialogue_head(head):
    return _norm_head(head) in (DIALOGUE_HEAD, DIALOGUE_HEAD_REPLY)


def _dialogue_block_body(head):
    _, blocks = _split_text_blocks(MEM.read(ACTIONS))
    for block in blocks:
        if _norm_head(block["head"]) == head:
            return block["body"].strip("\n")
    return ""


def _read_memory_dialogue():
    parts = []
    for head in (DIALOGUE_HEAD, DIALOGUE_HEAD_REPLY):
        body = _dialogue_block_body(head)
        parts.append("## %s\n%s" % (head, body if body else "（空）"))
    return "\n\n".join(parts)


def _append_memory_dialogue(role, content):
    content = (content or "").strip()
    if not content:
        return "内容为空，未写入。"
    head = DIALOGUE_HEAD_REPLY if role == "潜意识" else DIALOGUE_HEAD
    ts = dialogue_store.now_ts()
    # 防止消息里的 "## " 行被当成新的记忆块。
    content = re.sub(r"(?m)^##\s+", "> ## ", content)
    entry = "### %s · %s\n%s\n" % (role, ts, content)
    text = MEM.read(ACTIONS)
    preamble, blocks = _split_text_blocks(text)
    found = False
    for block in blocks:
        if _norm_head(block["head"]) == head:
            block["body"] = (block["body"].rstrip() + "\n\n" + entry).strip("\n")
            found = True
            break
    if not found:
        blocks.append({"head": head, "body": entry.strip("\n")})
    MEM.write(ACTIONS, _render_text_blocks(preamble, blocks))
    return "已写入对话块（%s · %s）" % (role, ts)


def _edit_memory(name, upserts=None, deletes=None):
    """块级修改：只提交新增/替换/删除的块，未提到的块保持原样。"""
    name = _normalize_name(name)
    if name not in (SELF, ACTIONS):
        return "不可编辑：%s。只允许编辑 self.md 与 actions.md。" % name
    items = upserts if isinstance(upserts, list) else []
    if any(_is_dialogue_head(h) for h in (deletes or [])):
        return "对话块受保护：不能删除；请用 reply_to_main / send_to_subconscious。"
    if any(_is_dialogue_head(item.get("head")) for item in items
           if isinstance(item, dict)):
        return "对话块受保护：不能整块改写；请用 reply_to_main / send_to_subconscious。"
    total_chars = sum(len(item.get("body") or "") for item in items
                      if isinstance(item, dict))
    if total_chars > MEMORY_EDIT_MAX_CHARS:
        return ("本次 edit_memory 提交过大（%d 字符）；请拆成多次，每次 1–2 个块。"
                % total_chars)
    old = MEM.read(name)
    preamble, blocks = _split_text_blocks(old)
    index = {block["head"]: i for i, block in enumerate(blocks)}
    ups = 0
    for item in (upserts or []):
        if not isinstance(item, dict):
            continue
        head = (item.get("head") or "").strip()
        if not head:
            continue
        body = item.get("body") or ""
        if head in index:
            blocks[index[head]]["body"] = body
        else:
            index[head] = len(blocks)
            blocks.append({"head": head, "body": body})
        ups += 1
    dels = 0
    for head in (deletes or []):
        head = (head or "").strip()
        if head in index:
            blocks[index[head]]["body"] = None
            dels += 1
    blocks = [block for block in blocks if block["body"] is not None]
    default_title = "# 自我" if name == SELF else "# 做过"
    MEM.write(name, _render_text_blocks(preamble or default_title, blocks))
    return "已编辑 %s：替换/新增 %d 块，删除 %d 块（现 %d 字符）" % (
        single_memory.FILE_NAMES[name], ups, dels, len(MEM.read(name)))


def _arrange_memory(file, action, old_head=None, new_head=None,
                    heads=None, head=None, before=None, after=None):
    name = _normalize_name(file)
    if name not in (SELF, ACTIONS):
        return "不可调整：%s。只允许 self.md 与 actions.md。" % name
    old = MEM.read(name)
    preamble, blocks = _split_text_blocks(old)
    action = (action or "").strip().lower()

    def positions(target):
        return [i for i, block in enumerate(blocks)
                if _norm_head(block["head"]) == target]

    if action == "rename":
        old_h, new_h = _norm_head(old_head), _norm_head(new_head)
        if not old_h or not new_h:
            return "rename 需要 old_head 与 new_head。"
        if _is_dialogue_head(old_h) or _is_dialogue_head(new_h):
            return "对话块受保护：不能改名。"
        idxs = positions(old_h)
        if not idxs:
            return "找不到块：%s" % old_h
        if len(idxs) > 1:
            return "标题重复 %d 处；先用 delete 清理，再 rename。" % len(idxs)
        if positions(new_h):
            return "新标题已存在：%s" % new_h
        blocks[idxs[0]]["head"] = new_h
    elif action == "delete":
        targets = [_norm_head(h) for h in (heads if isinstance(heads, list) else [])
                   if _norm_head(h)]
        if not targets:
            return "delete 需要 heads。"
        if any(_is_dialogue_head(h) for h in targets):
            return "对话块受保护：不能删除。"
        missing = [h for h in targets if not positions(h)]
        if missing:
            return "找不到块：%s" % ", ".join(missing)
        target_set = set(targets)
        blocks = [block for block in blocks
                  if _norm_head(block["head"]) not in target_set]
    elif action == "move":
        move_h = _norm_head(head)
        target_h = _norm_head(before or after)
        if not move_h or not target_h:
            return "move 需要 head，以及 before 或 after。"
        if bool(before) == bool(after):
            return "before 与 after 只能给一个。"
        if _is_dialogue_head(move_h) or _is_dialogue_head(target_h):
            return "对话块受保护：不能移动。"
        idxs = positions(move_h)
        if not idxs:
            return "找不到块：%s" % move_h
        if len(idxs) > 1:
            return "标题重复 %d 处；先处理重复再移动。" % len(idxs)
        if not positions(target_h):
            return "找不到目标块：%s" % target_h
        if move_h == target_h:
            return "不能移到自身。"
        block = blocks.pop(idxs[0])
        target_idx = positions(target_h)[0]
        pos = target_idx if before else target_idx + 1
        blocks.insert(pos, block)
    else:
        return "未知 action：%s（rename / delete / move）" % action
    MEM.write(name, _render_text_blocks(preamble, blocks))
    return "已调整 %s：%s（现 %d 块）" % (
        single_memory.FILE_NAMES[name], action, len(blocks))


def exec_main_tool(name, args):
    try:
        if name == "read_dialogue":
            return _read_dialogue(args)
        if name == "read_memory":
            return _read_memory(args.get("name", ""), args.get("offset", 0),
                                args.get("limit"))
        if name == "list_memory":
            return _list_memory(args.get("dir", ""))
        if name == "write_memory":
            return _write_memory(args.get("name", ""), args.get("content", ""),
                                 bool(args.get("append", False)))
        if name == "edit_memory":
            return _edit_memory(args.get("file", ""), args.get("upserts"),
                                args.get("deletes"))
        if name == "list_files":
            return _list_files(args.get("path", ""))
        if name == "read_file":
            return _read_file(args.get("path", ""), args.get("offset", 0),
                              args.get("limit"))
        if name == "write_file":
            return _write_file(args.get("path", ""), args.get("content", ""),
                               bool(args.get("append", False)))
        if name == "edit_file":
            return _edit_file(args.get("path", ""), args.get("old", ""),
                              args.get("new", ""), bool(args.get("all", False)))
        if name == "search_files":
            return _search_files(args.get("query", ""), args.get("path", ""),
                                 args.get("max_results", 50))
        if name == "make_dir":
            return _make_dir(args.get("path", ""))
        if name == "list_aux":
            return _list_aux(args.get("path", ""))
        if name == "read_aux":
            return _read_aux(args.get("path", ""), args.get("offset", 0),
                             args.get("limit"))
        if name == "write_aux":
            return _write_aux(args.get("path", ""), args.get("content", ""),
                              bool(args.get("append", False)))
        if name == "edit_aux":
            return _edit_aux(args.get("path", ""), args.get("old", ""),
                             args.get("new", ""), bool(args.get("all", False)))
        if name == "search_aux":
            return _search_aux(args.get("query", ""), args.get("path", ""),
                               args.get("max_results", 50))
        if name == "read_memory_dialogue":
            return _read_memory_dialogue()
        if name == "send_to_subconscious":
            return _append_memory_dialogue("主意识", args.get("content", ""))
        if name == "arrange_memory":
            return _arrange_memory(args.get("file", ""), args.get("action", ""),
                                   args.get("old_head"), args.get("new_head"),
                                   args.get("heads"), args.get("head"),
                                   args.get("before"), args.get("after"))
        return "未知工具：%s" % name
    except Exception as exc:
        return "工具执行失败：%s: %s" % (type(exc).__name__, exc)


def exec_manager_tool(name, args, ts):
    try:
        if name == "read_dialogue":
            return _read_dialogue(args)
        if name == "read_memory":
            return _read_memory(args.get("name", ""), args.get("offset", 0),
                                args.get("limit"), allow_extra=False)
        if name == "write_memory":
            return _write_memory(args.get("name", ""), args.get("content", ""),
                                 bool(args.get("append", False)))
        if name == "edit_memory":
            return _edit_memory(args.get("file", ""), args.get("upserts"),
                                args.get("deletes"))
        if name == "append_actions_copy":
            entry = MEM.append_actions_copy(args.get("content", ""), ts=ts)
            if not entry:
                return "内容为空，未写入。"
            return "已追加客观记录 %s（%s）" % (entry["id"], entry["ts"])
        if name == "read_memory_dialogue":
            return _read_memory_dialogue()
        if name == "reply_to_main":
            return _append_memory_dialogue("潜意识", args.get("content", ""))
        if name == "arrange_memory":
            return _arrange_memory(args.get("file", ""), args.get("action", ""),
                                   args.get("old_head"), args.get("new_head"),
                                   args.get("heads"), args.get("head"),
                                   args.get("before"), args.get("after"))
        return "未知工具：%s" % name
    except Exception as exc:
        return "工具执行失败：%s: %s" % (type(exc).__name__, exc)


# ---------------------------------------------------------------- 客户端
def _client(api_key, role, timeout=None):
    kwargs = {
        "api_key": api_key,
        "base_url": stream_proxy_base_url(),
        "default_headers": {"X-V6-Role": role},
    }
    if timeout:
        kwargs["timeout"] = timeout
    return OpenAI(**kwargs)


def stream_proxy_base_url():
    import stream_proxy
    return stream_proxy.base_url()


def load_key(path=None):
    """优先读环境变量 DEEPSEEK_API_KEY；没有则从本地 API keys.txt 取第一把 sk- Key。"""
    env = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if env:
        return env
    path = path or os.path.join(ROOT, "API keys.txt")
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return ""
    found = re.findall(r"sk-[A-Za-z0-9_\-]{16,}", text)
    return found[0] if found else ""


# ---------------------------------------------------------------- 主意识激活
def _stream_main(client, messages, model, effort):
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=MAIN_TOOLS,
        tool_choice="auto",
        reasoning_effort=effort,
        extra_body={"thinking": {"type": "enabled"}},
        stream=True,
    )
    chunks, thoughts = [], []
    calls = {}
    for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            thoughts.append(reasoning)
            yield ("reasoning", reasoning)
        content = getattr(delta, "content", None)
        if content:
            chunks.append(content)
            yield ("delta", content)
        for tc in (getattr(delta, "tool_calls", None) or []):
            slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            fn = getattr(tc, "function", None)
            if fn is not None:
                if fn.name:
                    slot["name"] = fn.name
                if fn.arguments:
                    slot["arguments"] += fn.arguments
    ordered = [calls[i] for i in sorted(calls)]
    tool_calls = [
        {"id": c["id"] or "call_%d" % i,
         "type": "function",
         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
        for i, c in enumerate(ordered)
    ]
    yield ("final", ("".join(chunks), "".join(thoughts), tool_calls))


def run_main(client, user_input, model, effort):
    """主意识 ReAct 循环；yield 事件，最后 yield main_final。"""
    messages = build_main_messages(user_input)
    answer = ""
    parts = []
    completed = False
    for step in range(1, MAIN_MAX_STEPS + 1):
        text = ""
        thoughts = ""
        calls = []
        try:
            for kind, payload in _stream_main(client, messages, model, effort):
                if kind == "delta":
                    text += payload
                    yield {"type": "delta", "text": payload}
                elif kind == "reasoning":
                    yield {"type": "reasoning", "text": payload}
                else:
                    text, thoughts, calls = payload
        except Exception as exc:
            yield {"type": "error",
                   "text": "主意识调用失败：%s: %s" % (type(exc).__name__, exc)}
            return

        step_text = (text or "").strip()
        if step_text:
            parts.append(step_text)

        if not calls:
            # 用户看到的是整轮所有可见文本；带工具步骤的文本也是正文的一部分。
            answer = "\n\n".join(parts).strip()
            completed = True
            break

        assistant_msg = {"role": "assistant", "content": text or None,
                         "tool_calls": calls}
        if thoughts:
            assistant_msg["reasoning_content"] = thoughts
        messages.append(assistant_msg)

        for tc in calls:
            fn = tc["function"]
            try:
                args = json.loads(fn["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("参数不是对象")
            except ValueError as exc:
                result = "参数解析失败：%s；原始参数：%s" % (exc, fn["arguments"][:300])
                args = {}
            else:
                result = exec_main_tool(fn["name"], args)
            yield {"type": "tool", "name": fn["name"], "args": args,
                   "result": str(result)[:2000]}
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": str(result)})

    if not completed:
        yield {"type": "error", "text": "主意识超过最大步数（%d），本轮未完成。" % MAIN_MAX_STEPS}
        return
    if not answer:
        answer = "（本轮没有产生最终回答）"
    yield {"type": "main_final", "text": answer}


# ---------------------------------------------------------------- 潜意识激活
def _manager_call(client, messages, model, max_tokens=MANAGER_MAX_TOKENS):
    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=MANAGER_TOOLS,
        tool_choice="auto",
        reasoning_effort=MANAGER_EFFORT,
        extra_body={"thinking": {"type": "enabled"}},
        max_tokens=max_tokens,
        stream=False,
    )


def run_manager(client, start_ts, end_ts, model):
    """潜意识工具循环；静默执行，返回最终文本（不展示给用户）。"""
    messages = build_manager_messages(start_ts, end_ts)
    raised_budget = False
    for step in range(1, MANAGER_MAX_STEPS + 1):
        retries = 0
        budget = MANAGER_RETRY_MAX_TOKENS if raised_budget else MANAGER_MAX_TOKENS
        while True:
            try:
                resp = _manager_call(client, messages, model, budget)
            except Exception as exc:
                raise RuntimeError("潜意识调用失败：%s: %s" % (type(exc).__name__, exc))
            if not getattr(resp, "choices", None):
                raise RuntimeError("潜意识返回空响应")
            choice = resp.choices[0]
            if getattr(choice, "finish_reason", None) != "length":
                break
            if retries >= MANAGER_TRUNCATION_RETRIES:
                usage = getattr(resp, "usage", None)
                raise RuntimeError(
                    "潜意识输出被截断（finish_reason=length），本轮不写盘；usage=%s"
                    % usage)
            retries += 1
            raised_budget = True
            budget = MANAGER_RETRY_MAX_TOKENS
            messages.append({"role": "user", "content": (
                "[控制器 · 输出被截断 %d/%d]\n"
                "上一次输出超过长度上限，未执行、未写盘。请把修补拆小："
                "只提交 1–2 个 edit_memory 块，或一个块的小范围替换；"
                "不要整文件重写，不要长解释。先完成最小一步，"
                "剩余内容留到下一次工具调用。")
                % (retries, MANAGER_TRUNCATION_RETRIES)})
        msg = choice.message
        content = getattr(msg, "content", "") or ""
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            return content
        assistant = {"role": "assistant", "content": content or None}
        calls = []
        for tc in tool_calls:
            calls.append({
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name,
                             "arguments": tc.function.arguments or "{}"},
            })
        assistant["tool_calls"] = calls
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            assistant["reasoning_content"] = reasoning
        messages.append(assistant)
        for tc in calls:
            fn = tc["function"]
            try:
                args = json.loads(fn["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("参数不是对象")
            except ValueError as exc:
                result = "参数解析失败：%s" % exc
            else:
                result = exec_manager_tool(fn["name"], args, start_ts)
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": str(result)})
    raise RuntimeError("潜意识超过最大步数（%d）" % MANAGER_MAX_STEPS)


# ---------------------------------------------------------------- 一轮
def _run_turn_inner(user_input, api_key, model, effort, client_factory):
    MEM.ensure_files()
    turn_ts = dialogue_store.now_ts()

    try:
        MEM.append_dialogue("user", user_input, ts=turn_ts)
    except OSError as exc:
        yield {"type": "error", "text": "用户消息未能写入 dialogue：%s" % exc}
    try:
        MEM.append_user_word(user_input)
    except OSError as exc:
        yield {"type": "error", "text": "用户原话未能写入 user.md：%s" % exc}

    main_client = (client_factory(api_key, "main") if client_factory
                   else _client(api_key, "main"))
    answer = ""
    main_failed = False
    for ev in run_main(main_client, user_input, model, effort):
        if ev["type"] == "main_final":
            answer = ev["text"]
        elif ev["type"] == "error":
            main_failed = True
            yield ev
        else:
            yield ev
    if main_failed:
        yield {"type": "turn_closed", "status": "main_error"}
        return
    if not answer:
        answer = "（本轮没有产生最终回答）"

    answer_ts = dialogue_store.now_ts()
    try:
        MEM.append_dialogue("assistant", answer, ts=answer_ts)
    except OSError as exc:
        yield {"type": "error", "text": "主意识回复未能写入 dialogue：%s" % exc}

    yield {"type": "done", "text": answer}

    # 潜意识：严格隔离上下文，同步归档；失败回滚到主意识结束后的状态。
    yield {"type": "manager", "state": "started"}
    snapshot = MEM.snapshot()
    try:
        manager_client = (client_factory(api_key, "manager") if client_factory
                          else _client(api_key, "manager", timeout=MANAGER_TIMEOUT_SEC))
        run_manager(manager_client, turn_ts, answer_ts, model)
        yield {"type": "manager", "state": "done"}
        yield {"type": "turn_closed", "status": "done"}
    except Exception as exc:
        MEM.restore(snapshot)
        yield {"type": "manager", "state": "error",
               "text": "潜意识归档失败：%s" % exc}
        yield {"type": "turn_closed", "status": "archive_error"}


def run_turn(user_input, api_key=None, model=MODEL_DEFAULT,
             effort=DEFAULT_EFFORT, client_factory=None):
    """对外入口：一轮完整生命周期串行；归档结束才释放下一轮。"""
    TURN_LOCK.acquire()
    try:
        api_key = api_key or load_key()
        if not api_key:
            yield {"type": "error", "text": "缺少 API Key"}
            yield {"type": "turn_closed", "status": "error"}
            return
        yield from _run_turn_inner(user_input, api_key, model, effort, client_factory)
    finally:
        TURN_LOCK.release()
