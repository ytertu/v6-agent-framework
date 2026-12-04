# -*- coding: utf-8 -*-
"""V6.0 单模型架构 · Streamlit 前端。

一轮两次激活：主意识对话 -> 潜意识归档。
聊天历史只给人看；模型上下文只来自五类记忆文件。
"""

import os

import streamlit as st

import single_controller
import single_memory

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_FILE = os.path.join(ROOT_DIR, "API keys.txt")
MEM = single_memory.MEM

st.set_page_config(page_title="V6.0 单模型·主意识/潜意识", page_icon="◉", layout="wide")
MEM.ensure_files()

if "history" not in st.session_state:
    st.session_state.history = []


def _read_key():
    return single_controller.load_key(KEYS_FILE)


_default_key = st.session_state.get("api_key") or _read_key()


# ---------------------------------------------------------------- 侧边栏
with st.sidebar:
    st.markdown("## ◉ V6.0 · 单模型")
    st.caption("主意识对话 · 潜意识归档 · 同一模型两次激活")

    api_key = st.text_input("API Key", type="password", value=_default_key,
                            placeholder="sk-…", key="api_key_input")
    st.session_state["api_key"] = api_key.strip()

    model = st.selectbox("模型", ["deepseek-flash", "deepseek-v4-pro"], index=0)
    effort = st.selectbox("主意识思考强度", ["low", "high", "max"], index=1)

    st.divider()
    st.markdown("#### 记忆文件")
    for name, size, mtime in MEM.status():
        st.caption("%s　%s B　%s" % (name, size, mtime))
    st.caption("冷启动：%s" % ("是" if MEM.cold_start() else "否"))

    with st.expander("查看记忆"):
        t1, t2, t3, t4, t5 = st.tabs(["self", "actions", "actions.copy", "user", "dialogue"])
        with t1:
            st.caption("主观：我是谁、语气、边界、感受、对用户的印象。主意识可写。")
            st.markdown(MEM.read(single_memory.SELF) or "（空）")
        with t2:
            st.caption("主观：我的认知、我的所作所为、我认可的信息。主意识可写。")
            st.markdown(MEM.read(single_memory.ACTIONS) or "（空）")
        with t3:
            st.caption("客观：做过什么的记录；潜意识整理，带时间戳；主意识只读。")
            st.code(MEM.read(single_memory.ACTIONS_COPY) or "（空）", language="text")
        with t4:
            st.caption("客观：用户原话；只读。")
            st.code(MEM.read(single_memory.USER) or "（空）", language="text")
        with t5:
            st.caption("客观：用户与主意识可见输出；只经 read_dialogue 读取。")
            tail = MEM.read(single_memory.DIALOGUE).splitlines()[-20:]
            st.code("\n".join(tail) if tail else "（空）", language="json")

    st.divider()
    if st.button("清屏（只清界面）", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    with st.expander("危险操作"):
        confirm = st.checkbox("我确认要清空五类记忆文件")
        if st.button("清空记忆", disabled=not confirm, use_container_width=True):
            MEM.reset()
            st.success("已清空 self / actions / actions.copy / dialogue / user。")
            st.rerun()


# ---------------------------------------------------------------- 主界面
st.title("◉ V6.0 单模型 · 主意识 / 潜意识")
st.caption("每轮：主意识读写 self/actions 并回答 -> 潜意识修补记忆、归档 actions.copy。"
           "聊天历史不进入模型上下文。")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("下达指令")

if prompt:
    key = (st.session_state.get("api_key") or "").strip()
    if not key:
        st.warning("先在左侧填入 API Key。")
        st.stop()

    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stat = st.empty()
        body = st.empty()
        think_slot = st.empty()
        trace = st.expander("工具轨迹", expanded=False)
        traces = []

        acc = ""
        think = ""
        last_body = 0
        last_tick = 0
        committed = False

        for ev in single_controller.run_turn(prompt, api_key=key, model=model, effort=effort):
            kind = ev["type"]

            if kind == "reasoning":
                think += ev["text"]
                if len(think) - last_tick >= 80:
                    last_tick = len(think)
                    think_slot.markdown("`思考中` · **%d** 字" % len(think))

            elif kind == "delta":
                acc += ev["text"]
                if len(acc) - last_body >= 60:
                    last_body = len(acc)
                    body.markdown(acc + " ▌")

            elif kind == "tool":
                traces.append("**▶ %s**\n```json\n%s\n```\n↳ %s"
                              % (ev["name"], ev["args"], str(ev["result"])[:800]))
                trace.markdown("\n\n".join(traces))

            elif kind == "manager":
                state = ev.get("state")
                if state == "started":
                    stat.caption("潜意识归档中……")
                elif state == "done":
                    stat.caption("潜意识归档完成。")
                elif state == "error":
                    st.error(ev.get("text") or "潜意识归档失败")

            elif kind == "turn_closed":
                stat.caption("本轮结束：%s" % ev.get("status"))

            elif kind == "error":
                st.error(ev["text"])

            elif kind == "done":
                acc = ev.get("text") or acc
                # 主意识输出完成即刻落屏，不等潜意识归档结束。
                body.markdown(acc if acc else "（无输出）")
                if not committed:
                    st.session_state.history.append({"role": "assistant", "content": acc})
                    committed = True

        if think:
            with think_slot.container():
                with st.expander("思考过程 · %d 字" % len(think), expanded=False):
                    st.markdown(think)
        else:
            think_slot.empty()

        body.markdown(acc if acc else "（无输出）")

    if not committed:
        st.session_state.history.append({"role": "assistant", "content": acc})
