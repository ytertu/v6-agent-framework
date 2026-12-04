# V6.0

一个可本地运行的对话智能体框架。

> 实验性项目，按现状提供，不提供任何担保；使用风险自负。

## 目录

```text
app.py
single_controller.py
single_memory.py
dialogue_store.py
stream_proxy.py
prompts/
  main_prompt.txt
  manager_prompt.txt
memory/
tests/
requirements.txt
```

## 快速开始

要求：Python 3.10+，一个 DeepSeek 兼容的 API Key。

```bash
pip install -r requirements.txt
```

设置 Key（二选一）：

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY="sk-..."
# macOS / Linux
export DEEPSEEK_API_KEY="sk-..."
```

或在项目根目录创建 `API keys.txt`，写入以 `sk-` 开头的 Key（该文件已被 `.gitignore` 排除）。

启动：

```bash
streamlit run app.py
```

打开 http://localhost:8501，在侧栏填入 Key，直接对话。

## 自检

```bash
python tests/selftest_single_memory.py
python tests/selftest_single_controller.py
```

两个自检都使用假客户端，不调用真实 API，不产生费用。

## 隐私与安全

- `memory/` 下的文件会包含真实对话与个人信息，已在 `.gitignore` 中排除；不要提交。
- `API keys.txt`、`.env`、`captures/` 同样被排除。不要把 Key 写进代码或 README。
- `stream_proxy.py` 会把 API 响应录到 `captures/`，其中可能包含对话内容；发布或分享前请清空。
- 界面里的“清空记忆”会清空记忆文件，不可恢复；谨慎使用。

## 许可证

MIT。见 `LICENSE`。
