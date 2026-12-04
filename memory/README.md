# memory/

运行时在这里生成五类记忆文件：

- `self.md`
- `actions.md`
- `actions.copy`
- `dialogue.ndjson`
- `user.md`

它们会包含真实对话与个人信息，已在 `.gitignore` 中排除，不要提交。  
首次启动时 `single_memory.ensure_files()` 会自动创建空文件。
