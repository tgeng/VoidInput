# AGENTS.md — 忘筌（VoidInput）项目接手指南

在开始修改或扩展本仓库前，请先完整阅读 [`docs/DESIGN_AND_MOTIVATION.md`](docs/DESIGN_AND_MOTIVATION.md) 和 [`README.md`](README.md)。

## 项目定位
**忘筌（VoidInput）** 是一个后 LLM 时代的 Chrome Manifest V3 输入法原型：面向中文母语且高频中英混输的小鹤双拼用户，追求**「类英文直接上屏 + 静默拼写/语义自愈、选词完全移出 Happy Path」**的体验。

## 必须坚守的核心原则（红线）
1. **零选词框默认体验**：Happy Path 绝不弹出浮动选词窗口；仅在光标移入 `uncertain` 词组时浮现非抢焦点的 1% 微调条。
2. **原生光标神圣不可侵犯**：严禁对 `ArrowLeft` / `ArrowRight` 调用 `preventDefault()`；多行编辑器中严禁拦截裸 `ArrowUp` / `ArrowDown`（多行微调走 `Alt+↑/↓`）。
3. **单网页 / 独立 PWA 独立状态 + 光标伴随微提示**：激活状态按 `AppScopeKey`（`pwa://...` / 多应用路径 / `origin`）隔离并持久化，不挂网页悬浮条，仅通过 `#top-layer` 光标呼吸微提示反馈状态；密码框与终端容器自动 `🔒 EN` 临时旁路。
4. **Out-of-Band + 0% 幻觉**：大模型（Chrome Built-in AI / Ollama）只能在后台异步重排，绝不阻塞按键；任何 `RescorePatch` 必须严格落在 `segment.alternatives` 内且跳过 `userLocked` 分词。
5. **零 DOM 污染**：不确定分词的下划线必须使用 `CSS.highlights` API，严禁向宿主富文本编辑器插入自定义 `<span>`。

## 常用开发与验证命令
```bash
npm install
npm run build        # 生成词典 + PNG 图标 + esbuild 打包至 dist/
npm run typecheck    # tsc --noEmit（要求 0 errors）
npm test             # vitest run（当前 4 个测试文件共 66 项测试）
```

## 关键目录入口
- 共享契约：`src/shared/types.ts`、`src/shared/messages.ts`、`src/shared/constants.ts`、`src/shared/storage.ts`
- Layer 0 网页上下文与热词：`src/context/extractor.ts`
- Layer 1 小鹤映射、拼写纠错与联合解码：`src/core/xiaohe.ts`、`src/core/spell-correct.ts`、`src/core/decoder.ts`
- Layer 2 异步小模型与启发式重排：`src/ai/prompt.ts`、`src/ai/rescorer.ts`、`src/ai/heuristic-rescorer.ts`、`src/background/service-worker.ts`
- Layer 3 编辑器适配、状态机、光标提示与主控：`src/content/state.ts`、`src/content/caret-indicator.ts`、`src/content/editor-adapter.ts`、`src/content/reselect-bar.ts`、`src/content/controller.ts`
- 本地测试场：`playground/index.html`
