# AGENTS.md — 忘筌（VoidInput）项目接手指南

在开始修改或扩展本仓库前，请先完整阅读 [`docs/DESIGN_AND_MOTIVATION.md`](docs/DESIGN_AND_MOTIVATION.md) 和 [`README.md`](README.md)。

## 项目定位
**忘筌（VoidInput）** 是一个后 LLM 时代的 Chrome Manifest V3 输入法原型：面向中文母语且高频中英混输的小鹤双拼用户，追求**「类英文直接上屏 + 静默拼写/语义自愈、选词完全移出 Happy Path」**的体验。

## 必须坚守的核心原则（红线）
1. **零选词框默认体验 + 置信度门控**：Happy Path 绝不弹出浮动选词窗口；高置信词不自动弹窗、不画下划线；仅光标横向移入/点击 `uncertain` 词组时自动浮现原地叠加单字老虎机滚轮，用户可随时按自定义快捷键（默认轻按 `Shift`，切换开关默认 `Ctrl+Space`）强制弹出光标前单字的候选滚轮并动态联动调整前后文。
2. **原生光标神圣不可侵犯**：严禁对 `ArrowLeft` / `ArrowRight` 调用 `preventDefault()`；选词菜单未打开时严禁拦截裸 `ArrowUp` / `ArrowDown`（且多行竖向翻行不自动弹窗）；菜单打开后支持裸 `↑/↓` 实时原地预览，移开光标自动确认并锁定，按 `Esc` 撤销预览并关闭。
3. **单网页 / 独立 PWA 独立状态 + 光标伴随微提示**：激活状态按 `AppScopeKey`（`pwa://...` / 多应用路径 / `origin`）隔离并持久化，不挂网页悬浮条，仅通过 `#top-layer` 光标呼吸微提示反馈状态；密码框与终端容器自动 `🔒 EN` 临时旁路。
4. **Out-of-Band + 0% 幻觉**：大模型（Chrome Built-in AI / 本地 OpenJev / Ollama）只能在后台异步重排，绝不阻塞按键；任何 `RescorePatch` 必须严格落在 `segment.alternatives` 内且跳过 `userLocked` 分词。
5. **零 DOM 污染**：不确定分词的下划线必须使用 `CSS.highlights` API，严禁向宿主富文本编辑器插入自定义 `<span>`。

## 常用开发与验证命令
```bash
npm install
npm run build        # 生成词典 + PNG 图标 + esbuild 打包至 dist/
npm run typecheck    # tsc --noEmit（要求 0 errors）
npm test             # vitest run（当前 7 个测试文件共 102 项测试）
npm run eval:en      # 纯英文与 typo E2E 击键基准评估（95 条场景 + 8 条 Backspace）
npm run eval:mixed   # 中英混输与小鹤连打 E2E 基准评估（59 条场景 + 6 条 Backspace）
npm run eval:coding  # 数字/小数点/括号/反引号与 Coding 场景 E2E 评估（32 条场景）
npm run eval:all     # 全量 186 句 + 14 条 Backspace E2E 评估
npm run openjev:serve # 启动本地 OpenJev System One 概率直读服务（Qwen2.5-0.5B，默认 127.0.0.1:8765）
npm run eval:openjev # 60 句完全未见 Holdout 集消融评估（Layer 1 vs Heuristic vs OpenJev）
```

## 关键目录入口
- 共享契约：`src/shared/types.ts`、`src/shared/messages.ts`、`src/shared/constants.ts`、`src/shared/storage.ts`
- Layer 0 网页上下文与热词：`src/context/extractor.ts`
- Layer 1 小鹤映射、Bigram 搭配、用户自学习、拼写纠错与联合解码：`src/core/xiaohe.ts`、`src/core/bigram.ts`、`src/core/user-lexicon.ts`、`src/core/spell-correct.ts`、`src/core/decoder.ts`
- Layer 2 异步小模型（Chrome Built-in / OpenJev / Ollama）与启发式重排：`src/ai/prompt.ts`、`src/ai/openjev.ts`、`src/ai/rescorer.ts`、`src/ai/heuristic-rescorer.ts`、`src/background/service-worker.ts`、`scripts/openjev-server.py`
- Layer 3 编辑器适配、状态机、光标提示、竖排候选与主控：`src/content/state.ts`、`src/content/caret-indicator.ts`、`src/content/editor-adapter.ts`、`src/content/reselect-bar.ts`、`src/content/controller.ts`
- 本地测试场：`playground/index.html`
