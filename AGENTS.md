# AGENTS.md — 忘筌（VoidInput）项目接手指南

在开始修改或扩展本仓库前，请先完整阅读 [`docs/DESIGN_AND_MOTIVATION.md`](docs/DESIGN_AND_MOTIVATION.md) 和 [`README.md`](README.md)。

## 项目定位
**忘筌（VoidInput）** 是一个后 LLM 时代的跨平台输入法（**Chrome Manifest V3 扩展 + 独立 Web Demo + Android 原生 IME**）：面向中文母语且高频中英混输的用户（支持小鹤/自然码/微软/搜狗/智能 ABC/紫光双拼及全拼），追求**「类英文直接上屏 + 静默拼写/语义自愈、选词完全移出 Happy Path」**的体验。

## 必须坚守的核心原则（红线）
1. **零选词框默认体验 + 置信度门控**：Happy Path 绝不弹出浮动选词窗口；高置信词不自动弹窗、不画下划线；Chrome 端仅点击 `uncertain` 词组或按快捷键（默认轻按 `Shift`，切换开关默认 `Ctrl+Space`）时浮现原地单字老虎机滚轮；Android 端取消键盘顶部候选条，改用双点/触控板框选触发**蜂巢径向选词（Honeycomb）**，且手动选定的字必须永久 `userLocked`、后续任何编辑或 AI 重排不得改回。
2. **原生光标神圣不可侵犯**：Chrome 端严禁对 `ArrowLeft` / `ArrowRight` 调用 `preventDefault()`，选词菜单未打开时严禁拦截裸 `ArrowUp` / `ArrowDown`；Android 端滑动触控板移动光标严禁发送会触发 `ViewRootImpl.focusSearch` 导致焦点逃逸与键盘隐藏的越界 `KEYCODE_DPAD_*`。
3. **单网页 / 独立 PWA 独立状态 + 光标伴随微提示**：Chrome 激活状态按 `AppScopeKey`（`pwa://...` / 多应用路径 / `origin`）隔离并持久化，不挂网页悬浮条，仅通过 `#top-layer` 光标呼吸微提示反馈状态；密码框与终端容器自动 `🔒 EN` 临时旁路。
4. **Out-of-Band + 0% 幻觉**：大模型（Chrome Built-in AI / 本地 OpenJev `llama.cpp` JNI / 远端 OpenJev / Ollama）只能在后台异步重排，绝不阻塞按键；任何 `RescorePatch` 必须严格落在 `segment.alternatives` 内且跳过 `userLocked` 分词。
5. **零 DOM 污染 / 官方 API 红线**：Chrome 端不确定分词下划线必须使用 `CSS.highlights` API，严禁向宿主富文本编辑器插入自定义 `<span>`；Android 端文本几何测量与光标伺服必须 100% 仅使用官方 `InputConnection` + `CursorAnchorInfo` API，严禁引入 Accessibility Service 或私有隐藏 API hack。

## 关键架构约定与防踩坑备忘

### 1. 解码核心与多端共享（Layer 1）
- **双端同核**：Android 端通过 QuickJS 嵌入式运行时直接运行同一套 TypeScript 核心（`src/android/engine-entry.ts` → `android/app/src/main/assets/voidinput-core.js`，配合 QuickJS 预编译字节码缓存 `.qjsbc`）。
- **零拷贝原生二元/三元语言模型（Android）**：`scripts/build-android-core.mjs` 会将 5.6 MB `bigramPack` 从 `android/app/src/main/assets/lexicon.json` 剥离，编译为二进制 `voidinput-lm.bin`，由 C++17 `mmap` JNI（`android/app/src/main/cpp/voidinput_lm_jni.cpp`）提供 O(log N) 查询，与 JS 端通过 `tests/statistical-lm.test.ts` 保持位级一致。
- **Layer 1 热路径性能约束**：
  - 严禁在 `solveMixedTokenHypothesis` 内层 DP 循环中调用 `getCompositional2CharCandidates`（会引发单键上万次跨 JNI 查表抖动）；它只能在胜出路径回溯阶段调用，并受 `compositionalPairPoolCache`（512 项 LRU，尾部扫描 16×16）缓存保护。
  - `src/core/spatial-decoder.ts` 对长键流（> 16 键）仅扫描活跃窗口（尾部 12 键或首个非法双拼附近），避免历史边缘点按拖慢后续按键。
  - `VoidInputEngineBridge.kt` 在 `jsDispatcher` 上缓存 `lastSentLeftContext`，`leftContext` 未变化时跨 QuickJS 桥传 `null` 复用引擎缓存（在边界/重置方法里务必清空）。
- **词库构建注意点（`scripts/build-lexicon.mjs`）**：
  - `EXCLUDED_MODERN_PHRASES` 中刻意排除了 `长句` / `整句` 以保留 `decoder.test.ts` 的组合词测试，不要误加回 `CURATED_ZH_PHRASES`。
  - 多音字词组若被 `pinyin-pro` 误标读音（如 `重排/重置/重装/重载/重算/重跑/重评/重启` 被标成 `zhong(vs)` 而非 `chong(is)`），在 `POLYPHONE_PHRASE_OVERRIDES` 中覆写。

### 2. Layer 2 OpenJev 异步语义自愈与端侧 KV Prefix Cache
- **通用 1-key QWERTY 邻键候选注入（无硬编码语气词表）**：
  - 当 2 字母小写非法双拼（如 `ms`、`je`、`fe`、`oe`、`bs`）无空格紧贴在中文后且非技术缩写时，`decoder.ts` 自动枚举其 1 键 QWERTY 邻键对应的合法高频汉字（按字频 + Bigram 排序 Top 6）注入 `seg.alternatives` 并标 `uncertain = true`。
  - `src/ai/openjev.ts` 放行带有 CJK 候选的 `raw` 槽位参与打分，让模型按上下文概率自然选择（同时 100% 保护 `10ms`、空格后 `延迟 ms`、独立 `ms`）。
- **端侧 `llama.cpp` JNI KV Prefix Cache 三大铁律**（`android/app/src/main/cpp/openjev_jni.cpp` + `VoidInputImeService.kt`）：
  1. `rc == 2`（用户继续打字触发的中断）时**绝不清空已暖机的 `sharedPrefix` KV 状态**，仅截断当前被中断的候选尾 token。
  2. 长文左上下文使用 `KvPrefixWindowTracker`（固定锚点 + 120 字步长跳跃，上限 240 字），避免每打一字滑窗左移 1 字导致 KV 0% 命中。
  3. 每次 post-commit OpenJev 静默回填改字后，必须清空 `cachedClauseLeftContext = null`，避免后续子句继承过期的未修复左文。
- **连续打字不丢重排 & 移动端快速档**：
  - 标点/换行提交的句段进入 FIFO `pendingCommittedRescoreIds` 队列（最多 4 句，每句最多 4 pass），支持在用户继续输入新句子后对前方 140 字内的已提交句段做原子回填（Priority 3）。
  - 端侧默认模型为 `Qwen3-0.6B-Q4_K_M`（`qwen3-0.6b-q4`）；`OpenJevPromptFormatter.kt` 移动端快速档限制每槽 Top-8 选项（始终保留 `current`）与 16 视觉单位右侧上下文（`trimSuffixForScoring` 默认参数保持 24 供单测覆盖）。

### 3. Android 空格触控板、闭环光标伺服与蜂巢 UI
- **坐标基准铁律**：IME 窗口屏幕偏移一律通过 `window?.window?.decorView?.getLocationOnScreen()` 获取（严禁对 `inputComposeView` 取偏移），`requestRichCursorUpdates()` 需保留单参数 fallback。
- **闭环实时光标伺服（`TrackpadLiveServoController`，`TrackpadTextGeometry.kt`）**：
  - 拖动空格触控板悬停到字符时节流（55ms）发 `ic.setSelection(absOffset, absOffset)`，宿主通过 `onUpdateCursorAnchorInfo` 返回真实 `(windowX, windowY)`，原地重锚 `TrackpadTextLayout`（单点消整行漂移，两点及以上逐段线性锁定全行字宽）。
  - **关键保护**：进入触控板且已初始化后，**绝不能用探测回来的光标坐标覆写 `uiState.trackpadCursorX/Y`**（防止拉扯用户指针）；绝不重复探测已记录的偏移量（零振荡）；`onUpdateSelection` 在 `uiState.trackpadActive == true` 时直接早退（防止异步回调误弹蜂巢）。
  - `readLiveTextWindow(ic)` 优先顺序：`getExtractedText` → API 31+ `getSurroundingText(4000, 4000, 0)`（配合 `TrackpadTextLayout.baseOffset` 让 Chrome/WebView/Gemini/Compose 也拥有绝对偏移）→ `before + after`。
- **句尾防焦点逃逸（`CursorMoveGuard` + 零 KeyEvent 触控板）**：
  - 空格触控板（`onTrackpadCommitPointer` / `tryLandAtSentenceEnd` / `tryLandViaVisualServoing`）**严禁发送任何 `KEYCODE_DPAD_*` 或 `KEYCODE_MOVE_END`**（`KEYCODE_MOVE_END` 在部分编辑器中会触发 `ViewRootImpl` 退出 touch mode 导致焦点切出输入框）；全部定位一律走 `ic.setSelection`，并通过 `CursorMoveGuard.resolveLiveWindowBaseOffset` 结合 `CursorAnchorInfo.selectionStart` 或 `< 500` 前缀证明补全 `baseOffset`。
  - `CursorMoveGuard.canSafelyStepVerticalDpad` 校验 `'\n'` 前必须剥离末尾 `\n`/零宽字符，且当 `visibleLineBounds` 确认光标已在首行/末行时无条件拦截垂直 DPAD。
- **蜂巢（Honeycomb）交互**：
  - 六边形贴合无间隙，按置信度与读音分区聚类（含相近偏旁/字形聚类、整段转英文 `wholeSpanEn` 胶囊、纯最近键 OOV 兜底与常用字保底）。
  - 蜂巢打开时，**整个键盘区域**（停靠、悬浮单卡、iPad 分体左右两半）均覆层 `HoneycombFullKeyboardTrackpadOverlay` 变身为 2D 触控板（按下任意位置滑动操控虚拟指针 + 边缘自动滑移 + 45ms 防松手漂移 + 松手确认 / 轻点取消）。

## 常用开发与验证命令
```bash
npm install
npm run build              # 生成词典 + PNG 图标 + Chrome 扩展打包至 dist/
npm run build:android-core # 生成词典 + voidinput-core.js + lexicon.json + voidinput-lm.bin
npm run build:demo         # 生成独立单文件 Web Demo HTML
npm run typecheck          # tsc --noEmit（要求 0 errors）
npm test                   # vitest run（17 个测试文件，450+ 项测试）
npm run eval:en            # 纯英文与 typo E2E 击键基准评估
npm run eval:mixed         # 中英混输与小鹤连打 E2E 基准评估
npm run eval:coding        # 数字/小数点/括号/反引号与 Coding 场景 E2E 评估
npm run eval:all           # 全量 E2E 评估
npm run openjev:serve      # 启动本地 OpenJev System One 服务（默认 127.0.0.1:8765）
npm run eval:openjev       # 60 句完全未见 Holdout 集消融评估
(cd android && ./gradlew testDebugUnitTest --no-daemon) # Android JVM 单元测试（49+ 项）
```
> **注意**：请勿并行同时运行 Vitest 和 Gradle，避免 CPU 争抢导致 Vitest 中的初始化耗时断言偶发超时；建议先跑 `npm run build:android-core && npm run typecheck && npm test`，再跑 Gradle 单测。

## 发版流程（GitHub Actions 自动构建 APK + Chrome Zip + Demo HTML）
1. 同步更新三处版本号：`package.json`（`version`）、`public/manifest.json`（`version`）、`android/app/build.gradle.kts`（`versionCode` 递增 + `versionName = "x.y.z-android"`）。
2. 全量通过 `build:android-core`、`typecheck`、`vitest` 与 `./gradlew testDebugUnitTest`。
3. 提交 `main`，打 annotated tag `vX.Y.Z` 并推送 `git push origin main vX.Y.Z`。
4. 用 `gh run list` + `gh run watch <active-run-id> --exit-status` 等待发布流水线完成，并验证 `gh release view vX.Y.Z` 产物齐全。
5. 切勿把临时脚本或任何私有测试文档链接提交到仓库。

## 关键目录入口
- 共享契约：`src/shared/types.ts`、`src/shared/messages.ts`、`src/shared/constants.ts`、`src/shared/storage.ts`
- Layer 0 网页上下文与热词：`src/context/extractor.ts`
- Layer 1 多方案双拼/全拼、Bigram/Trigram、用户自学习、拼写纠错、空间触摸与联合解码：`src/core/xiaohe.ts`、`src/core/shuangpin.ts`、`src/core/quanpin.ts`、`src/core/bigram.ts`、`src/core/user-lexicon.ts`、`src/core/spell-correct.ts`、`src/core/decoder.ts`、`src/core/spatial-decoder.ts`
- Layer 2 异步小模型（Chrome Built-in / OpenJev / Ollama）与启发式重排：`src/ai/prompt.ts`、`src/ai/openjev.ts`、`src/ai/rescorer.ts`、`src/ai/heuristic-rescorer.ts`、`src/background/service-worker.ts`、`scripts/openjev-server.py`
- Layer 3 Chrome 编辑器适配、状态机、光标提示、竖排候选与主控：`src/content/state.ts`、`src/content/caret-indicator.ts`、`src/content/editor-adapter.ts`、`src/content/reselect-bar.ts`、`src/content/controller.ts`
- Android 原生 IME 核心与 UI：`src/android/engine-entry.ts`、`android/app/src/main/java/com/voidinput/android/VoidInputImeService.kt`、`VoidInputKeyboardView.kt`、`VoidInputEngineBridge.kt`、`TrackpadTextGeometry.kt`、`HoneycombLayout.kt`、`SpatialTouchModel.kt`、`OpenJevPromptFormatter.kt`、`OpenJevLocalEngine.kt`、`LocalModelManager.kt`
- Android 原生 C++17 JNI：`android/app/src/main/cpp/openjev_jni.cpp`、`android/app/src/main/cpp/voidinput_lm_jni.cpp`
- 本地测试场：`playground/index.html`

