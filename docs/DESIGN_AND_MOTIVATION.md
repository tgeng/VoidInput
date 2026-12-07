# 忘筌（VoidInput）设计动机、核心原则与架构交接文档

> 「筌者所以在鱼，得鱼而忘筌。」——《庄子·外物》  
> 本文档完整记录了「忘筌（VoidInput）」项目的原始用户痛点、产品北极星、信息论与架构设计决策，以及当前原型状态，供后续开发者或 AI Agent 无缝接手迭代。

---

## 一、原始动机与用户痛点

本项目源于作者在 Chrome 中长期使用 **Google Chrome Input Tools（小鹤双拼）** 时的真实痛点与对「后 LLM 时代输入法」的思考：

1. **光标移动偶发失灵**：旧式插件输入法拦截键盘事件并粗暴改写 DOM，与现代前端框架（React 受控组件、ProseMirror、Lexical、Slate、Monaco）的虚拟选区状态频繁冲突，导致 `←` / `→` 移动光标失灵或跳位。
2. **输入英文时出现明显延迟**：每次敲键在 Content Script 与后台之间同步阻塞，中文模式下打英文还要被截留在拼音缓冲中。
3. **中英文混合输入体验割裂**：传统输入法假设用户在任意时刻「非中即英」，依赖 `Shift` 反复切换；但实际上**小鹤双拼编码与英文单词在结构上差异极大**，完全应该按语义实现无缝混合输入。
4. **拒绝频繁跳出的选词框（核心范式革新）**：
   - 传统选词框（Candidate Window）本质上是算力匮乏时代将消歧成本转嫁给人类视觉注意力的妥协。
   - **理想目标**：中英混输拥有**直接输入英文一样的体验**——按键落指即直接按语义整句上屏，配合类似英文 Spell Correction 的后台静默自愈；**「选词」必须完全被移出 Happy Path 之外**。
   - 由于是 Chrome 扩展，输入法天然可读到当前网页的 DOM 内容（标题、聊天记录、PR 讨论、代码块、人名），具备传统系统级输入法无法拥有的**极强上下文先验**，在端侧小模型（SLM）加持下能够准确完成前后文双向消歧。
   - **1% 兜底纠错路径**：当上屏的词确实不合意时，允许用户直接用方向键把光标移回该词组，再通过方向键重新选择模型不太确定的备选词组/短语；但 **99% 的日常场景都不应该触发选词界面**。
5. **每个网页 / 独立 PWA 独立激活状态**：
   - 输入法是否激活绝不能是全局单一开关，而应按网页作用域 / 独立安装的 PWA 窗口分别独立维护与记忆（例如 WebSSH 终端 PWA 默认关闭，Slack PWA 与 GitHub 标签页各自独立，互不串味）。
6. **状态提示贴近光标，拒绝网页悬浮小 UI**：
   - 独立 PWA 窗口没有浏览器顶部扩展工具栏图标，但也不希望在网页角落挂一个丑陋的常驻悬浮条。
   - 激活与否的状态应通过**光标附近的极简呼吸微提示**来呈现：聚焦输入框或切换状态时短暂浮现，随后静默退化或消失，绝不遮挡正文、绝不拦截鼠标点击。

---

## 二、为什么「小鹤双拼 + 英文」在信息论上天然适合无缝混输？

相比全拼，小鹤双拼与英文的可分性有三个决定性优势：

1. **严格 2 键定长对齐**：小鹤每个汉字严格消耗 2 键，而英文约 48% 的高频词为奇数长度（`the`, `and`, `for`, `input`, `react`, `model`, `bug`, `happy`），天然无法对齐为完整双拼串。
2. **高频英文 Bigram 大量音位非法**：
   - 小鹤的 `a*`/`e*`/`o*` 仅允许 12 个零声母组合，其余 66 种全部非法；
   - 翘舌声母映射到 `v=zh, i=ch, u=sh`，导致英文高频前缀 `in`, `it`, `im`, `st`, `be`, `on`, `at`, `or`, `of`, `up`, `un`, `us`, `ap`, `ex` 等 **100% 属于非法双拼码**；
   - 英文最高频前 60 个 Bigram 中，约 **45%** 在第 2 键落下的瞬间即可由确定性规则（`< 0.01ms`）100% 判为英文。
3. **真正的双语同形词极少（约 5%）且词性正交**：
   - 常见碰撞对仅十余个：`name ↔ 那么`、`code ↔ 错的`、`like ↔ 立刻`、`data ↔ 打他`、`side ↔ 似的`、`done ↔ 多呢`、`line ↔ 里呢`、`ui ↔ 是`、`ai ↔ 爱`、`go ↔ 过` 等。
   - 英文侧几乎全为名词/及物动词，中文侧几乎全为虚词/语气词/动补短语，结合前后 2～3 词与网页语境即可接近 100% 双向消歧（例如 `name 我们开始吧 → 那么我们开始吧` vs `把 user 的 name 改一下`）。

---

## 三、四层架构与不可违背的工程不变量

### 四层流水线

- **Layer 0 · 网页上下文与热词提取器**（`src/context/extractor.ts`）
  - 聚焦输入框时在 `< 2ms` 内读取页面标题、域名类型（GitHub / Slack / Gmail / Notion / Docs / Code / Generic）、邻近对话与 `<code>` / `@人名`。
  - 自动将页面中文实体反查为小鹤双拼热词（`zhMap`），英文标识符保留原生大小写（`enMap`），注入 Layer 1 实现 0ms 专词命中，同时产出 `<= 220` 字符的 `pageSummary` 供给 Layer 2。
- **Layer 1 · 本地毫秒级联合网格解码器**（`src/core/decoder.ts` + `src/core/spell-correct.ts`）
  - 离线构建脚本 `scripts/build-lexicon.mjs` 基于 `chinese-lexicon`（书刊 + 影视口语融合词频）与 `subtlex-word-frequencies` + 开发术语表生成 ~790 KB 的紧凑词典（3,685 汉字、17,999 词组、12,180 英文词）。
  - 在同一 Viterbi DP 图中联合解码**中文双拼短语/单字、英文精确词、SymSpell 编辑距离 ≤ 2 拼写纠错、以及无空格连打的中英混合串**（如 `womfysreact → 我们用 React`）。
- **Layer 2 · 端侧小模型异步受限重排**（`src/ai/` + `src/background/service-worker.ts`）
  - **Out-of-Band 原则**：绝不阻塞击键！仅在用户短暂停顿（默认 150ms）且当前活跃分句存在 `uncertain` 分词时异步触发。
  - **零幻觉约束**：仅将未锁定的歧义槽位 `[id: cand1 | cand2]` 发给小模型，所有返回的 `RescorePatch` 必须严格落在原分词的 `alternatives` 集合内，从机制上保证 **0% 幻觉**。
  - **三层自动降级**：`Chrome 内置 AI (LanguageModel / Gemini Nano)` → `本地 Ollama (如 qwen2.5:0.5b，带离线负缓存冷却避免拖慢)` → `零依赖本地双向语义启发式 (heuristic-rescorer.ts)`。
- **Layer 3 · 编辑器适配、空闲窗口补丁与光标微交互**（`src/content/`）
  - **三层独立状态机**（`state.ts`）：L1 单标签内存隔离 → L2 按 `AppScopeKey`（`pwa://<origin><scope>` / 多应用路径前缀 / `origin`）持久化 → L3 字段级自动安全旁路（`password`, `email`, `url`, `number`, `tel`, `one-time-code`, `.xterm` 等自动切为 `🔒 EN`，不污染站点记忆）。
  - **光标伴随三拍呼吸提示**（`caret-indicator.ts`）：通过 `popover="manual"` + closed Shadow DOM 挂载至 `#top-layer`（`pointer-events: none`）；`contenteditable` 走 `Range.getClientRects()`（含空段落回退），`<input>`/`<textarea>` 走隐藏 Mirror Div 计算精确像素坐标。聚焦/切换时显示 `忘` / `EN` / `🔒 EN` 约 1.1s，随后关闭态完全消失、激活态收缩为光标底脚 4.5px 微点（或给 `caret-color` 着色）。
  - **奇数首键幽灵尾**：小鹤单字第 1 键暂存于顶层幽灵提示，凑齐第 2 键后原子写入 DOM，避免破坏网页撤销栈与误触发实时搜索。
  - **空闲窗口原子补丁**：Layer 2 返回的修订若遇用户高速连击（`< 120ms`），延后至自然停顿或空格/标点时原子替换，精准保持光标偏移。

### 核心工程不变量（后续迭代不可破坏）

1. **`ArrowLeft` / `ArrowRight` 永远不调用 `preventDefault()`**：原生光标移动是最高优先级。
2. **多行编辑器（`<textarea>` / `contenteditable`）中裸 `ArrowUp` / `ArrowDown` 永远不拦截**：单行框用 `↑`/`↓` 切换备选词，多行框用 `Alt+↑`/`Alt+↓`（单行框若 `aria-expanded="true"` 也不抢下拉框方向键）。
3. **`userLocked === true` 的分词永远不被 Layer 2 覆盖**。
4. **严禁向宿主 `contenteditable` 内插入自定义 `<span>`**：不确定词下划线必须仅通过 `CSS.highlights` API 绘制。
5. **100% 本地隐私与敏感框硬旁路**：不上传用户输入到云端；密码框、OTP、信用卡输入框始终完全放行原生事件。

---

## 四、当前原型完成度与下一阶段交接清单

### 当前状态（v0.1.0 Prototype）
- 全套 TypeScript 严格模式检查通过（`npm run typecheck` 0 errors）。
- 4 个测试集共 **66/66 Vitest 测试全部通过**（`tests/decoder.test.ts`、`tests/state-and-dom.test.ts`、`tests/ai-context.test.ts`、`tests/controller.integration.test.ts`）。
- 生产扩展已构建至 `dist/`，附带本地综合测试页 `playground/index.html`。

### 推荐下一步迭代重点（Phase 2 / Phase 3）
1. **真实主流 Web App 回归实测与细节打磨**：
   - 在真实 Chrome 中重点测试 GitHub PR 评论框、Gmail、Slack、Notion（ProseMirror）、Discord、Linear、Claude/ChatGPT 输入框，修复各框架在 `execCommand('insertText')` / `beforeinput` 事务、选区恢复、以及 `EditContext`（新版 Monaco）上的边角问题。
2. **Layer 1 词频与二元语言模型（Bigram）增强**：
   - 当前 Layer 1 为一元词频 + 短语联合 DP；引入紧凑中文二元词转移表（Bigram）或用户本地自学习词频（IndexedDB），可把离线首屏准确率再推高一个台阶，进一步减少需要 Layer 2 介入的比例。
3. **Offscreen Document + WebGPU 专用 0.5B 小模型（Phase 3）**：
   - 接入 Chrome Offscreen Document 单例运行 WebGPU Int4 量化小模型（如微调版 Qwen-0.5B），支持真正的音节格受限解码（Logit Masking）。
4. **双拼扩展与形码辅助**：
   - 支持用户可选第 3 码「小鹤音形」辅助码（用于孤立 1～2 字人名/地名零选词），以及自然码/微软双拼等方案映射切换。
5. **Canvas 编辑器降级模式**：
   - 为 Google Docs / Figma 等自绘 `<canvas>` 应用增加「活跃分句顶层伴随预览 + 整句确认上屏」降级策略。
