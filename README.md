# 忘筌 · VoidInput

> 「筌者所以在鱼，得鱼而忘筌。」——《庄子·外物》

**忘筌（VoidInput）** 是一款面向后 LLM 时代的 Chrome Manifest V3 扩展原型：在浏览器内实现**零选词框（Zero-UI）的小鹤双拼与英文语义直接混输**，结合网页上下文热词感知与端侧小模型异步自愈，让输入法在思想流淌时彻底隐形。

---

## 为什么叫「忘筌」？

传统中文输入法始终把一块悬浮候选框强行摆在你的视线焦点正下方——每敲几个字母，眼睛就要在「写作内容」与「1-9 数字选词栏」之间反复折返，思考不断被打断；遇到中英混输时，还要频繁切来切去、甚至事后删除误判的拼音。

在《庄子·外物》中，「筌」是捕鱼的竹器，真正重要的是「鱼」（你脑海中的文字与意图），而不是工具本身。「忘筌」的设计目标正是如此：

- **平时没有候选框**：击键即直接落入输入框，像母语为英文一样顺滑盲打；
- **中英文不用手动切换**：同一段键盘流内连续写出中文双拼与英文单词，系统按音系规则、词频与上下文自动切分；
- **只在极少数歧义处轻声提醒**：用 1% 的「光标驻留微调 + 无污染下划线」取代 100% 的弹窗选词。

> 📖 完整的原始痛点、信息论分析、架构不变量与后续迭代交接说明，请参阅 [`docs/DESIGN_AND_MOTIVATION.md`](docs/DESIGN_AND_MOTIVATION.md)（以及面向 AI Agent / 贡献者的 [`AGENTS.md`](AGENTS.md)）。

---

## 核心理念与特性

### 1. 零选词框小鹤双拼 + 英文语义混输（Layer 1）
- 基于官方**小鹤双拼**键位表与标准音节集，利用确定性音节合法性剪枝（如 `in`/`it`/`st`/`be`/`on` 等英文双字母组合在双拼中天然非法）结合联合动态规划（Joint DP），在毫秒级内同时切分中文词组与英文单词。
- 支持英文保留专有大小写（如 `React`、`UI`、`VoidInput`、`TypeScript`）、中英文自动空格，以及中文标点自动映射。

### 2. 网页 DOM 感知热词（Layer 0）
- 输入瞬间自动感知当前页面正文、标题、代码标签与会话卡片，提取中英文领域热词（例如 GitHub PR 中的 `ServiceWorker`、`WebGPU`、`增量解码`，法务邮件中的 `NDA`、`保密协议`），实时注入当前会话词表。
- 无需云端上传，所有网页内容解析均在本地完成。

### 3. 端侧小模型异步双向自愈（Layer 2）
- 针对同音词及高频中英双语同形词（如 `name` ↔「那么 / name」、`code` ↔「错的 / code」、`ui` ↔「是 / UI」），在用户输入短暂停顿（默认 150ms）后，由后台 Service Worker 异步执行上下文重排并静默回写修正：
  - `namewomfkduiba` → **那么我们开始吧**
  - `bauserdenamegdyixx` → **把 user 的 name 改一下**
  - `vegecodeyzbug` → **这个 code 有 bug**
  - `daanuicode` → **答案是错的**
- 后端支持三层自动降级：
  1. **Chrome 内置 AI（Gemini Nano / Prompt API）**
  2. **本地 Ollama**（如 `qwen2.5:0.5b`）
  3. **纯本地语义启发式**（无任何外部依赖也可稳定工作）

### 4. 1% 光标驻留微调与零逃生门槛
- 发现某分词需要更换候选时，无需鼠标点选，直接在文本中按 `←` / `→` 移动光标定位到该分词，再按 `↑` / `↓` 循环切换备选词（一旦手动锁定，Layer 2 不会覆盖你的选择）。
- 随时按 `Esc` 可将当前歧义词一键退回原始键位字母，确保极端专有名词 100% 可控。

### 5. `CSS.highlights` 零 DOM 污染
- 在 `contenteditable` 富文本编辑器（如 Notion、Gmail、Slack 等）中，优先使用原生 CSS Custom Highlight API（`CSS.highlights`）绘制极细虚线标注待定分词或自愈动画，**绝不向宿主页插入额外 `<span>` 包裹节点**，彻底避免破坏 React / ProseMirror / Lexical 等富文本框架的选区与状态树。

### 6. 单网页 / 独立 PWA 独立状态记忆
- 为每个网页域（`https://...`）与独立安装的桌面 PWA 窗口（`pwa://...`）维护各自独立的状态记忆（`SiteStateMap`）：在 Slack 窗口切为英文，完全不影响旁边的飞书/Notion 窗口保持中文混输。

### 7. 光标伴随呼吸微提示 & 密码框自动绕过（Layer 3）
- 切换状态或聚焦输入框时，仅在光标附近浮现一枚 1.2 秒后淡出的极简微胶囊（`中` / `EN` / `🔒 EN`），支持「微胶囊+底脚微点」「微胶囊+光标着色」「仅瞬态微胶囊」三种风格。
- 聚焦 `input[type="password"]` 等敏感输入框时自动进入 `🔒 EN` 绕过模式，不拦截任何击键。

---

## 快速开始

### 1. 安装依赖与构建

```bash
npm install
npm run build
```

构建脚本会依次生成小鹤双拼与英文基础词库（`src/data/lexicon.generated.json`）、四套 PNG 图标（`public/icons/*.png`），并打包出完整的 Chrome 扩展目录 `dist/`。

常用开发脚本：

```bash
npm run typecheck   # TypeScript 严格类型检查 (tsc --noEmit)
npm test            # 运行 Vitest 单元测试
npm run build:icons # 仅重新生成 PNG 图标
```

### 2. 在 Chrome 中加载未打包扩展

1. 打开 Chrome 地址栏输入 `chrome://extensions`。
2. 打开右上角 **「开发者模式」**。
3. 点击 **「加载已解压的扩展程序」**，选择本仓库下的 `dist/` 目录。
4. （可选）如需直接打开本地 `file://` 测试页，请在扩展详情中开启 **「允许访问文件网址」**。

### 3. 打开本地综合测试场试用

用 Chrome 打开仓库内的 [`playground/index.html`](playground/index.html)（或通过静态文件服务打开）：

- 页面上方内置 **GitHub PR / Slack 群聊 / 法务邮件** 三张语境卡片，Layer 0 会自动从中提取热词；
- 下方提供 **标准单行框、多行文本域、模拟 React 受控组件、富文本编辑器、密码框** 五类输入框，并附带可直接对照盲打的测试用例。

### 4. 可选：启用端侧小模型（Chrome Built-in AI / 本地 OpenJev / Ollama）

- **方式 A：Chrome 内置 AI（Gemini Nano）**
  1. 使用支持 Prompt API 的 Chrome（128+ Canary/Dev 或已开启对应实验标志）。
  2. 在 `chrome://flags` 中启用 `#optimization-guide-on-device-model`（设为 Enabled BypassPerfRequirement）和 `#prompt-api-for-gemini-nano`。
  3. 重启浏览器待模型就绪后，在忘筌设置页点击 **「检测后端连通性」** 即可。

- **方式 B：本地 OpenJev（推荐 · System One 概率直读，零生成幻觉）**
  1. 安装本地轻量 Python 依赖（支持 Apple Silicon Metal / CUDA / CPU）：
     ```bash
     pip install fastapi uvicorn llama-cpp-python huggingface-hub
     ```
  2. 一键启动本地 OpenJev 概率直读服务（首次自动下载 `Qwen2.5-0.5B-Instruct` Q4_K_M ~390MB，也可指定 `--preset qwen2.5-1.5b`）：
     ```bash
     npm run openjev:serve
     # 或：python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765
     ```
  3. 在忘筌设置页将 AI 后端选为 **「本地 OpenJev (System One 直读概率)」**（默认地址 `http://127.0.0.1:8765`，默认置信度阈值 `0.55`），点击 **「检测后端连通性」** 验证绿色「已连接」。
  4. 可运行 60 句完全未见 Holdout 集消融评估实测效果：
     ```bash
     OPENJEV_URL=http://127.0.0.1:8765 npm run eval:openjev
     ```

- **方式 C：本地 Ollama（推荐 `qwen2.5:0.5b`）**
  1. 安装 [Ollama](https://ollama.com/) 并拉取轻量模型：
     ```bash
     ollama pull qwen2.5:0.5b
     ```
  2. 由于扩展 Service Worker 发起本地 HTTP 请求可能需要放行扩展 Origin，启动 Ollama 时建议配置 `OLLAMA_ORIGINS`（或全部本地放行）：
     ```bash
     OLLAMA_ORIGINS="chrome-extension://*" ollama serve
     ```
  3. 在忘筌设置页将 AI 后端保持「自动」或选择「本地 Ollama」，点击 **「检测后端连通性」** 验证绿色「已连接」。

---

## 架构设计

忘筌采用四层解耦流水线，全部输入解析、热词缓存与端侧推理均在浏览器本地完成：

```text
击键输入 (keydown / beforeinput)
   │
   ▼
[Layer 3 · DOM & 交互层]  (src/content/)
   ├─ 识别独立作用域 (https://origin 或 pwa://...)，密码框自动 🔒 EN 绕过
   ├─ 适配标准 input / textarea / React 受控组件 / contenteditable
   └─ 光标伴随微胶囊提示 + CSS.highlights 零 DOM 污染下划线
   │
   ▼
[Layer 0 · 网页热词感知]  (src/context/)
   └─ 扫描当前视口标题/正文/代码标签，提取中英文热词与紧凑页面摘要
   │
   ▼
[Layer 1 · 联机双拼+英文联合解码器]  (src/core/)
   └─ 小鹤音节合法性剪枝 + Joint DP 实时切分，0~2ms 直接落字上屏
   │
   ▼ (停顿防抖 150ms 后，若存在歧义或双语同形词)
[Layer 2 · 异步自愈重排]  (src/background/ & src/context/)
   └─ Chrome Gemini Nano -> 本地 Ollama (qwen2.5:0.5b) -> 本地启发式
      返回语义补丁 (RescorePatch) 并静默替换未锁定分词
```

### 目录结构

```text
VoidInput/
├── public/
│   ├── manifest.json            # Chrome Extension Manifest V3 清单
│   └── icons/                   # 由 scripts/generate-icons.mjs 生成的图标
├── scripts/
│   ├── build-lexicon.mjs        # 离线构建双拼汉字/词组与英文词频词典
│   ├── generate-icons.mjs       # 零依赖 Node (zlib) PNG 图标生成器
│   └── build.mjs                # esbuild 打包脚本，产物输出至 dist/
├── src/
│   ├── shared/                  # 类型契约、消息协议、常量与 chrome.storage 封装
│   ├── core/                    # 小鹤双拼映射、SymSpell 拼写纠错与 Layer 1 联合解码器
│   ├── context/                 # Layer 0 网页 DOM 语义与中英文热词提取器
│   ├── ai/                      # Layer 2 端侧推理提示词、幻觉校验与本地启发式重排器
│   ├── content/                 # Layer 3 内容脚本：状态机、DOM 适配、光标微提示与微调条
│   ├── background/              # MV3 Service Worker：推理调度与健康检查
│   └── ui/                      # 扩展弹窗 (popup) 与设置页 (options)
├── playground/
│   └── index.html               # 零依赖本地综合测试场
└── tests/                       # Vitest 自动化测试集（含端到端集成测试）
```

---

## 快捷键与交互速查表

| 操作 / 按键 | 作用说明 | 备注 |
| :--- | :--- | :--- |
| 轻按 `Shift`（默认） | 切换当前网页 / PWA 的中文混输与 EN 直通状态 | 仅记忆当前作用域，不影响其他网站或 PWA |
| `Alt+Shift+V` / `Ctrl+Space` | 备用 / 扩展命令切换状态 | 可在设置页自定义主/备热键 |
| `Space` | 分隔词元并衔接混排间隔 | 连续中英混输也可无需空格直出 |
| `←` / `→` | 原生自由移动光标（绝不拦截） | 移入歧义词后自动浮现微调提示条 |
| `↑` / `↓`（单行）<br>`Alt+↑` / `Alt+↓`（多行） | 轮换当前光标所在分词的备选词并锁定该词 | 多行编辑器保留裸 `↑`/`↓` 原生上下换行；锁定后 Layer 2 不再覆盖 |
| `Esc` | 隐藏微调条或将待定首键直接落字 | 备选列表末尾始终保留原始英文键位串作为逃生门 |
| `Backspace` | 逐字/逐音节回退，兼容受控组件与富文本 | 未落 DOM 的奇数首键直接无痕清除 |

---

## 当前原型已知限制与 Roadmap

### 当前原型已知限制
- **仅支持小鹤双拼**：目前核心解码器基于小鹤双拼键位设计，暂未内置全拼或其他双拼方案（如自然码、微软双拼）。
- **Canvas / 跨源 iframe 编辑器**：Google Docs、Figma 等使用自绘 Canvas 的应用，以及受同源策略隔离的跨源 `iframe`，受浏览器安全模型限制暂无法直接挂载内容脚本。
- **内置词库规模控制**：为保证扩展包体与毫秒级冷启动，内置词库精选高频单字、常用双拼词组与英文常见词；生僻专业词建议通过页面上下文（Layer 0）或设置页「个人常驻热词表」补充。
- **Chrome 内置 AI 依赖浏览器通道**：Prompt API 仍处于 Chrome 渐进开放阶段，若当前浏览器未开启，会自动回退至本地 Ollama 或本地启发式策略。

### Roadmap
- [ ] 支持更多双拼方案（自然码、微软双拼、智能 ABC）及模糊音配置
- [ ] 支持用户本地自学习词频（常用混输词组与纠偏记忆持久化）
- [ ] 引入更丰富的领域启发式规则与可选本地 WebGPU / ONNX 小模型推理
- [ ] 针对主流富文本编辑器（Notion、Slack、GitHub、Gmail）的深度选区回归测试集
