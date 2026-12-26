# 忘筌 · VoidInput

> 「筌者所以在鱼，得鱼而忘筌。」——《庄子·外物》

**忘筌（VoidInput）** 是一款面向后 LLM 时代的跨平台零选词框中英混输输入法：以 **Android 原生系统输入法（IME）** 为核心主力，同时提供 **Chrome Manifest V3 扩展** 与 **独立离线 Web Demo**，多端共享同一套 TypeScript 联合解码引擎。

核心理念：**把「选词」彻底移出日常打字路径**——平时没有候选框，像打英文一样直接上屏；中英无缝混输、端侧 AI 后台静默自愈；仅在极少数需要修改时，通过六边形蜂巢或触控板原地一滑即改。

- 🌐 **项目主页 & 在线试打**：https://tgeng.github.io/VoidInput/ （在线 Demo：https://tgeng.github.io/VoidInput/demo/）
- 📱 **主力平台**：Android 原生输入法（Kotlin + Jetpack Compose + QuickJS + C++17 `llama.cpp` & `mmap` LM，100% 官方 API，零无障碍服务 Hack）
- 🧩 **桌面补充**：Chrome Manifest V3 扩展 + 单文件离线 Web Demo
- 🔒 **隐私与文档**：[`docs/PRIVACY_POLICY.md`](docs/PRIVACY_POLICY.md) · [`docs/DESIGN_AND_MOTIVATION.md`](docs/DESIGN_AND_MOTIVATION.md) · [`docs/PLAY_STORE_RELEASE_GUIDE.md`](docs/PLAY_STORE_RELEASE_GUIDE.md) · [`AGENTS.md`](AGENTS.md)

---

## 为什么叫「忘筌」？

传统中文输入法始终把一条候选栏硬塞在视线焦点正下方——每敲几个字母，眼睛就要在「写作内容」与「候选条」之间反复折返；中英混输时更要频繁切换语言、反复退格。

在《庄子·外物》中，「筌」是捕鱼的竹器，真正重要的是「鱼」（你脑海里的思想与表达），而不是工具本身。「忘筌」的设计红线正是如此：

- **零选词框默认体验**：取消顶部候选条，击键即直接流式落字，视野零遮挡；
- **中英无缝混输**：中文双拼/全拼、英文滑行与英文点按在同一条输入流中自由混排，自动处理中英空格与大小写；
- **静默自愈 + 1% 原地精修**：高置信词零打扰；偶发同音错字交由端侧小模型在后台静默修正，或用蜂巢 / 触控板原地精准改字，手动选定的字永久锁定，AI 绝不改回。

---

## 📱 Android 原生输入法（主力端）

### 1. 零选词框直出 · 全方案双拼 / 全拼 / 模糊音
- 支持 **小鹤、自然码、微软、搜狗、智能 ABC、紫光、拼音加加** 7 种双拼方案以及 **全拼**，支持按需开启各类 **模糊音**（`zh/z`、`ch/c`、`sh/s`、`n/l`、`in/ing`、`en/eng` 等）。
- 内置 11.5 万中文词组、10 万英文词表与 **C++17 `mmap` 零拷贝二元/三元语言模型**，搭配本地用户自学习词库与实时纠偏，单键解码毫秒级响应。
- 英文支持 **SHARK² 几何滑行输入（Swipe Typing）**，自动处理词间空格、首句大写与独立 `I` 大写，并具备几何置信门控防止 AI 过度改写清晰的滑动轨迹。

### 2. 端侧 AI 异步语义自愈（默认完全离线）
- 内置可选开源端侧小模型（默认 `Qwen3-0.6B-Q4_K_M`），通过 C++17 `llama.cpp` JNI（ARM64 NEON + KV Prefix Cache + Stage-1/2 Logprobs 缓存复用）在后台异步对已输出句段做概率直读重排：
  - **绝不阻塞按键**，连打多句也不丢重排；
  - **0% 幻觉红线**：任何静默回写严格限制在合法音节/滑行候选集合内，并永久尊重用户手动锁定（`userLocked`）的字词；
  - 也支持在设置页连接自建本地/远端 OpenJev 服务，离线无模型时自动无缝运行本地统计解码。

### 3. 六边形蜂巢选词（Honeycomb）& 退格一键删词
- **直接点字改字**：点击任意错字附近，光标上方立即浮现左右双字胶囊（如 `[⬡ 汽 | 真 ⬡]`），点哪边就改哪边，不怕点偏改到隔壁字。
- **全键盘 2D 触控板选词**：六边形蜂巢展开后，整个键盘区域（停靠、悬浮、折叠屏分体左右半区）同步变身 2D 触控板，单手任意滑动即可操控虚拟指针选中候选，松手即确认（带 45ms 防松手漂移稳定）。
- **一键快捷删词**：若蜂巢候选中没有想要的字/词，原物理位置的 **`⌫` 退格键** 仍保持亮起可点，轻点一下即可直接删除当前选中的中文单字或整个英文单词，光标留在原位立刻重打或重滑。

### 4. 空格全屏 2D 触控板 & 压感框选 & 英文底线改词
- **自由定位光标**：按住空格键滑动，像 Mac 触控板一样在全屏无遮挡移动光标，结合 `CursorAnchorInfo` 闭环实时伺服，精准适配原生 EditText、Compose 与 Chrome/WebView。
- **中英文双模式智能命中**：
  - **中文**：指针停在字身亮框 → 松手直接弹蜂巢改字；停在字缝显竖线 → 松手仅移动光标；
  - **英文**：针对窄字母优化**纵向双区**——指针在单词上半区为精准字母间 I-beam 竖线（`i/l/t` 左右也可精确插入），顺手往下轻蹭单词底部的发光提示线即亮起**整词高亮框**，松手直接替换整个英文单词。
- **压感框选与快捷操作**：滑动光标途中稍微加重按压（内置交互式压感校准）即进入框选模式，支持复制、剪切、一键括号/引号包裹及强制中英重译；**退格键向左滑**支持红框实时预览整段删除（滑回起点取消）。

### 5. 句号上划自由听写（中英混说）
- **按住句号键上划**立即开口说话，松手即结束转写（滑入取消区松手即取消）；**快速上划后松手**进入免按住持续听写模式。
- 默认支持本地离线语音识别；也可在设置页填入你自己的 **Google Gemini API Key**（经 Android Keystore 硬件加密仅存本机，无中间服务器），获得类 Gboard 级的自由口语整理、中英混说、去口癖与自动标点体验，断网自动回退本地 ASR。

### 6. 精致形态与隐私红线
- **多形态与个性化**：支持标准停靠、单手悬浮、折叠屏左右分体键盘；默认跟随系统明暗切换，并支持自定义主题强调色；按住 `Shift` / `?123` 滑按符号时上方悬浮按键预览气泡；括号/引号智能成对输入；系统免打扰或睡眠模式下自动关闭按键震动（保留触控板反馈）。
- **内置新手向导**：首次打开自动展示 5 步交互式上手向导（带动画演示与即时试打框），随时可在设置页重新开启。
- **零后端隐私设计**：无账号、无遥测、无开发者服务器，禁用云端自动备份（`allowBackup="false"`），密码框与终端区域自动切换 `🔒 EN` 旁路。

### Android 安装与构建

- **直接安装体验**：前往 [GitHub Releases](https://github.com/tgeng/VoidInput/releases) 下载最新 `VoidInput-android.apk` 安装，打开「忘筌输入法」按引导启用即可。
- **从源码构建**：

```bash
npm install
npm run build:android-core
(cd android && ./gradlew testDebugUnitTest assembleRelease --no-daemon)
# 产物：android/app/build/outputs/apk/release/app-release.apk
# Play Store 包：(cd android && ./gradlew bundleRelease --no-daemon)
```

> 正式上架签名与 Play Store 商店素材清单详见 [`docs/PLAY_STORE_RELEASE_GUIDE.md`](docs/PLAY_STORE_RELEASE_GUIDE.md)。

---

## 🧩 Chrome 扩展 & 独立 Web Demo（桌面补充）

忘筌同样提供 **Chrome Manifest V3 扩展** 与 **零依赖单文件 Web Demo**，与 Android 端共享同一套 Layer 1 联合解码、模糊音、用户自学习与 Layer 2 异步重排核心：

- **网页 DOM 感知热词（Layer 0）**：自动提取当前页面的标题、正文与代码标签热词（如 GitHub PR、Slack、Gmail、Notion 中的领域专有名词），本地实时注入词表。
- **`CSS.highlights` 零 DOM 污染**：使用原生 CSS Custom Highlight API 标注待定分词，绝不向富文本编辑器插入自定义 `<span>`，不破坏 React / ProseMirror / Lexical 状态树。
- **单网页 / 独立 PWA 状态隔离**：按 `origin` 与 `pwa://` 独立记忆中英文开关，聚焦密码框与终端容器自动 `🔒 EN` 旁路，仅在光标附近浮现极简微胶囊提示。
- **1% 原地微调**：原生 `←`/`→` 绝不拦截；点击不确定词组或按快捷键（默认轻按 `Shift` 切换开关，`Ctrl+Space` 呼出选词）展开原地滚轮微调。
- **三层 AI 异步重排**：支持 **Chrome 内置 AI（Gemini Nano）**、**本地 OpenJev（`npm run openjev:serve`）**、**本地 Ollama** 与纯本地启发式自动降级。

### Chrome 扩展快速开始

```bash
npm install
npm run build        # 生成词典、图标并打包 Chrome 扩展至 dist/
npm run build:demo   # 生成单文件离线演示页 demo-dist/VoidInput-demo.html
```

1. 打开 Chrome 地址栏进入 `chrome://extensions`，开启右上角 **「开发者模式」**。
2. 点击 **「加载已解压的扩展程序」**，选择本仓库下的 `dist/` 目录。
3. 可直接打开仓库内 [`playground/index.html`](playground/index.html) 或构建出的 `demo-dist/VoidInput-demo.html` 进行测试。
4. （可选）启动本地 OpenJev 概率直读服务：
   ```bash
   pip install fastapi uvicorn llama-cpp-python huggingface-hub
   npm run openjev:serve
   ```

---

## 架构概览

Android 端与 Chrome 端共用同一套解码与重排核心，避免多端逻辑分叉：

```text
                ┌────────────────────────────────────────────────────┐
                │          共享 TypeScript 解码与重排核心              │
                │  src/core/ (7种双拼+全拼+模糊音+空间解码+Joint DP)   │
                │  src/ai/   (OpenJev 槽位构建+0%幻觉校验+启发式重排)   │
                └──────────────┬────────────────────────┬────────────┘
                               │                        │
            esbuild → voidinput-core.js          esbuild → dist/
                               │                        │
                               ▼                        ▼
 ┌──────────────────────────────────────────┐  ┌────────────────────────────────┐
 │     Android 原生 IME (android/app/)      │  │   Chrome MV3 扩展 (src/)        │
 │  • Jetpack Compose 键盘/蜂巢/触控板/向导   │  │  • Layer 0 DOM 热词提取         │
 │  • QuickJS 嵌入式运行时 + 字节码缓存      │  │  • Layer 3 CSS.highlights 适配  │
 │  • C++17 mmap 零拷贝 N-gram LM           │  │  • Chrome Built-in AI /        │
 │  • C++17 llama.cpp 端侧 OpenJev (NEON)   │  │    OpenJev / Ollama 异步重排    │
 │  • 纯 Kotlin SHARK² 英文滑行 & 语音听写   │  └────────────────────────────────┘
 └──────────────────────────────────────────┘
```

### 目录结构

```text
VoidInput/
├── android/                           # Android 原生 IME（主力端）
│   └── app/src/main/
│       ├── java/com/voidinput/android/ # IME 服务、Compose 键盘、蜂巢、触控板、滑行解码、语音听写、新手向导
│       └── cpp/                       # C++17 JNI：openjev_jni.cpp (llama.cpp) + voidinput_lm_jni.cpp (mmap LM)
├── src/
│   ├── android/                       # QuickJS 桥接入口 (engine-entry.ts)
│   ├── core/                          # 多方案双拼/全拼、模糊音、Bigram/Trigram、用户自学习、空间与联合解码
│   ├── ai/                            # Layer 2 OpenJev 协议、提示词、0% 幻觉校验与启发式重排
│   ├── context/                       # Chrome Layer 0 网页 DOM 语义与热词提取
│   ├── content/                       # Chrome Layer 3 编辑器适配、状态机、光标微提示与原地微调
│   ├── background/                    # Chrome MV3 Service Worker
│   ├── ui/                            # Chrome 扩展弹窗、设置页与独立 Web Demo
│   └── shared/                        # 跨端共享类型契约、消息协议与存储封装
├── scripts/                           # 词典构建、Android 核心与二进制 LM 打包、热词更新、OpenJev 服务与商店素材生成
├── docs/                              # 设计动机、隐私政策与 Google Play 发版手册
├── playground/                        # Chrome 本地综合测试场
└── tests/                             # Vitest 单元测试与 E2E 基准评估（520+ 项测试）
```

---

## 开发与验证命令

```bash
npm run build:android-core # 生成词典 + Android voidinput-core.js + lexicon.json + voidinput-lm.bin
npm run build              # 构建 Chrome 扩展至 dist/
npm run build:demo         # 生成独立单文件 Web Demo HTML
npm run typecheck          # TypeScript 严格类型检查 (tsc --noEmit)
npm test                   # 全量 Vitest 测试（21 个测试文件，520+ 项测试）
npm run eval:all           # 英文、中英混输与 Coding 场景 E2E 击键评估
(cd android && ./gradlew testDebugUnitTest --no-daemon) # Android JVM 单元测试
```

> 建议串行执行 Vitest 与 Gradle 单测，避免多核 CPU 争抢导致性能耗时断言抖动。
