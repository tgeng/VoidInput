# 忘筌输入法（VoidInput）Google Play & GitHub 发版操作手册

> **Package ID（首次上传后永久锁定）：** `io.github.tgeng.voidinput`  
> **Privacy Policy（GitHub Pages 托管页，推荐填入 Play Console）：** `https://tgeng.github.io/VoidInput/privacy.html`  
> **GitHub 源码版隐私政策：** `https://github.com/tgeng/VoidInput/blob/main/docs/PRIVACY_POLICY.md`

---

## 一、生成正式上传签名 Keystore（一次性，切记离线备份）

Play Store 拒收 debug 签名的包。在**仓库目录外**（例如 `~/keys/`）执行一次：

```bash
mkdir -p ~/keys
keytool -genkeypair -v \
  -keystore ~/keys/voidinput-upload.jks \
  -keyalg RSA -keysize 2048 -validity 10000 \
  -alias voidinput-upload
```

> ⚠️ **极重要：** 将 `~/keys/voidinput-upload.jks` 与密码离线备份到密码管理器（如 1Password / iCloud 加密备忘录 / 加密 U 盘）。切勿提交到 Git 仓库！

在本地创建 `android/keystore.properties`（已被 `.gitignore` 忽略，不会被 `git add`）：

```properties
storeFile=/Users/tgeng/keys/voidinput-upload.jks
storePassword=<你的 keystore 密码>
keyAlias=voidinput-upload
keyPassword=<你的 key 密码>
```

---

## 二、构建正式签名 Play Store `.aab` 与调试符号

```bash
npm run build:android-core
npm run typecheck
npm test
(cd android && ./gradlew testDebugUnitTest bundleRelease --no-daemon)
```

构建产物位置：
- **上传至 Play Console 的安装包：** `android/app/build/outputs/bundle/release/app-release.aab`
- **R8 混淆映射表（上传至 Play Console -> App bundle explorer -> ReTrace mapping）：** `android/app/build/outputs/mapping/release/mapping.txt`
- **C++17 JNI 符号表（可选，崩溃堆栈还原）：** `android/app/build/outputs/native-debug-symbols/release/native-debug-symbols.zip`

校验签名已切换为正式证书（而非 Android Debug）：

```bash
keytool -printcert -jarfile android/app/build/outputs/bundle/release/app-release.aab | head -n 12
```

---

## 三、Google Play Store 商店文案（可直接复制粘贴）

### 简体中文（`zh-CN`）

- **应用名称（≤30 字符）：**
  `忘筌输入法 · VoidInput`
- **简短说明（≤80 字符）：**
  `零选词框中英混输输入法：端侧 AI 静默纠错、六边形蜂巢改字、空格全屏触控板与自由口语听写。`
- **完整说明：**

```text
得鱼而忘筌——忘筌（VoidInput）是一款面向中英高频混输用户的后 LLM 时代智能输入法。

核心理念：把「选词」彻底移出日常打字路径，像打英文一样直接上屏，写完即忘，错字交由端侧小模型静默自愈或原地一滑即改。

【主要特性】
• 零选词框直接上屏
  支持小鹤、自然码、微软、搜狗、智能 ABC、紫光、拼音加加双拼及全拼（含可自定义模糊音），取消传统顶部候选条，视野无遮挡。

• 端侧 AI 异步自愈（默认完全离线）
  内置可选开源端侧小模型（Qwen3-0.6B）在后台异步根据上下文静默修正同音字与混输边界，0% 幻觉、不阻塞按键；手动选定的字永久锁定，AI 绝不改回。

• 英文滑行输入与中英无缝混输
  支持直接滑行输入英文单词、自动首句/独立 I 大写与智能中英空格；无需频繁切换中英文模式。

• 六边形蜂巢改字（Honeycomb）
  需要修改时直接点字弹出左右双字胶囊，或用空格触控板精准瞄准，原地展开六边形蜂巢，整个键盘区变身 2D 触控板一滑即换；若候选都不对，直接轻点退格键一键删除该字/整词。

• 空格键全屏 2D 触控板 & 压感框选
  按住空格键即可像 Mac 触控板一样全屏自由移动光标；中文指字改字、指缝插光标，英文上半区精准插字母、底线区一蹭改整词；滑动中稍微加重按压进入框选模式，支持复制、剪切、括号包裹与强制中英重译。

• 句号上划自由听写（中英混说）
  按住句号键上划即刻开口说话（轻滑松手进入持续听写），支持可选接入你自己的 Google Gemini API Key 实现类 Gboard 级口语整理与自动标点，断网自动回退本地语音识别。

• 隐私优先，无自建后端
  没有云端账号与数据收集服务器，禁用云端自动备份（allowBackup=false），密码框自动旁路。所有拼音解码、词库自学习与端侧模型推理 100% 在本机完成；若使用 Gemini 语音，API Key 通过 Android Keystore 硬件加密仅存本机，请求直连 Google 官方接口。
```

---

### English（`en-US`）

- **App Name (≤30 chars):**
  `VoidInput · CN/EN Keyboard`
- **Short Description (≤80 chars):**
  `Zero-popup CN/EN keyboard with on-device AI self-healing, trackpad & voice.`
- **Full Description:**

```text
VoidInput (忘筌) is a next-generation Chinese-English mixed-input keyboard built for bilingual thinkers, engineers, and writers.

Type Chinese and English naturally with zero candidate-bar clutter—let the keyboard stream directly into your editor while optional on-device AI silently heals homophones in the background.

KEY FEATURES
• Zero-Popup Direct Streaming
  Supports Xiaohe, Ziranma, Microsoft, Sogou, ABC, Ziguang, Pinyin++ Shuangpin, and Full Pinyin (with customizable fuzzy pinyin)—no floating candidate bar blocking your screen.

• On-Device AI Self-Healing (Offline by Default)
  Optionally download an open-source on-device model (Qwen3-0.6B) that asynchronously rescores ambiguous words from surrounding context with zero keystroke lag and 0% hallucination. Manually chosen words are permanently locked.

• Seamless CN/EN Mixing & English Glide Typing
  Glide-type English words right inside Chinese sentences with automatic capitalization and smart spacing—no mode-switching friction.

• Honeycomb Radial Editing
  Tap any word (or glide to it with the spacebar trackpad) to open an in-place hexagonal Honeycomb selector. The entire keyboard becomes a 2D trackpad for effortless one-thumb picking, and Backspace deletes the target word in one tap.

• Spacebar 2D Trackpad & Pressure Selection
  Hold and slide on the spacebar to glide a precision cursor anywhere in your text. For English words, hover the upper half for exact letter-boundary insertion or nudge onto the bottom underline to replace the entire word. Press slightly firmer while sliding to select text for copy, bracket-wrapping, or CN/EN reconversion.

• Swipe-Up Voice Dictation (Mixed CN/EN)
  Swipe up from the period key for natural rambling dictation with punctuation and filler-word cleanup (optionally bring your own Google Gemini API key, with automatic offline ASR fallback).

• Local-First Privacy, Zero Backend
  No developer servers, no accounts, no analytics, and cloud backup is disabled. Password fields bypass automatically. Your optional Gemini API key is encrypted locally with Android Keystore and sent only directly to Google's official API.
```

---

## 四、Google Play Console 合规与表单速查

| 表单项 | 推荐填写内容 |
| :--- | :--- |
| **App Category** | Tools（工具）或 Productivity（效率） |
| **Privacy Policy URL** | `https://github.com/tgeng/VoidInput/blob/main/docs/PRIVACY_POLICY.md`（需先将仓库设为 Public） |
| **Data Safety — 是否收集或共享用户数据？** | 若按严格口径填写可选 Gemini 语音：勾选 **Yes** → 仅勾 **Audio > Voice or sound recordings**，用途为 **App functionality**，勾选 **Processed ephemerally（临时处理不存储）** 与 **User can choose whether to provide（可选，默认关闭，仅用户自填 API Key 主动触发）**，**Encrypted in transit = Yes**，**Shared with third parties = No**（开发者本身零收集）。 |
| **Permissions — `RECORD_AUDIO`** | Only used when the user explicitly swipes up on the period key to start voice dictation. Never records in the background and never persists audio files. |
| **App Access** | All functionality is accessible without login / no account required. |
| **Ads** | No, my app does not contain ads. |
| **Content Rating** | Everyone / 全年龄（无暴力、无社交聊天室、无用户生成公开内容）。 |
| **Testing Track（个人开发者账号）** | 先上传 **Internal Testing** 自测安装包；随后开启 **Closed Testing**（需 12 名测试者持续 14 天）即可申请 **Production** 正式上架。 |

---

## 五、商店视觉素材清单

本地脚本 `scripts/generate-play-assets.mjs` 可直接输出（保存在仓库根 `play-store-assets/`，不提交至 Git）：
1. **Hi-res App Icon:** `512 × 512 px` PNG（无透明底，32-bit）
2. **Feature Graphic:** `1024 × 500 px` PNG
3. **手机截图建议（2~8 张，9:16 或 9:20，建议直接从 Pixel 实机截取）：**
   - 截图 1：新手向导 / 零选词框中英混输实景
   - 截图 2：六边形蜂巢改字界面（展示 `⌫` 快捷删词）
   - 截图 3：空格触控板 + 英文单词底线整词高亮
   - 截图 4：句号上划语音听写界面
   - 截图 5：悬浮 / 折叠屏分体键盘布局
