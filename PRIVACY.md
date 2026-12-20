# Privacy Policy — 忘筌 · VoidInput

Last updated: 2026-12-19

## English

**VoidInput (忘筌)** is a local-first Chinese–English mixed input method extension for Chrome. Your privacy is a core architectural principle:

1. **Zero Data Collection & Zero Telemetry**
   - VoidInput does **not** collect, log, sell, or transmit your keystrokes, typed text, browsing history, or page content to any developer-operated server or third-party analytics service.
2. **100% Local Processing by Default**
   - Pinyin decoding, lexicon lookup, page hotword extraction (used transiently in memory to improve terminology accuracy on the active page), and heuristic rescoring run entirely inside your browser.
   - Password fields (`input[type="password"]`) and terminal containers are automatically bypassed.
3. **Local Storage Only (`chrome.storage.local`)**
   - Settings, per-site activation preferences, and your personal adaptive word-frequency lexicon are stored locally on your device via `chrome.storage.local` and never leave your browser unless you explicitly export them.
4. **Optional User-Configured Local AI Backends**
   - If you explicitly enable local AI rescoring in the Options page, VoidInput may use Chrome's built-in on-device AI API or send only the active sentence snippet (with candidate options) to your own locally running server (`http://127.0.0.1` / `http://localhost`, such as OpenJev or Ollama). No remote cloud server is contacted by default.
5. **Permissions Explained**
   - `storage`: Save IME preferences, per-site on/off state, and local user lexicon.
   - `activeTab`: Display the current tab's site scope in the extension popup.
   - `http://127.0.0.1/*` & `http://localhost/*`: Communicate with an optional user-run local AI server when enabled.
   - Content script access on webpages: Required for an input method to convert keystrokes into text inside editable fields.
6. **Contact**
   - Questions or privacy inquiries: https://github.com/tgeng/VoidInput/issues

---

## 中文

**忘筌（VoidInput）** 是一款本地优先的 Chrome 中英混输输入法扩展。我们遵循以下隐私原则：

1. **零数据收集、零遥测**
   - 忘筌**不会**向开发者服务器或任何第三方分析服务收集、记录、出售或上传您的击键记录、输入内容、浏览历史或网页文本。
2. **默认 100% 本地运行**
   - 双拼/全拼解码、词典查表、当前页面热词提取（仅在内存中临时用于提升专有名词准确率）以及启发式重排均完全在本地浏览器内完成。
   - 密码框（`input[type="password"]`）与终端容器会自动进入直通旁路保护。
3. **仅限本地存储（`chrome.storage.local`）**
   - 输入法设置、单站点开关记忆及个人自学习词频仅保存在本机 `chrome.storage.local` 中，除非您主动导出，否则不会离开浏览器。
4. **可选的本机 AI 重排服务**
   - 仅当您在设置页主动开启时，忘筌才会调用 Chrome 内置端侧 AI，或将当前正在编辑的句段及候选列表发送到您本机运行的服务（`http://127.0.0.1` / `http://localhost`，如 OpenJev / Ollama）。默认不连接任何外部云端服务器。
5. **权限用途说明**
   - `storage`：保存输入法配置、单站点开关状态和本地自学习词库。
   - `activeTab`：在扩展弹窗中展示当前标签页的站点作用域状态。
   - `http://127.0.0.1/*` 与 `http://localhost/*`：在用户主动开启时连接本机运行的 AI 重排服务。
   - 网页内容脚本权限：作为浏览器输入法，在网页可编辑区域内完成按键解码与文字上屏。
6. **联系方式**
   - 如有隐私相关问题，请提交 Issue：https://github.com/tgeng/VoidInput/issues
