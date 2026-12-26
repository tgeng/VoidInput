# Privacy Policy — 忘筌输入法 (VoidInput)

**Effective Date / 生效日期:** 2026-12-24  
**Package Name / 应用包名:** `io.github.tgeng.voidinput`  
**Contact / 联系方式:** https://github.com/tgeng/VoidInput/issues

---

## 中文版

忘筌输入法（VoidInput）以**本地优先、零数据采集**为设计原则。我们没有云端账号系统，不运营用户数据收集服务器，也不会追踪或出售您的输入内容。

### 1. 默认完全离线运行
- 在默认配置下，所有拼音/双拼解码、英文滑行输入、触控板光标定位、蜂巢选字、用户自学习词库以及端侧 GGUF 小模型推理均 **100% 在您的设备本地完成**。
- 在密码输入框与终端敏感区域中，输入法会自动旁路中文解码并停用词库学习。

### 2. 权限使用说明
- **麦克风（`RECORD_AUDIO`）**：仅在您主动上划句号键触发语音听写时使用，用于录音与语音转文字。我们不会在后台录音，也不会持久化保存您的录音文件。
- **网络访问（`INTERNET` / `ACCESS_NETWORK_STATE`）**：仅在以下您主动触发的可选场景下使用：
  1. **下载开源端侧模型**：在设置页主动点击下载 GGUF 模型时，通过 HTTPS 从公开 Hugging Face 仓库下载模型文件（请求中不包含任何用户输入数据）。
  2. **可选每日网络热词同步**：开启「每日自动同步网络热词」时，应用每 24 小时在 Wi-Fi 下通过 HTTPS 单向只读拉取一份公开静态热词 JSON（不携带任何用户标识或输入内容），可随时在设置页关闭。
  3. **可选 Gemini 语音听写**：仅当您在设置页主动填入您自己的 Google AI Studio API Key 并选择“Gemini 音频直传”模式时，录音音频与光标前少量文本上下文会通过 HTTPS 直接发送至您配置的 Gemini API 地址（默认 `generativelanguage.googleapis.com`）以完成转写与标点整理；断网时自动回退至本地离线语音识别。您的 API Key 使用 Android Keystore 硬件级 AES-256-GCM 加密保存在本机私有存储中，不会上传至任何第三方服务器，也不参与云备份。
  4. **可选自定义 OpenJev 服务**：仅当您主动配置自己的 OpenJev 服务地址时，待重排候选词会发送至您指定的服务器。
- **震动（`VIBRATE`）**：用于按键与触控板压感触觉反馈（系统免打扰/睡眠模式下自动静音按键震动）。

### 3. 本地诊断数据（默认关闭）
- **本地改字日志**默认关闭；仅在您主动开启后，才会将改字记录保存在应用私有目录内，随时可在设置页一键清空，绝不自动上传。
- **压感校准样本**仅保存在应用私有目录中用于计算本机压感阈值，随时可在设置页一键清空。

### 4. 数据备份与删除
- 本应用已禁用云端自动备份（`allowBackup="false"`），确保您的个人词库、诊断日志与 API Key 不会离开设备。
- 卸载应用或在系统设置中清除应用数据，即可彻底删除所有本机存储的数据与已下载模型。

---

## English Version

**VoidInput (忘筌输入法)** is designed to be **offline-first with zero telemetry**. We do not operate user-tracking servers, require user accounts, collect analytics, or sell any user data.

### 1. Offline-First by Default
- Out of the box, all Pinyin / Shuangpin decoding, English swipe typing, trackpad cursor control, Honeycomb reselection, personal lexicon learning, and optional on-device GGUF model inference run **100% locally on your device**.
- Password fields automatically bypass Chinese decoding and personal lexicon learning.

### 2. Permissions & Optional Network Features
- **Microphone (`RECORD_AUDIO`)**: Accessed only when you explicitly invoke voice dictation (swiping up on the period key). Audio is never recorded in the background and is never stored permanently on disk.
- **Network (`INTERNET` / `ACCESS_NETWORK_STATE`)**: Used solely when you explicitly opt into one of the following features:
  1. **Downloading optional on-device GGUF models**: Downloads public open-source model weights over HTTPS from Hugging Face when initiated by you. No personal text is sent.
  2. **Optional Daily Trending Hotwords Sync**: When enabled in Settings, performs a read-only HTTPS GET once every 24 hours over Wi-Fi to fetch a public static trending words JSON file. No user identifiers or keystrokes are ever transmitted; can be toggled off at any time.
  3. **Optional Gemini Voice Dictation**: Only if you explicitly enter your own Google AI Studio API key and select "Gemini Audio" mode, your voice clip and a short preceding text snippet (up to 160 characters) are transmitted directly over HTTPS to your configured Gemini API endpoint (`generativelanguage.googleapis.com` by default) to return punctuated Simplified Chinese / English text. When offline, dictation automatically falls back to on-device speech recognition. Your API key is encrypted at rest using Android Keystore (AES-256-GCM) and excluded from cloud backups.
  4. **Optional Self-Hosted OpenJev Server**: Only if you explicitly configure a custom OpenJev server URL.
- **Vibration (`VIBRATE`)**: Used for tactile key and trackpad haptic feedback.

### 3. Local Diagnostics (Opt-In, Off by Default)
- **Local Correction Log** is **off by default**. If you manually enable it in Settings, entries are stored strictly in app-private internal storage and can be cleared with one tap.
- **Force Touch Calibration** samples are stored strictly in app-private internal storage and can be cleared with one tap.

### 4. Data Retention & Deletion
- Cloud Auto Backup is disabled (`allowBackup="false"`), keeping your API key, personal lexicon, and downloaded models strictly on your device.
- Clearing app data in Android Settings or uninstalling VoidInput permanently deletes all locally stored data.
