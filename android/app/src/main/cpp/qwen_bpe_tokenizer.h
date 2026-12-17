#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// Zero-dependency C++17 HuggingFace `tokenizer.json` Byte-Level BPE tokenizer
// for Qwen2 / Qwen3 models (vocab_size ~151,936).
//
// Operates directly on integer token IDs during BPE merging (zero inner-loop
// string allocations) and preserves exact raw UTF-8 byte pieces per token ID.

namespace voidinput {
namespace npu {

class QwenBpeTokenizer {
 public:
  bool LoadFromFile(const std::string& path, std::string* err_out = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
      if (err_out) *err_out = "Cannot open tokenizer.json: " + path;
      return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return LoadFromJsonString(oss.str(), err_out);
  }

  bool LoadFromJsonString(const std::string& json, std::string* err_out = nullptr) {
    Clear();
    InitByteTables();

    JsonCursor cur(json);
    cur.SkipWs();
    if (!cur.Consume('{')) {
      if (err_out) *err_out = "tokenizer.json must start with '{'";
      return false;
    }

    bool found_vocab = false;
    bool found_merges = false;

    while (!cur.Eof()) {
      cur.SkipWs();
      if (cur.Peek() == '}') {
        cur.Next();
        break;
      }
      std::string key;
      if (!cur.ParseString(key)) {
        if (err_out) *err_out = "Failed parsing top-level key in tokenizer.json";
        return false;
      }
      cur.SkipWs();
      if (!cur.Consume(':')) {
        if (err_out) *err_out = "Expected ':' after key " + key;
        return false;
      }
      cur.SkipWs();

      if (key == "added_tokens") {
        if (!ParseAddedTokens(cur)) {
          if (err_out) *err_out = "Failed parsing added_tokens";
          return false;
        }
      } else if (key == "model") {
        if (!ParseModelObject(cur, found_vocab, found_merges, err_out)) {
          return false;
        }
      } else {
        if (!cur.SkipValue()) {
          if (err_out) *err_out = "Failed skipping key " + key;
          return false;
        }
      }

      cur.SkipWs();
      if (cur.Peek() == ',') {
        cur.Next();
      }
    }

    if (!found_vocab) {
      if (err_out) *err_out = "tokenizer.json missing model.vocab";
      return false;
    }

    // Build byte -> token_id table.
    byte_to_token_.fill(-1);
    for (int b = 0; b < 256; ++b) {
      auto it = vocab_.find(byte_to_utf8_[b]);
      if (it != vocab_.end()) {
        byte_to_token_[b] = it->second;
      }
    }

    // Build id -> raw UTF-8 bytes table for fast decoding & CJK span auditing.
    int32_t max_id = -1;
    for (const auto& kv : vocab_) {
      if (kv.second > max_id) max_id = kv.second;
    }
    for (const auto& st : added_tokens_) {
      if (st.id > max_id) max_id = st.id;
    }
    vocab_size_ = max_id + 1;
    id_to_bytes_.assign(static_cast<size_t>(vocab_size_), std::string());

    for (const auto& kv : vocab_) {
      if (kv.second >= 0 && kv.second < vocab_size_) {
        id_to_bytes_[kv.second] = DecodeByteLevelToken(kv.first);
      }
    }
    for (const auto& st : added_tokens_) {
      if (st.id >= 0 && st.id < vocab_size_) {
        id_to_bytes_[st.id] = st.content;
      }
      if (st.content == "<|im_end|>" || st.content == "<|endoftext|>") {
        if (eos_id_ < 0 || st.content == "<|im_end|>") {
          eos_id_ = st.id;
        }
      }
    }
    if (eos_id_ < 0) {
      auto it = vocab_.find("<|endoftext|>");
      if (it != vocab_.end()) eos_id_ = it->second;
    }

    // Sort added tokens longest-first for greedy literal matching.
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                return a.content.size() > b.content.size();
              });

    loaded_ = true;
    return true;
  }

  bool IsLoaded() const { return loaded_; }
  int32_t VocabSize() const { return vocab_size_; }
  int32_t EosId() const { return eos_id_; }

  const std::string& TokenBytes(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || id >= vocab_size_) return kEmpty;
    return id_to_bytes_[static_cast<size_t>(id)];
  }

  std::string Decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
      out += TokenBytes(id);
    }
    return out;
  }

  std::vector<int32_t> Encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    // Split around added/special tokens first if any appear in text.
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
      size_t best_match_pos = std::string::npos;
      const AddedToken* best_tok = nullptr;
      if (!added_tokens_.empty()) {
        for (const auto& st : added_tokens_) {
          if (st.content.empty()) continue;
          size_t f = text.find(st.content, pos);
          if (f != std::string::npos) {
            if (best_match_pos == std::string::npos || f < best_match_pos ||
                (f == best_match_pos && st.content.size() > best_tok->content.size())) {
              best_match_pos = f;
              best_tok = &st;
            }
          }
        }
      }

      if (best_tok != nullptr) {
        if (best_match_pos > pos) {
          EncodePlainSegment(std::string_view(text.data() + pos, best_match_pos - pos), out);
        }
        out.push_back(best_tok->id);
        pos = best_match_pos + best_tok->content.size();
      } else {
        EncodePlainSegment(std::string_view(text.data() + pos, n - pos), out);
        break;
      }
    }
    return out;
  }

 private:
  struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
  };

  struct MergeResult {
    int32_t rank = 0;
    int32_t merged_id = -1;
  };

  static inline uint64_t PackPair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint32_t>(b);
  }

  void Clear() {
    loaded_ = false;
    vocab_size_ = 0;
    eos_id_ = -1;
    vocab_.clear();
    merges_.clear();
    added_tokens_.clear();
    id_to_bytes_.clear();
    utf8_to_byte_.clear();
  }

  void InitByteTables() {
    auto encode_utf8 = [](uint32_t cp) -> std::string {
      std::string s;
      if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
      } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
      return s;
    };

    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
      uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
      byte_to_utf8_[b] = encode_utf8(cp);
      utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }
  }

  std::string DecodeByteLevelToken(const std::string& tok) const {
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
      unsigned char c = static_cast<unsigned char>(tok[i]);
      size_t len = 1;
      if ((c & 0x80) == 0) {
        len = 1;
      } else if ((c & 0xE0) == 0xC0) {
        len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        len = 4;
      }
      if (i + len > tok.size()) len = tok.size() - i;
      std::string piece = tok.substr(i, len);
      auto it = utf8_to_byte_.find(piece);
      if (it != utf8_to_byte_.end()) {
        out.push_back(static_cast<char>(it->second));
      } else {
        out.append(piece);
      }
      i += len;
    }
    return out;
  }

  // Decode one UTF-8 codepoint starting at s[pos], advancing pos.
  static uint32_t NextCodepoint(std::string_view s, size_t& pos) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) {
      pos += 1;
      return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
      uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
      pos += 2;
      return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
      uint32_t cp = ((c0 & 0x0F) << 12) |
                    ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
      pos += 3;
      return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
      uint32_t cp = ((c0 & 0x07) << 18) |
                    ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                    ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
      pos += 4;
      return cp;
    }
    pos += 1;
    return c0;
  }

  // Unicode General Category approximations matching Qwen2/Qwen3 pre-tokenizer regex:
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  static bool IsUnicodeLetter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;    // CJK Unified Ideographs
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;    // CJK Ext A
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;  // CJK Ext B..F + Compat
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;    // CJK Compatibility Ideographs
    if (cp >= 0x3041 && cp <= 0x3096) return true;    // Hiragana
    if (cp >= 0x30A1 && cp <= 0x30FA) return true;    // Katakana
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;    // Hangul Syllables
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;  // Latin-1/Ext
    if (cp >= 0x0370 && cp <= 0x052F) return true;    // Greek + Cyrillic
    if (cp >= 0x0590 && cp <= 0x06FF) return true;    // Hebrew + Arabic
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;    // Fullwidth A-Z
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;    // Fullwidth a-z
    if (cp == 0x3005 || cp == 0x3006 || cp == 0x30FC) return true;
    return false;
  }

  static bool IsUnicodeNumber(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;  // Fullwidth 0-9
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x2150 && cp <= 0x218F) return true;
    return false;
  }

  static bool IsUnicodeSpace(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
  }

  struct CpInfo {
    uint32_t cp;
    size_t byte_start;
    size_t byte_end;
  };

  static bool MatchContraction(const std::vector<CpInfo>& cps, size_t idx, size_t& end_idx) {
    if (idx + 1 >= cps.size() || cps[idx].cp != '\'') return false;
    auto lower = [](uint32_t c) -> uint32_t {
      return (c >= 'A' && c <= 'Z') ? (c + 32) : c;
    };
    uint32_t c1 = lower(cps[idx + 1].cp);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
      end_idx = idx + 2;
      return true;
    }
    if (idx + 2 < cps.size()) {
      uint32_t c2 = lower(cps[idx + 2].cp);
      if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
        end_idx = idx + 3;
        return true;
      }
    }
    return false;
  }

  void EncodePlainSegment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;

    std::vector<CpInfo> cps;
    cps.reserve(seg.size());
    size_t p = 0;
    while (p < seg.size()) {
      size_t start = p;
      uint32_t cp = NextCodepoint(seg, p);
      cps.push_back({cp, start, p});
    }

    const size_t m = cps.size();
    size_t i = 0;
    while (i < m) {
      size_t next_i = i;

      // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
      if (MatchContraction(cps, i, next_i)) {
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }

      // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
      uint32_t c0 = cps[i].cp;
      if (IsUnicodeLetter(c0)) {
        next_i = i + 1;
        while (next_i < m && IsUnicodeLetter(cps[next_i].cp)) ++next_i;
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }
      if (c0 != '\r' && c0 != '\n' && !IsUnicodeNumber(c0) && i + 1 < m &&
          IsUnicodeLetter(cps[i + 1].cp)) {
        next_i = i + 2;
        while (next_i < m && IsUnicodeLetter(cps[next_i].cp)) ++next_i;
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }

      // Branch 3: \p{N} (single digit in Qwen2/Qwen3!)
      if (IsUnicodeNumber(c0)) {
        next_i = i + 1;
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[i].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }

      // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
      auto is_non_ws_ln = [](uint32_t cp) {
        return !IsUnicodeSpace(cp) && !IsUnicodeLetter(cp) && !IsUnicodeNumber(cp);
      };
      if (is_non_ws_ln(c0) || (c0 == ' ' && i + 1 < m && is_non_ws_ln(cps[i + 1].cp))) {
        next_i = (c0 == ' ') ? (i + 2) : (i + 1);
        while (next_i < m && is_non_ws_ln(cps[next_i].cp)) ++next_i;
        while (next_i < m && (cps[next_i].cp == '\r' || cps[next_i].cp == '\n')) ++next_i;
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }

      // Branch 5: \s*[\r\n]+
      if (IsUnicodeSpace(c0)) {
        size_t j = i;
        size_t last_nl = std::string::npos;
        while (j < m && IsUnicodeSpace(cps[j].cp)) {
          if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
          ++j;
        }
        if (last_nl != std::string::npos) {
          next_i = last_nl + 1;
          EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
          i = next_i;
          continue;
        }
        // Branch 6: \s+(?!\S)
        if (j < m && j > i + 1) {
          next_i = j - 1;
          EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
          i = next_i;
          continue;
        }
        // Branch 7: \s+
        next_i = j;
        EncodeBpePiece(seg.substr(cps[i].byte_start, cps[next_i - 1].byte_end - cps[i].byte_start), out);
        i = next_i;
        continue;
      }

      // Safety fallback: consume one codepoint.
      EncodeBpePiece(seg.substr(cps[i].byte_start, cps[i].byte_end - cps[i].byte_start), out);
      ++i;
    }
  }

  void EncodeBpePiece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    // Fast path: check direct lookup if piece is short (<= 24 bytes).
    if (piece.size() <= 24) {
      std::string encoded_bytes;
      encoded_bytes.reserve(piece.size() * 2);
      for (unsigned char b : piece) {
        encoded_bytes += byte_to_utf8_[b];
      }
      auto it = vocab_.find(encoded_bytes);
      if (it != vocab_.end()) {
        out.push_back(it->second);
        return;
      }
    }

    // Initialize token list from raw bytes.
    std::vector<int32_t> ids;
    ids.reserve(piece.size());
    for (unsigned char b : piece) {
      int32_t tid = byte_to_token_[b];
      if (tid >= 0) ids.push_back(tid);
    }
    if (ids.size() <= 1) {
      for (int32_t id : ids) out.push_back(id);
      return;
    }

    // Standard greedy BPE merge loop operating purely on int32 token IDs.
    while (ids.size() >= 2) {
      int32_t best_rank = std::numeric_limits<int32_t>::max();
      int32_t best_merged = -1;
      int32_t best_a = -1;
      int32_t best_b = -1;

      for (size_t k = 0; k + 1 < ids.size(); ++k) {
        auto it = merges_.find(PackPair(ids[k], ids[k + 1]));
        if (it != merges_.end() && it->second.rank < best_rank) {
          best_rank = it->second.rank;
          best_merged = it->second.merged_id;
          best_a = ids[k];
          best_b = ids[k + 1];
        }
      }
      if (best_merged < 0) break;

      size_t write_idx = 0;
      for (size_t k = 0; k < ids.size();) {
        if (k + 1 < ids.size() && ids[k] == best_a && ids[k + 1] == best_b) {
          ids[write_idx++] = best_merged;
          k += 2;
        } else {
          ids[write_idx++] = ids[k++];
        }
      }
      ids.resize(write_idx);
    }

    for (int32_t id : ids) out.push_back(id);
  }

  // ---- Minimal self-contained JSON cursor for tokenizer.json ----
  struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    explicit JsonCursor(const std::string& str) : s(str) {}
    bool Eof() const { return pos >= s.size(); }
    char Peek() const { return Eof() ? '\0' : s[pos]; }
    char Next() { return Eof() ? '\0' : s[pos++]; }

    void SkipWs() {
      while (!Eof()) {
        char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
          ++pos;
        } else {
          break;
        }
      }
    }

    bool Consume(char expected) {
      if (Peek() == expected) {
        ++pos;
        return true;
      }
      return false;
    }

    static void AppendUtf8(std::string& out, uint32_t cp) {
      if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
      } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
    }

    bool ParseHex4(uint32_t& out) {
      if (pos + 4 > s.size()) return false;
      uint32_t v = 0;
      for (int i = 0; i < 4; ++i) {
        char c = s[pos++];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (c - '0');
        else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
        else return false;
      }
      out = v;
      return true;
    }

    bool ParseString(std::string& out) {
      out.clear();
      if (!Consume('"')) return false;
      while (!Eof()) {
        char c = Next();
        if (c == '"') return true;
        if (c == '\\') {
          if (Eof()) return false;
          char esc = Next();
          switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
              uint32_t u1 = 0;
              if (!ParseHex4(u1)) return false;
              if (u1 >= 0xD800 && u1 <= 0xDBFF && pos + 6 <= s.size() &&
                  s[pos] == '\\' && s[pos + 1] == 'u') {
                pos += 2;
                uint32_t u2 = 0;
                if (!ParseHex4(u2)) return false;
                uint32_t cp = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                AppendUtf8(out, cp);
              } else {
                AppendUtf8(out, u1);
              }
              break;
            }
            default:
              out.push_back(esc);
              break;
          }
        } else {
          out.push_back(c);
        }
      }
      return false;
    }

    bool ParseInt64(int64_t& out) {
      SkipWs();
      size_t start = pos;
      if (Peek() == '-') ++pos;
      if (Eof() || !std::isdigit(static_cast<unsigned char>(Peek()))) return false;
      while (!Eof() && std::isdigit(static_cast<unsigned char>(Peek()))) ++pos;
      out = std::stoll(s.substr(start, pos - start));
      return true;
    }

    bool ParseBool(bool& out) {
      SkipWs();
      if (s.compare(pos, 4, "true") == 0) {
        pos += 4;
        out = true;
        return true;
      }
      if (s.compare(pos, 5, "false") == 0) {
        pos += 5;
        out = false;
        return true;
      }
      return false;
    }

    bool SkipValue() {
      SkipWs();
      if (Eof()) return false;
      char c = Peek();
      if (c == '"') {
        std::string dummy;
        return ParseString(dummy);
      }
      if (c == '{') {
        Next();
        SkipWs();
        if (Consume('}')) return true;
        while (!Eof()) {
          std::string dummy_k;
          if (!ParseString(dummy_k)) return false;
          SkipWs();
          if (!Consume(':')) return false;
          if (!SkipValue()) return false;
          SkipWs();
          if (Consume(',')) {
            SkipWs();
            continue;
          }
          return Consume('}');
        }
        return false;
      }
      if (c == '[') {
        Next();
        SkipWs();
        if (Consume(']')) return true;
        while (!Eof()) {
          if (!SkipValue()) return false;
          SkipWs();
          if (Consume(',')) {
            SkipWs();
            continue;
          }
          return Consume(']');
        }
        return false;
      }
      if (c == 't' && s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
      if (c == 'f' && s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
      if (c == 'n' && s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
      // Number
      if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        if (c == '-') ++pos;
        while (!Eof()) {
          char nc = Peek();
          if (std::isdigit(static_cast<unsigned char>(nc)) || nc == '.' ||
              nc == 'e' || nc == 'E' || nc == '+' || nc == '-') {
            ++pos;
          } else {
            break;
          }
        }
        return true;
      }
      return false;
    }
  };

  bool ParseAddedTokens(JsonCursor& cur) {
    if (!cur.Consume('[')) return false;
    cur.SkipWs();
    if (cur.Consume(']')) return true;
    while (!cur.Eof()) {
      cur.SkipWs();
      if (!cur.Consume('{')) return false;
      AddedToken tok;
      cur.SkipWs();
      if (!cur.Consume('}')) {
        while (!cur.Eof()) {
          cur.SkipWs();
          std::string k;
          if (!cur.ParseString(k)) return false;
          cur.SkipWs();
          if (!cur.Consume(':')) return false;
          cur.SkipWs();
          if (k == "id") {
            int64_t v = -1;
            if (!cur.ParseInt64(v)) return false;
            tok.id = static_cast<int32_t>(v);
          } else if (k == "content") {
            if (!cur.ParseString(tok.content)) return false;
          } else if (k == "special") {
            if (!cur.ParseBool(tok.special)) return false;
          } else {
            if (!cur.SkipValue()) return false;
          }
          cur.SkipWs();
          if (cur.Consume(',')) continue;
          if (cur.Consume('}')) break;
          return false;
        }
      }
      if (tok.id >= 0 && !tok.content.empty()) {
        added_tokens_.push_back(std::move(tok));
      }
      cur.SkipWs();
      if (cur.Consume(',')) continue;
      if (cur.Consume(']')) return true;
      return false;
    }
    return false;
  }

  bool ParseModelObject(JsonCursor& cur, bool& found_vocab, bool& found_merges, std::string* err_out) {
    if (!cur.Consume('{')) {
      if (err_out) *err_out = "model must be a JSON object";
      return false;
    }
    std::vector<std::pair<std::string, std::string>> raw_merges;
    cur.SkipWs();
    if (cur.Consume('}')) return true;

    while (!cur.Eof()) {
      cur.SkipWs();
      std::string k;
      if (!cur.ParseString(k)) return false;
      cur.SkipWs();
      if (!cur.Consume(':')) return false;
      cur.SkipWs();

      if (k == "vocab") {
        if (!ParseVocab(cur)) {
          if (err_out) *err_out = "Failed parsing model.vocab";
          return false;
        }
        found_vocab = true;
      } else if (k == "merges") {
        if (!ParseMerges(cur, raw_merges)) {
          if (err_out) *err_out = "Failed parsing model.merges";
          return false;
        }
        found_merges = true;
      } else {
        if (!cur.SkipValue()) return false;
      }

      cur.SkipWs();
      if (cur.Consume(',')) continue;
      if (cur.Consume('}')) break;
      return false;
    }

    // Index merges by (id_a, id_b) -> {rank, id_ab}.
    merges_.reserve(raw_merges.size() * 2);
    for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
      const auto& p = raw_merges[rank];
      auto ia = vocab_.find(p.first);
      auto ib = vocab_.find(p.second);
      if (ia == vocab_.end() || ib == vocab_.end()) continue;
      auto iab = vocab_.find(p.first + p.second);
      if (iab == vocab_.end()) continue;
      merges_.emplace(PackPair(ia->second, ib->second),
                      MergeResult{static_cast<int32_t>(rank), iab->second});
    }
    return true;
  }

  bool ParseVocab(JsonCursor& cur) {
    if (!cur.Consume('{')) return false;
    vocab_.reserve(160000);
    cur.SkipWs();
    if (cur.Consume('}')) return true;
    while (!cur.Eof()) {
      cur.SkipWs();
      std::string tok;
      if (!cur.ParseString(tok)) return false;
      cur.SkipWs();
      if (!cur.Consume(':')) return false;
      int64_t id = -1;
      if (!cur.ParseInt64(id)) return false;
      vocab_.emplace(std::move(tok), static_cast<int32_t>(id));
      cur.SkipWs();
      if (cur.Consume(',')) continue;
      if (cur.Consume('}')) return true;
      return false;
    }
    return false;
  }

  bool ParseMerges(JsonCursor& cur, std::vector<std::pair<std::string, std::string>>& out) {
    if (!cur.Consume('[')) return false;
    out.reserve(160000);
    cur.SkipWs();
    if (cur.Consume(']')) return true;
    while (!cur.Eof()) {
      cur.SkipWs();
      if (cur.Peek() == '"') {
        // Format 1: "a b"
        std::string pair_str;
        if (!cur.ParseString(pair_str)) return false;
        size_t sp = pair_str.find(' ');
        if (sp != std::string::npos) {
          out.emplace_back(pair_str.substr(0, sp), pair_str.substr(sp + 1));
        }
      } else if (cur.Peek() == '[') {
        // Format 2: ["a", "b"]
        cur.Next();
        cur.SkipWs();
        std::string a, b;
        if (!cur.ParseString(a)) return false;
        cur.SkipWs();
        if (!cur.Consume(',')) return false;
        cur.SkipWs();
        if (!cur.ParseString(b)) return false;
        cur.SkipWs();
        if (!cur.Consume(']')) return false;
        out.emplace_back(std::move(a), std::move(b));
      } else {
        return false;
      }
      cur.SkipWs();
      if (cur.Consume(',')) continue;
      if (cur.Consume(']')) return true;
      return false;
    }
    return false;
  }

  bool loaded_ = false;
  int32_t vocab_size_ = 0;
  int32_t eos_id_ = -1;

  std::array<std::string, 256> byte_to_utf8_{};
  std::array<int32_t, 256> byte_to_token_{};
  std::unordered_map<std::string, uint8_t> utf8_to_byte_;

  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<uint64_t, MergeResult> merges_;
  std::vector<AddedToken> added_tokens_;
  std::vector<std::string> id_to_bytes_;
};

}  // namespace npu
}  // namespace voidinput
