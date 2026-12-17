#include <jni.h>

#include <cstdint>
#include <string>
#include <vector>

#include "openjev_litert_npu_engine.h"

namespace {

using voidinput::npu::LiteRtSystemOneEngine;

std::string jstring_to_utf8(JNIEnv* env, jstring jstr) {
  if (!jstr) return {};
  const char* chars = env->GetStringUTFChars(jstr, nullptr);
  if (!chars) return {};
  std::string out(chars);
  env->ReleaseStringUTFChars(jstr, chars);
  return out;
}

std::vector<std::string> jstring_array_to_vec(JNIEnv* env, jobjectArray arr) {
  std::vector<std::string> out;
  if (!arr) return out;
  const jsize n = env->GetArrayLength(arr);
  out.reserve(static_cast<size_t>(n));
  for (jsize i = 0; i < n; ++i) {
    auto* js = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    out.push_back(jstring_to_utf8(env, js));
    if (js) env->DeleteLocalRef(js);
  }
  return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeLoadModel(
    JNIEnv* env,
    jobject /* thiz */,
    jstring j_model_path,
    jstring j_native_lib_dir,
    jstring j_cache_dir) {
  if (!j_model_path) return 0L;
  const std::string model_path = jstring_to_utf8(env, j_model_path);
  const std::string native_lib_dir = jstring_to_utf8(env, j_native_lib_dir);
  const std::string cache_dir = jstring_to_utf8(env, j_cache_dir);

  auto* engine = new LiteRtSystemOneEngine();
  std::string err;
  if (!engine->Load(model_path, native_lib_dir, cache_dir, "", /*allow_npu=*/true, &err)) {
    VI_NPU_LOGE("nativeLoadModel(%s) failed: %s", model_path.c_str(), err.c_str());
    delete engine;
    return 0L;
  }
  return reinterpret_cast<jlong>(engine);
}

JNIEXPORT void JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeCancel(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong j_handle) {
  if (j_handle == 0L) return;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  engine->Cancel();
}

JNIEXPORT void JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeRelease(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong j_handle) {
  if (j_handle == 0L) return;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  engine->Cancel();
  delete engine;
}

JNIEXPORT jlong JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeGetCurrentGen(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong j_handle) {
  if (j_handle == 0L) return 0L;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  return static_cast<jlong>(engine->GetCurrentGen());
}

JNIEXPORT jstring JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeGetBackendInfo(
    JNIEnv* env,
    jobject /* thiz */,
    jlong j_handle) {
  if (j_handle == 0L) return env->NewStringUTF("unloaded");
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  const std::string info = engine->GetBackendInfo();
  return env->NewStringUTF(info.c_str());
}

JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeNpuAuditSpans(
    JNIEnv* env,
    jobject /* thiz */,
    jlong j_handle,
    jstring j_full_prompt,
    jintArray j_span_starts,
    jintArray j_span_ends,
    jlong j_expected_gen) {
  if (j_handle == 0L || !j_full_prompt || !j_span_starts || !j_span_ends) return nullptr;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  const jsize n_spans = env->GetArrayLength(j_span_starts);
  if (n_spans <= 0 || env->GetArrayLength(j_span_ends) != n_spans) {
    return env->NewDoubleArray(0);
  }

  std::vector<jint> raw_starts(static_cast<size_t>(n_spans));
  std::vector<jint> raw_ends(static_cast<size_t>(n_spans));
  env->GetIntArrayRegion(j_span_starts, 0, n_spans, raw_starts.data());
  env->GetIntArrayRegion(j_span_ends, 0, n_spans, raw_ends.data());

  std::vector<int32_t> starts(raw_starts.begin(), raw_starts.end());
  std::vector<int32_t> ends(raw_ends.begin(), raw_ends.end());
  const std::string prompt = jstring_to_utf8(env, j_full_prompt);

  std::vector<double> suspicions;
  if (!engine->AuditSpans(prompt, starts, ends, static_cast<int64_t>(j_expected_gen), suspicions)) {
    return nullptr;
  }

  jdoubleArray out = env->NewDoubleArray(static_cast<jsize>(suspicions.size()));
  if (out && !suspicions.empty()) {
    env->SetDoubleArrayRegion(out, 0, static_cast<jsize>(suspicions.size()), suspicions.data());
  }
  return out;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeNpuScoreCandidates(
    JNIEnv* env,
    jobject /* thiz */,
    jlong j_handle,
    jstring j_prefix,
    jobjectArray j_tails,
    jlong j_expected_gen) {
  if (j_handle == 0L || !j_prefix || !j_tails) return nullptr;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  const std::string prefix = jstring_to_utf8(env, j_prefix);
  const std::vector<std::string> tails = jstring_array_to_vec(env, j_tails);

  std::vector<double> scores;
  if (!engine->ScoreCandidates(prefix, tails, static_cast<int64_t>(j_expected_gen), scores)) {
    return nullptr;
  }

  jdoubleArray out = env->NewDoubleArray(static_cast<jsize>(scores.size()));
  if (out && !scores.empty()) {
    env->SetDoubleArrayRegion(out, 0, static_cast<jsize>(scores.size()), scores.data());
  }
  return out;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeNpuScoreCandidatesWithSpanStats(
    JNIEnv* env,
    jobject /* thiz */,
    jlong j_handle,
    jstring j_prefix,
    jstring j_beam_prefix,
    jobjectArray j_tails,
    jobjectArray j_opt_texts,
    jlong j_expected_gen) {
  if (j_handle == 0L || !j_prefix || !j_beam_prefix || !j_tails || !j_opt_texts) return nullptr;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  const std::string prefix = jstring_to_utf8(env, j_prefix);
  const std::string beam_prefix = jstring_to_utf8(env, j_beam_prefix);
  const std::vector<std::string> tails = jstring_array_to_vec(env, j_tails);
  const std::vector<std::string> opt_texts = jstring_array_to_vec(env, j_opt_texts);

  std::vector<double> packed;
  if (!engine->ScoreCandidatesWithSpanStats(
          prefix, beam_prefix, tails, opt_texts, static_cast<int64_t>(j_expected_gen), packed)) {
    return nullptr;
  }

  jdoubleArray out = env->NewDoubleArray(static_cast<jsize>(packed.size()));
  if (out && !packed.empty()) {
    env->SetDoubleArrayRegion(out, 0, static_cast<jsize>(packed.size()), packed.data());
  }
  return out;
}

JNIEXPORT jobjectArray JNICALL
Java_com_voidinput_android_OpenJevLiteRtNpuNative_nativeNpuPhoneticBeamSearch(
    JNIEnv* env,
    jobject /* thiz */,
    jlong j_handle,
    jstring j_beam_prefix,
    jobjectArray j_syllables,
    jint j_top_final,
    jlong j_expected_gen) {
  if (j_handle == 0L || !j_beam_prefix || !j_syllables) return nullptr;
  auto* engine = reinterpret_cast<LiteRtSystemOneEngine*>(j_handle);
  jclass str_cls = env->FindClass("java/lang/String");
  if (!str_cls) return nullptr;

  const jsize L = env->GetArrayLength(j_syllables);
  std::vector<std::vector<std::string>> syllables(static_cast<size_t>(L));
  for (jsize s = 0; s < L; ++s) {
    auto* inner = static_cast<jobjectArray>(env->GetObjectArrayElement(j_syllables, s));
    syllables[static_cast<size_t>(s)] = jstring_array_to_vec(env, inner);
    if (inner) env->DeleteLocalRef(inner);
  }

  const std::string beam_prefix = jstring_to_utf8(env, j_beam_prefix);
  std::vector<std::string> results;
  if (!engine->PhoneticBeamSearch(
          beam_prefix, syllables, static_cast<int32_t>(j_top_final),
          static_cast<int64_t>(j_expected_gen), results)) {
    return nullptr;
  }

  jobjectArray out = env->NewObjectArray(static_cast<jsize>(results.size()), str_cls, nullptr);
  if (!out) return nullptr;
  for (size_t i = 0; i < results.size(); ++i) {
    jstring js = env->NewStringUTF(results[i].c_str());
    env->SetObjectArrayElement(out, static_cast<jsize>(i), js);
    if (js) env->DeleteLocalRef(js);
  }
  return out;
}

}  // extern "C"
