// The Kotlin side's Engine (one model at a time, stepped one 80 ms frame at a time from one thread)
// and NpuService (a helper process that runs some of the model's graphs).
#include <android/binder_ibinder_jni.h>
#include <jni.h>

#include <ctime>

#include "engine.h"
#include "remote.h"

static std::unique_ptr<hz::Engine> g_engine;

static void throw_java(JNIEnv* env, const std::exception& e) {
  env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
}

extern "C" {

// dir: a model folder with host/model.json, graphs/ and host/. lib_dir: the app's native library
// folder, where the NPU finds libQnnHtpV<arch>Skel.so. helpers: the binders of the NpuServices
// that run processes 1, 2, ... of model.json.
JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_load(JNIEnv* env, jobject, jstring dir, jstring lib_dir,
                                                              jobjectArray helpers) {
  const char* d = env->GetStringUTFChars(dir, nullptr);
  const char* l = env->GetStringUTFChars(lib_dir, nullptr);
  std::string path = d, lib = l;
  env->ReleaseStringUTFChars(dir, d);
  env->ReleaseStringUTFChars(lib_dir, l);
  hz::set_adsp_path(lib);
  std::vector<jobject> binders;
  for (jsize i = 0; i < env->GetArrayLength(helpers); i++) binders.push_back(env->GetObjectArrayElement(helpers, i));
  g_engine.reset();  // free the old model's NPU buffers before loading the next
  try {
    g_engine.reset(new hz::Engine(path, (uint64_t)time(nullptr), [&](const hz::Config& c, int p) {
      if (p > (int)binders.size()) throw std::runtime_error("no helper process for process " + std::to_string(p));
      AIBinder* b = AIBinder_fromJavaBinder(env, binders[p - 1]);
      if (!b) throw std::runtime_error("helper process " + std::to_string(p) + " has no binder");
      return hz::remote_stages(b, path, c, p);
    }));
  } catch (const std::exception& e) {
    throw_java(env, e);
  }
}

JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_unload(JNIEnv*, jobject) { g_engine.reset(); }

JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_reset(JNIEnv* env, jobject) {
  if (!g_engine) return throw_java(env, std::runtime_error("no model is loaded"));
  try {
    g_engine->reset();
  } catch (const std::exception& e) {
    throw_java(env, e);
  }
}

// pcm[1920] in, out[1920] out, stages[5] the step's milliseconds (codec in, text model, audio codes,
// codec out, CPU work). Returns the text token, or -1 while the model's delays fill.
JNIEXPORT jint JNICALL Java_com_huybik_speechlive_Engine_step(JNIEnv* env, jobject, jfloatArray pcm, jboolean eos,
                                                              jfloatArray out, jfloatArray stages) {
  if (!g_engine) {
    throw_java(env, std::runtime_error("no model is loaded"));
    return -1;
  }
  jfloat* in = env->GetFloatArrayElements(pcm, nullptr);
  jfloat* o = env->GetFloatArrayElements(out, nullptr);
  int32_t text = -1;
  auto before = g_engine->stage_ms();
  bool ok = true;
  try {
    if (!g_engine->step(in, eos, o, &text)) text = -1;
  } catch (const std::exception& e) {
    ok = false;
    env->ReleaseFloatArrayElements(pcm, in, JNI_ABORT);
    env->ReleaseFloatArrayElements(out, o, JNI_ABORT);
    throw_java(env, e);  // nothing more may touch JNI until Kotlin sees it
  }
  if (!ok) return -1;
  auto after = g_engine->stage_ms();
  jfloat s[5];
  for (int i = 0; i < 5; i++) s[i] = (jfloat)(after[i] - before[i]);
  env->SetFloatArrayRegion(stages, 0, 5, s);
  env->ReleaseFloatArrayElements(pcm, in, JNI_ABORT);
  env->ReleaseFloatArrayElements(out, o, 0);
  return text;
}

// The binder an NpuService hands the engine: its process's host for the model's graphs.
JNIEXPORT jobject JNICALL Java_com_huybik_speechlive_Engine_hostBinder(JNIEnv* env, jobject, jstring lib_dir) {
  const char* l = env->GetStringUTFChars(lib_dir, nullptr);
  AIBinder* b = AIBinder_new(hz::npu_class(), new hz::Host(l));
  env->ReleaseStringUTFChars(lib_dir, l);
  jobject j = AIBinder_toJavaBinder(env, b);
  AIBinder_decStrong(b);
  return j;
}

}  // extern "C"
