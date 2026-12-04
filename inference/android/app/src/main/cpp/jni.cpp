// The Kotlin side's Engine: one model at a time, stepped one 80 ms frame at a time from one thread.
#include <jni.h>

#include <cstdlib>
#include <ctime>

#include "engine.h"

static std::unique_ptr<hz::Engine> g_engine;

static void throw_java(JNIEnv* env, const std::exception& e) {
  env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
}

extern "C" {

// dir: a model folder with graphs/ and host/. lib_dir: the app's native library folder, where the
// NPU finds libQnnHtpV<arch>Skel.so.
JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_load(JNIEnv* env, jobject, jstring dir, jstring lib_dir) {
  const char* d = env->GetStringUTFChars(dir, nullptr);
  const char* l = env->GetStringUTFChars(lib_dir, nullptr);
  std::string adsp = std::string(l) + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
  std::string path = d;
  env->ReleaseStringUTFChars(dir, d);
  env->ReleaseStringUTFChars(lib_dir, l);
  g_engine.reset();  // free the old model's NPU buffers before loading the next
  try {
    g_engine.reset(new hz::Engine(path, (uint64_t)time(nullptr)));
  } catch (const std::exception& e) {
    throw_java(env, e);
  }
}

JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_unload(JNIEnv*, jobject) { g_engine.reset(); }

JNIEXPORT void JNICALL Java_com_huybik_speechlive_Engine_reset(JNIEnv*, jobject) { g_engine->reset(); }

// pcm[1920] in, out[1920] out, stages[5] the step's milliseconds (codec in, text model, audio codes,
// codec out, CPU work). Returns the text token, or -1 while the model's delays fill.
JNIEXPORT jint JNICALL Java_com_huybik_speechlive_Engine_step(JNIEnv* env, jobject, jfloatArray pcm, jboolean eos,
                                                              jfloatArray out, jfloatArray stages) {
  jfloat* in = env->GetFloatArrayElements(pcm, nullptr);
  jfloat* o = env->GetFloatArrayElements(out, nullptr);
  int32_t text = -1;
  auto before = g_engine->stage_ms();
  try {
    if (!g_engine->step(in, eos, o, &text)) text = -1;
  } catch (const std::exception& e) {
    throw_java(env, e);
  }
  auto after = g_engine->stage_ms();
  jfloat s[5];
  for (int i = 0; i < 5; i++) s[i] = (jfloat)(after[i] - before[i]);
  env->SetFloatArrayRegion(stages, 0, 5, s);
  env->ReleaseFloatArrayElements(pcm, in, JNI_ABORT);
  env->ReleaseFloatArrayElements(out, o, 0);
  return text;
}

}  // extern "C"
