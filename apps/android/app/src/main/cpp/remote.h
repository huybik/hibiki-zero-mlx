// LM stages in another process of the app, over binder (libbinder_ndk). The app's NpuService runs
// a Host in its own process (":npu1", ":npu2"), which holds the stages model.json gives that
// process; the engine's RemoteTemporal and RemoteDepformer send it one frame at a time. Only the
// frame's small tensors cross: each stage keeps its own KV caches.
#pragma once

#include <android/binder_ibinder.h>
#include <android/binder_parcel.h>

#include "engine.h"

namespace hz {

enum : transaction_code_t { LOAD = FIRST_CALL_TRANSACTION, UNLOAD, RESET, TEXT, CODES };

inline bool float_buffer(void* data, int32_t n, float** buf) {
  if (n < 0) return false;
  auto* v = static_cast<std::vector<float>*>(data);
  v->resize(n);
  *buf = v->data();
  return true;
}
inline bool int_buffer(void* data, int32_t n, int32_t** buf) {
  if (n < 0) return false;
  auto* v = static_cast<std::vector<int32_t>*>(data);
  v->resize(n);
  *buf = v->data();
  return true;
}
inline bool string_buffer(void* data, int32_t n, char** buf) {
  if (n < 0) return false;
  auto* s = static_cast<std::string*>(data);
  s->resize(n);
  *buf = s->data();
  return true;
}

inline void check(binder_status_t st, const char* what) {
  if (st != STATUS_OK) throw std::runtime_error(std::string(what) + " failed (binder status " + std::to_string(st) + ")");
}
inline std::vector<float> read_floats(const AParcel* p) {
  std::vector<float> v;
  check(AParcel_readFloatArray(p, &v, float_buffer), "reading a frame");
  return v;
}
inline void write_floats(AParcel* p, const float* data, size_t n) {
  check(AParcel_writeFloatArray(p, data, (int32_t)n), "writing a frame");
}
inline std::string read_string(const AParcel* p) {
  std::string s;
  check(AParcel_readString(p, &s, string_buffer), "reading a message");
  if (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}
inline void write_string(AParcel* p, const std::string& s) {
  check(AParcel_writeString(p, s.c_str(), (int32_t)s.size()), "writing a message");
}

// ------------------------------------------------------------------ the helper process's side
struct Host {
  std::string lib_dir;
  std::unique_ptr<Ort::Env> env;
  std::unique_ptr<Config> cfg;  // before stages: they refer to it
  Stages stages;
  bool last = false;  // its temporal stage ends with the last part

  explicit Host(std::string lib) : lib_dir(std::move(lib)) {}

  void load(const std::string& dir, int process) {
    stages = Stages();
    cfg.reset();
    set_adsp_path(lib_dir);
    if (!env) env.reset(new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "hz"));
    cfg.reset(new Config(Config::load(dir)));
    Ort::SessionOptions so = npu_options();
    stages = local_stages(*env, so, dir, *cfg, process);
    auto ids = cfg->parts_of(process);
    last = !ids.empty() && ids.back() == (int)cfg->part_layers.size() - 1;
  }

  // Each reply starts with a status: 0, or 1 and the error.
  binder_status_t transact(transaction_code_t code, const AParcel* in, AParcel* out) {
    try {
      switch (code) {
        case LOAD: {
          std::string dir = read_string(in);
          int32_t process;
          check(AParcel_readInt32(in, &process), "reading the process");
          load(dir, process);
          check(AParcel_writeInt32(out, 0), "replying");
          break;
        }
        case UNLOAD:
          stages = Stages();
          cfg.reset();
          check(AParcel_writeInt32(out, 0), "replying");
          break;
        case RESET:
          if (stages.text) stages.text->reset();
          check(AParcel_writeInt32(out, 0), "replying");
          break;
        case TEXT: {
          if (!stages.text) throw std::runtime_error("this process holds no temporal parts");
          std::vector<float> x = read_floats(in), cs = read_floats(in), sn = read_floats(in), mask = read_floats(in);
          int32_t slot;
          check(AParcel_readInt32(in, &slot), "reading the slot");
          std::vector<float> logits(last ? cfg->text_card : 0);
          stages.text->run(x.data(), cs.data(), sn.data(), mask.data(), slot, logits.data());
          check(AParcel_writeInt32(out, 0), "replying");
          write_floats(out, x.data(), x.size());
          write_floats(out, logits.data(), logits.size());
          break;
        }
        case CODES: {
          if (!stages.codes) throw std::runtime_error("this process holds no depformer");
          std::vector<float> hidden = read_floats(in), dep_text = read_floats(in), noise = read_floats(in);
          if (noise.size() != (size_t)cfg->out_k * cfg->top_k) throw std::runtime_error("the engine sent wrong noise");
          std::vector<int32_t> audio(cfg->out_k);
          stages.codes->run(hidden.data(), dep_text.data(), noise.data(), audio.data());
          check(AParcel_writeInt32(out, 0), "replying");
          check(AParcel_writeInt32Array(out, audio.data(), (int32_t)audio.size()), "replying");
          break;
        }
        default:
          return STATUS_UNKNOWN_TRANSACTION;
      }
    } catch (const std::exception& e) {
      AParcel_writeInt32(out, 1);
      AParcel_writeString(out, e.what(), (int32_t)std::strlen(e.what()));
    }
    return STATUS_OK;
  }
};

inline AIBinder_Class* npu_class() {
  static AIBinder_Class* c = AIBinder_Class_define(
      "com.huybik.speechlive.Npu", [](void* args) -> void* { return args; },
      [](void* data) { delete static_cast<Host*>(data); },
      [](AIBinder* b, transaction_code_t code, const AParcel* in, AParcel* out) {
        return static_cast<Host*>(AIBinder_getUserData(b))->transact(code, in, out);
      });
  return c;
}

// ------------------------------------------------------------------ the engine's side
// One helper process: loads its stages on construction, frees them on destruction.
struct Remote {
  AIBinder* binder;  // owned: one strong reference

  Remote(AIBinder* b, const std::string& dir, int process) : binder(b) {
    if (!AIBinder_associateClass(binder, npu_class())) {
      AIBinder_decStrong(binder);
      throw std::runtime_error("the NPU process is not Speech Live's");
    }
    try {
      call(LOAD, [&](AParcel* p) {
        write_string(p, dir);
        check(AParcel_writeInt32(p, process), "writing the process");
      }, nullptr);
    } catch (...) {  // no destructor runs for a constructor that throws
      AIBinder_decStrong(binder);
      throw;
    }
  }
  ~Remote() {
    try {
      call(UNLOAD, nullptr, nullptr);
    } catch (const std::exception& e) {
      __android_log_print(ANDROID_LOG_WARN, "SpeechLive", "unload: %s", e.what());
    }
    AIBinder_decStrong(binder);
  }

  void call(transaction_code_t code, const std::function<void(AParcel*)>& write,
            const std::function<void(const AParcel*)>& read) {
    AParcel* in = nullptr;
    check(AIBinder_prepareTransaction(binder, &in), "the NPU process call");
    if (write) write(in);
    AParcel* out = nullptr;
    binder_status_t st = AIBinder_transact(binder, code, &in, &out, 0);
    if (st != STATUS_OK) throw std::runtime_error("the NPU process stopped (binder status " + std::to_string(st) + ")");
    std::unique_ptr<AParcel, void (*)(AParcel*)> reply(out, AParcel_delete);
    int32_t status;
    check(AParcel_readInt32(out, &status), "reading the reply");
    if (status != 0) throw std::runtime_error(read_string(out));
    if (read) read(out);
  }
};

struct RemoteTemporal : TextStage {
  std::shared_ptr<Remote> r;
  const Config& c;
  bool last;
  RemoteTemporal(std::shared_ptr<Remote> r_, const Config& c_, bool last_) : r(std::move(r_)), c(c_), last(last_) {}

  void reset() override { r->call(RESET, nullptr, nullptr); }

  void run(float* x, const float* cs, const float* sn, const float* mask, int slot, float* text_logits) override {
    auto t = Clock::now();
    r->call(TEXT, [&](AParcel* p) {
      write_floats(p, x, c.dim);
      write_floats(p, cs, c.head_dim / 2);
      write_floats(p, sn, c.head_dim / 2);
      write_floats(p, mask, c.context + 1);
      check(AParcel_writeInt32(p, slot), "writing the slot");
    }, [&](const AParcel* p) {
      std::vector<float> xo = read_floats(p), logits = read_floats(p);
      if ((int)xo.size() != c.dim || (last && (int)logits.size() != c.text_card))
        throw std::runtime_error("the NPU process sent a wrong frame");
      std::memcpy(x, xo.data(), xo.size() * 4);
      if (last) std::memcpy(text_logits, logits.data(), logits.size() * 4);
    });
    ms += ms_since(t);
  }
};

struct RemoteDepformer : CodeStage {
  std::shared_ptr<Remote> r;
  const Config& c;
  RemoteDepformer(std::shared_ptr<Remote> r_, const Config& c_) : r(std::move(r_)), c(c_) {}

  void run(const float* hidden, const float* dep_text, const float* noise, int32_t* audio) override {
    auto t = Clock::now();
    r->call(CODES, [&](AParcel* p) {
      write_floats(p, hidden, c.dim);
      write_floats(p, dep_text, c.dep_dim);
      write_floats(p, noise, (size_t)c.out_k * c.top_k);
    }, [&](const AParcel* p) {
      std::vector<int32_t> a;
      check(AParcel_readInt32Array(p, &a, int_buffer), "reading the codes");
      if ((int)a.size() != c.out_k) throw std::runtime_error("the NPU process sent wrong codes");
      std::memcpy(audio, a.data(), a.size() * 4);
    });
    ms += ms_since(t);
  }
};

// Process p's stages, run by its helper (which takes over binder's reference).
inline Stages remote_stages(AIBinder* binder, const std::string& dir, const Config& c, int process) {
  auto r = std::make_shared<Remote>(binder, dir, process);
  Stages s;
  auto ids = c.parts_of(process);
  if (!ids.empty()) s.text.reset(new RemoteTemporal(r, c, ids.back() == (int)c.part_layers.size() - 1));
  if (c.runs(process, c.deps[0])) s.codes.reset(new RemoteDepformer(r, c));
  return s;
}

}  // namespace hz
