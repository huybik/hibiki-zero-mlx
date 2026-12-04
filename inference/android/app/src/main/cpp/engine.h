// Hibiki-Zero on a Snapdragon NPU, one 80 ms frame at a time: precompiled QNN graphs through ONNX
// Runtime's QNN execution provider, the host work on the CPU. One engine runs any model exported
// this way (the two-way 3B, the depformer student); host/model.json gives its shapes.
//
// From onevoice-ai-challenge's snapdragon/hz_engine.h (An Quach, commit abea4df), which built and
// benchmarked these graphs; cut to what the app runs, its compile-time constants (hz_config.h) read
// from model.json instead, and the LM split into stages that may run in other processes: an 8 Gen
// 1's NPU maps about 2 GB per process, less than the 3B needs.
#pragma once

#include <android/log.h>
#include <dirent.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxruntime_cxx_api.h"

namespace hz {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Mimi's streaming step: the same codec for every model.
constexpr int FRAME = 1920, MIMI_STEPS = 2, MIMI_LAYERS = 8, MIMI_HEADS = 8, MIMI_HEAD_DIM = 64;
constexpr int MIMI_CONTEXT = 250, MIMI_WINDOW = 249;

inline float half_to_float(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ffu, f;
  if (exp == 0) {
    if (man == 0) {
      f = sign;
    } else {  // subnormal
      exp = 127 - 15 + 1;
      while (!(man & 0x400u)) { man <<= 1; exp--; }
      man &= 0x3ffu;
      f = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (man << 13);
  } else {
    f = sign | ((exp - 15 + 127) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

inline std::vector<uint16_t> read_u16(const std::string& path, size_t expect) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<uint16_t> v(expect);
  f.read(reinterpret_cast<char*>(v.data()), expect * 2);
  if ((size_t)f.gcount() != expect * 2) throw std::runtime_error("short read " + path);
  return v;
}

inline std::string find_onnx(const std::string& dir) {
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("missing graph dir " + dir);
  std::string found;
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.size() > 5 && n.substr(n.size() - 5) == ".onnx") found = dir + "/" + n;
  }
  closedir(d);
  if (found.empty()) throw std::runtime_error("no .onnx in " + dir);
  return found;
}


// ------------------------------------------------------------------ host/model.json
// A JSON value: enough of JSON for model.json (objects, arrays, numbers, strings).
struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json& operator[](const std::string& key) const {
    for (auto& kv : obj) if (kv.first == key) return kv.second;
    throw std::runtime_error("model.json: no \"" + key + "\"");
  }
  int i() const { return (int)num; }
  float f() const { return (float)num; }
  std::vector<int> ints() const {
    std::vector<int> v;
    for (auto& e : arr) v.push_back(e.i());
    return v;
  }

  static Json parse(const std::string& s) {
    size_t p = 0;
    Json j = value(s, p);
    space(s, p);
    if (p != s.size()) throw std::runtime_error("model.json: trailing text");
    return j;
  }

 private:
  static void space(const std::string& s, size_t& p) {
    while (p < s.size() && std::isspace((unsigned char)s[p])) p++;
  }
  static std::string text(const std::string& s, size_t& p) {
    std::string out;
    for (p++; p < s.size() && s[p] != '"'; p++) {
      if (s[p] == '\\') p++;
      out += s[p];
    }
    if (p >= s.size()) throw std::runtime_error("model.json: open string");
    p++;
    return out;
  }
  static Json value(const std::string& s, size_t& p) {
    space(s, p);
    if (p >= s.size()) throw std::runtime_error("model.json: ends early");
    Json j;
    char c = s[p];
    if (c == '{' || c == '[') {
      bool object = c == '{';
      j.kind = object ? Object : Array;
      p++;
      space(s, p);
      if (s[p] == (object ? '}' : ']')) { p++; return j; }
      while (true) {
        if (object) {
          space(s, p);
          std::string key = text(s, p);
          space(s, p);
          if (s[p++] != ':') throw std::runtime_error("model.json: expected ':'");
          j.obj.emplace_back(key, value(s, p));
        } else {
          j.arr.push_back(value(s, p));
        }
        space(s, p);
        if (s[p] == ',') { p++; continue; }
        if (s[p++] != (object ? '}' : ']')) throw std::runtime_error("model.json: expected ',' or a close");
        return j;
      }
    }
    if (c == '"') { j.kind = String; j.str = text(s, p); return j; }
    if (s.compare(p, 4, "true") == 0) { j.kind = Bool; j.num = 1; p += 4; return j; }
    if (s.compare(p, 5, "false") == 0) { j.kind = Bool; p += 5; return j; }
    if (s.compare(p, 4, "null") == 0) { p += 4; return j; }
    char* end = nullptr;
    j.kind = Number;
    j.num = std::strtod(s.c_str() + p, &end);
    if (end == s.c_str() + p) throw std::runtime_error("model.json: bad value");
    p = end - s.c_str();
    return j;
  }
};

// The model's shapes and sampling (what onevoice's export_phone_host.py writes into hz_config.h),
// its graphs, and which process runs which: process 0 is the app's own and holds the codec; each
// process's temporal parts follow on from the one before; the depformer chunks run together.
struct Config {
  int n_q, dep_q, n_src, out_k, card, text_card, dim, dep_dim, kv_heads, head_dim, context, dep_layers;
  int top_k, top_k_text, max_delay;
  float max_period, mask_value, temp_text;
  std::vector<int> delays, part_layers, part_first;
  std::vector<std::vector<std::string>> processes;
  std::string encoder, decoder;
  std::vector<std::string> deps;  // the depformer chunks onevoice exports (steps 0-3, 4-7, 8-15) for out_k codes
  std::vector<int> dep_first;     // each chunk's first step

  static Config load(const std::string& dir) {
    std::ifstream f(dir + "/host/model.json");
    if (!f) throw std::runtime_error("missing host/model.json");
    std::stringstream buf;
    buf << f.rdbuf();
    Json j = Json::parse(buf.str());
    Config c;
    c.n_q = j["n_q"].i(); c.dep_q = j["dep_q"].i(); c.n_src = j["n_src"].i(); c.out_k = j["out_k"].i();
    c.card = j["card"].i(); c.text_card = j["text_card"].i(); c.dim = j["dim"].i(); c.dep_dim = j["dep_dim"].i();
    c.kv_heads = j["kv_heads"].i(); c.head_dim = j["head_dim"].i(); c.context = j["context"].i();
    c.dep_layers = j["dep_layers"].i(); c.top_k = j["top_k"].i(); c.top_k_text = j["top_k_text"].i();
    c.max_period = j["max_period"].f(); c.mask_value = j["mask_value"].f(); c.temp_text = j["temp_text"].f();
    c.delays = j["delays"].ints();
    c.part_layers = j["part_layers"].ints();
    for (auto& p : j["processes"].arr) {
      std::vector<std::string> names;
      for (auto& n : p.arr) names.push_back(n.str);
      c.processes.push_back(names);
    }
    if ((int)c.delays.size() != c.n_q + 1) throw std::runtime_error("model.json: delays must have n_q + 1 entries");
    if ((c.out_k != 8 && c.out_k != 16) || c.out_k > c.dep_q)
      throw std::runtime_error("model.json: out_k is 8 or 16, at most dep_q");
    for (auto [s0, s1] : {std::pair{0, 4}, {4, 8}, {8, 16}})
      if (s0 < c.out_k) {
        c.deps.push_back("depformer_s" + std::to_string(s0) + "_" + std::to_string(s1));
        c.dep_first.push_back(s0);
      }
    c.max_delay = *std::max_element(c.delays.begin(), c.delays.end());
    int first = 0;
    for (int n : c.part_layers) { c.part_first.push_back(first); first += n; }
    c.encoder = "mimi_encoder_cb" + std::to_string(c.n_src);
    c.decoder = "mimi_decoder_cb" + std::to_string(c.out_k);
    c.check_processes();
    return c;
  }
  int layers() const { return part_first.back() + part_layers.back(); }
  std::string part(int p) const { return "temporal_p" + std::to_string(p); }
  bool runs(int process, const std::string& graph) const {
    auto& g = processes[process];
    return std::find(g.begin(), g.end(), graph) != g.end();
  }
  // The temporal parts process p runs, in order.
  std::vector<int> parts_of(int process) const {
    std::vector<int> v;
    for (int p = 0; p < (int)part_layers.size(); p++) if (runs(process, part(p))) v.push_back(p);
    return v;
  }

 private:
  void check_processes() const {
    if (processes.empty() || !runs(0, encoder) || !runs(0, decoder))
      throw std::runtime_error("model.json: process 0 runs " + encoder + " and " + decoder);
    size_t named = 0, dep = 0;
    int next = 0;
    for (int i = 0; i < (int)processes.size(); i++) {
      named += processes[i].size();
      for (int p : parts_of(i)) {
        if (p != next) throw std::runtime_error("model.json: the temporal parts must run in order");
        next++;
      }
      size_t chunks = std::count_if(deps.begin(), deps.end(), [&](const std::string& d) { return runs(i, d); });
      if (chunks && chunks != deps.size()) throw std::runtime_error("model.json: the depformer chunks run together");
      dep += chunks > 0;
    }
    if (next != (int)part_layers.size() || dep != 1 || named != part_layers.size() + 2 + deps.size())
      throw std::runtime_error("model.json: each graph runs in one process");
  }
};

inline Ort::SessionOptions npu_options() {
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(1);
  so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  std::unordered_map<std::string, std::string> qnn{{"backend_path", "libQnnHtp.so"}, {"htp_performance_mode", "burst"}};
  so.AppendExecutionProvider("QNN", qnn);
  return so;
}

// Where the NPU finds libQnnHtpV<arch>Skel.so: the app's native library folder, then the system's.
inline void set_adsp_path(const std::string& lib_dir) {
  std::string adsp = lib_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
}

// ------------------------------------------------------------------ one NPU graph
struct Graph {
  std::string name;
  Ort::Session session{nullptr};
  std::vector<std::string> in_names, out_names;
  std::vector<std::vector<int64_t>> in_shapes;
  std::vector<ONNXTensorElementDataType> in_types;
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  double total_ms = 0;

  Graph(Ort::Env& env, const std::string& dir, const std::string& name_, Ort::SessionOptions& so) : name(name_) {
    std::string path = find_onnx(dir + "/graphs/" + name);
    auto t0 = Clock::now();
    try {
      session = Ort::Session(env, path.c_str(), so);
    } catch (const Ort::Exception& e) {
      throw std::runtime_error(name + ": " + e.what());
    }
    __android_log_print(ANDROID_LOG_INFO, "SpeechLive", "loaded %s in %.0f ms", name.c_str(), ms_since(t0));
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i < session.GetInputCount(); i++) {
      in_names.push_back(session.GetInputNameAllocated(i, alloc).get());
      auto type = session.GetInputTypeInfo(i);  // keep it: the shape info below points into it
      auto info = type.GetTensorTypeAndShapeInfo();
      in_shapes.push_back(info.GetShape());
      in_types.push_back(info.GetElementType());
    }
    for (size_t i = 0; i < session.GetOutputCount(); i++)
      out_names.push_back(session.GetOutputNameAllocated(i, alloc).get());
    // AI Hub renames outputs to output_<i> (i = original ONNX output index) and may list them out
    // of order; sort by i so out[k] is always the k-th output of the exported graph.
    bool numbered = std::all_of(out_names.begin(), out_names.end(),
                                [](const std::string& n) { return n.rfind("output_", 0) == 0; });
    if (numbered)
      std::sort(out_names.begin(), out_names.end(), [](const std::string& a, const std::string& b) {
        return std::stoi(a.substr(7)) < std::stoi(b.substr(7));
      });
  }

  size_t numel(size_t i) const {
    size_t n = 1;
    for (auto d : in_shapes[i]) n *= (size_t)d;
    return n;
  }
  const std::vector<int64_t>& shape(const std::string& n) const {
    for (size_t i = 0; i < in_names.size(); i++) if (in_names[i] == n) return in_shapes[i];
    throw std::runtime_error(name + ": no input " + n);
  }

  // inputs: name -> pointer to data with the graph's static shape and dtype
  std::vector<Ort::Value> run(const std::unordered_map<std::string, const void*>& inputs) {
    std::vector<Ort::Value> vals;
    std::vector<const char*> in_c, out_c;
    for (size_t i = 0; i < in_names.size(); i++) {
      auto it = inputs.find(in_names[i]);
      if (it == inputs.end()) throw std::runtime_error(name + ": input not given: " + in_names[i]);
      size_t elem = in_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 4
                  : in_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ? 4 : 0;
      if (!elem) throw std::runtime_error(name + ": unsupported input dtype for " + in_names[i]);
      vals.push_back(Ort::Value::CreateTensor(mem, const_cast<void*>(it->second), numel(i) * elem,
                                              in_shapes[i].data(), in_shapes[i].size(), in_types[i]));
      in_c.push_back(in_names[i].c_str());
    }
    for (auto& n : out_names) out_c.push_back(n.c_str());
    auto t = Clock::now();
    auto out = session.Run(Ort::RunOptions{nullptr}, in_c.data(), vals.data(), vals.size(), out_c.data(), out_c.size());
    total_ms += ms_since(t);
    return out;
  }
};

// ------------------------------------------------------------------ Mimi streaming codec
struct MimiStep {
  Graph& g;
  const int codebooks;  // the encoder's output codes
  std::vector<float> conv, keys, values;
  int steps = 0;
  MimiStep(Graph& g_, int codebooks_) : g(g_), codebooks(codebooks_) { reset(); }
  void reset() {
    size_t c = 1;
    for (auto d : g.shape("conv")) c *= d;
    conv.assign(c, 0.f);
    keys.assign((size_t)MIMI_LAYERS * MIMI_HEADS * MIMI_WINDOW * MIMI_HEAD_DIM, 0.f);
    values.assign(keys.size(), 0.f);
    steps = 0;
  }
  // mask [T, W+T], cos/sin [T, D/2] from the step count (as hz/mimi.py Inputs.at, float64 angles)
  void step_inputs(std::vector<float>& mask, std::vector<float>& cs, std::vector<float>& sn, float& first) {
    const int T = MIMI_STEPS, W = MIMI_WINDOW, H = MIMI_HEAD_DIM / 2;
    mask.assign(T * (W + T), 0.f);
    cs.assign(T * H, 0.f);
    sn.assign(T * H, 0.f);
    for (int t = 0; t < T; t++) {
      long q = steps + t;
      for (int j = 0; j < W + T; j++) {
        long key = j < W ? steps - W + j : steps + (j - W);
        long delta = q - key;
        bool vis = delta >= 0 && delta < MIMI_CONTEXT && key >= 0;
        mask[t * (W + T) + j] = vis ? 0.f : -1e4f;
      }
      for (int i = 0; i < H; i++) {
        double freq = std::exp(i * (-std::log(10000.0) * 2 / MIMI_HEAD_DIM));
        cs[t * H + i] = (float)std::cos(q * freq);
        sn[t * H + i] = (float)std::sin(q * freq);
      }
    }
    first = steps == 0 ? 1.f : 0.f;
  }
  void update_state(std::vector<Ort::Value>& out) {
    std::memcpy(conv.data(), out[1].GetTensorData<float>(), conv.size() * 4);
    std::memcpy(keys.data(), out[2].GetTensorData<float>(), keys.size() * 4);
    std::memcpy(values.data(), out[3].GetTensorData<float>(), values.size() * 4);
    steps += MIMI_STEPS;
  }
  // encoder: pcm[FRAME] -> codes[codebooks]
  std::vector<int32_t> encode(const float* pcm) {
    std::vector<float> mask, cs, sn; float first;
    step_inputs(mask, cs, sn, first);
    auto out = g.run({{"pcm", pcm}, {"conv", conv.data()}, {"keys", keys.data()}, {"values", values.data()},
                      {"mask", mask.data()}, {"cos", cs.data()}, {"sin", sn.data()}, {"first", &first}});
    const int32_t* c = out[0].GetTensorData<int32_t>();
    std::vector<int32_t> codes(c, c + codebooks);
    update_state(out);
    return codes;
  }
  // decoder: codes[OUT_K] -> pcm[FRAME]
  void decode(const int32_t* codes, float* pcm) {
    std::vector<float> mask, cs, sn; float first;
    step_inputs(mask, cs, sn, first);
    auto out = g.run({{"codes", codes}, {"conv", conv.data()}, {"keys", keys.data()}, {"values", values.data()},
                      {"mask", mask.data()}, {"cos", cs.data()}, {"sin", sn.data()}});
    std::memcpy(pcm, out[0].GetTensorData<float>(), FRAME * 4);
    update_state(out);
  }
};


// ------------------------------------------------------------------ the session's start
// Precomputed on the Mac (export_phone_prefix.py): the warmup frames are always identical, and
// frame 0's activations do not fit the 8/16-bit graphs.
struct Prefix {
  int offset = 0, pos = 0;
  std::vector<int64_t> cache;  // [n_q + 1, max_delay + 2]
  std::vector<float> kv;       // [layers, 2, kv_heads, pos, head_dim]

  Prefix(const std::string& dir, const Config& c) {
    std::ifstream f(dir + "/host/prefix.bin", std::ios::binary);
    if (!f) throw std::runtime_error("missing host/prefix.bin");
    int32_t hdr[4];
    f.read((char*)hdr, sizeof(hdr));
    if (hdr[0] != 0x48505246 || hdr[1] != 1) throw std::runtime_error("bad prefix.bin");
    offset = hdr[2];
    pos = hdr[3];
    cache.resize((size_t)(c.n_q + 1) * (c.max_delay + 2));
    f.read((char*)cache.data(), cache.size() * 8);
    kv.resize((size_t)c.layers() * 2 * c.kv_heads * pos * c.head_dim);
    f.read((char*)kv.data(), kv.size() * 4);
    if (!f) throw std::runtime_error("short prefix.bin");
  }
};

// ------------------------------------------------------------------ the LM's stages
// A run of temporal parts: x[dim] in, x[dim] out (and the text logits from the last part). Each
// keeps its layers' KV caches, so only x crosses between processes.
struct TextStage {
  double ms = 0;
  virtual ~TextStage() = default;
  virtual void reset() = 0;
  // cos/sin[head_dim / 2], mask[context + 1]; slot: where this frame's K/V go. text_logits[text_card]
  // is written when the stage ends with the last part.
  virtual void run(float* x, const float* cs, const float* sn, const float* mask, int slot, float* text_logits) = 0;
};

// The depformer's chunks: the frame's hidden state and text in, its out_k audio codes out.
struct CodeStage {
  double ms = 0;
  virtual ~CodeStage() = default;
  // dep_text[dep_dim], noise[out_k * top_k] (Gumbel noise for each code)
  virtual void run(const float* hidden, const float* dep_text, const float* noise, int32_t* audio) = 0;
};

struct Temporal : TextStage {
  const Config& c;
  std::vector<int> ids;
  std::vector<std::unique_ptr<Graph>> parts;
  std::vector<std::vector<float>> kv;  // per layer of these parts: k, v  [kv_heads, context, head_dim]
  std::vector<float> prefix_kv;        // these layers' rows of the prefix
  int prefix_pos;

  Temporal(Ort::Env& env, Ort::SessionOptions& so, const std::string& dir, const Config& c_, std::vector<int> ids_)
      : c(c_), ids(std::move(ids_)) {
    for (int p : ids) parts.emplace_back(new Graph(env, dir, c.part(p), so));
    Prefix prefix(dir, c);
    prefix_pos = prefix.pos;
    int first = c.part_first[ids.front()], n = 0;
    for (int p : ids) n += c.part_layers[p];
    size_t per_layer = (size_t)2 * c.kv_heads * prefix_pos * c.head_dim;
    prefix_kv.assign(prefix.kv.begin() + first * per_layer, prefix.kv.begin() + (first + n) * per_layer);
    kv.assign(2 * n, std::vector<float>((size_t)c.kv_heads * c.context * c.head_dim, 0.f));
    reset();
  }

  void reset() override {
    for (auto& b : kv) std::fill(b.begin(), b.end(), 0.f);
    const size_t L = kv.size() / 2, H = c.kv_heads, D = c.head_dim, P = prefix_pos;
    for (size_t l = 0; l < L; l++)
      for (int j = 0; j < 2; j++)
        for (size_t h = 0; h < H; h++)
          for (size_t p = 0; p < P; p++)
            std::memcpy(kv[2 * l + j].data() + (h * c.context + p) * D, prefix_kv.data() + (((l * 2 + j) * H + h) * P + p) * D,
                        D * 4);
  }

  void run(float* x, const float* cs, const float* sn, const float* mask, int slot, float* text_logits) override {
    auto t = Clock::now();
    int local = 0;  // this stage's layer index
    for (size_t i = 0; i < ids.size(); i++) {
      int p = ids[i], n = c.part_layers[p];
      std::unordered_map<std::string, const void*> in{{"x", x}, {"cos", cs}, {"sin", sn}, {"mask", mask}};
      std::vector<std::string> keys;  // keep the name strings alive
      for (int l = 0; l < n; l++) {
        int lid = c.part_first[p] + l;
        keys.push_back("past_k_" + std::to_string(lid));
        keys.push_back("past_v_" + std::to_string(lid));
      }
      for (int l = 0; l < n; l++) {
        in[keys[2 * l]] = kv[2 * (local + l)].data();
        in[keys[2 * l + 1]] = kv[2 * (local + l) + 1].data();
      }
      auto out = parts[i]->run(in);
      bool last = p == (int)c.part_layers.size() - 1;
      std::memcpy(x, out[0].GetTensorData<float>(), c.dim * 4);
      if (last) std::memcpy(text_logits, out[1].GetTensorData<float>(), (size_t)c.text_card * 4);
      int base = last ? 2 : 1;
      for (int l = 0; l < n; l++)
        for (int kvi = 0; kvi < 2; kvi++) {
          const float* nw = out[base + 2 * l + kvi].GetTensorData<float>();  // [1, kv_heads, 1, head_dim]
          float* buf = kv[2 * (local + l) + kvi].data();
          for (int h = 0; h < c.kv_heads; h++)
            std::memcpy(buf + ((size_t)h * c.context + slot) * c.head_dim, nw + (size_t)h * c.head_dim, c.head_dim * 4);
        }
      local += n;
    }
    ms += ms_since(t);
  }
};

struct Depformer : CodeStage {
  const Config& c;
  std::vector<std::unique_ptr<Graph>> chunks;
  std::vector<std::string> past;  // past_k_<l>, past_v_<l>

  Depformer(Ort::Env& env, Ort::SessionOptions& so, const std::string& dir, const Config& c_) : c(c_) {
    for (auto& d : c.deps) chunks.emplace_back(new Graph(env, dir, d, so));
    for (int l = 0; l < c.dep_layers; l++) {
      past.push_back("past_k_" + std::to_string(l));
      past.push_back("past_v_" + std::to_string(l));
    }
  }

  // chunk by chunk: each after the first takes the last code and the in-frame K/V of the one before
  void run(const float* hidden, const float* dep_text, const float* noise, int32_t* audio) override {
    auto t = Clock::now();
    std::vector<Ort::Value> prev;
    for (size_t i = 0; i < chunks.size(); i++) {
      int s0 = c.dep_first[i], s1 = i + 1 < chunks.size() ? c.dep_first[i + 1] : c.out_k;
      std::unordered_map<std::string, const void*> in{{"hidden", hidden}, {"noise", noise + (size_t)s0 * c.top_k}};
      if (i == 0) in["text_emb"] = dep_text;
      else {
        in["prev_token"] = &audio[s0 - 1];
        for (size_t k = 0; k < past.size(); k++) in[past[k]] = prev[1 + k].GetTensorData<float>();
      }
      auto out = chunks[i]->run(in);
      const int32_t* a = out[0].GetTensorData<int32_t>();
      for (int s = s0; s < s1; s++) audio[s] = a[s - s0];
      prev = std::move(out);
    }
    ms += ms_since(t);
  }
};

// The LM stages one process runs: its temporal parts and the depformer, those it holds.
struct Stages {
  std::unique_ptr<TextStage> text;
  std::unique_ptr<CodeStage> codes;
};

inline Stages local_stages(Ort::Env& env, Ort::SessionOptions& so, const std::string& dir, const Config& c, int process) {
  Stages s;
  auto ids = c.parts_of(process);
  if (!ids.empty()) s.text.reset(new Temporal(env, so, dir, c, ids));
  if (c.runs(process, c.deps[0])) s.codes.reset(new Depformer(env, so, dir, c));
  return s;
}

// ------------------------------------------------------------------ the LM streaming loop
struct Hibiki {
  const Config& c;
  std::vector<TextStage*> text;  // in part order
  CodeStage* codes;
  std::vector<uint16_t> emb_audio, emb_text, emb_dep_text;
  int K, CT;
  static constexpr int KEEP = 4;
  std::vector<int64_t> cache;  // [K][CT]
  int offset = 0;
  std::mt19937_64 rng;
  double cpu_ms = 0;
  std::vector<int64_t> prefix_cache;
  int prefix_offset = 0;
  std::vector<float> text_logits;

  Hibiki(const Config& c_, std::vector<TextStage*> t, CodeStage* d, const std::string& dir, uint64_t seed)
      : c(c_), text(std::move(t)), codes(d), K(c_.n_q + 1), CT(c_.max_delay + 2), rng(seed) {
    Prefix prefix(dir, c);
    prefix_cache = prefix.cache;
    prefix_offset = prefix.offset;
    emb_audio = read_u16(dir + "/host/emb_audio.f16", (size_t)c.n_q * (c.card + 1) * c.dim);
    emb_text = read_u16(dir + "/host/emb_text.f16", (size_t)(c.text_card + 1) * c.dim);
    emb_dep_text = read_u16(dir + "/host/emb_dep_text.f16", (size_t)(c.text_card + 1) * c.dep_dim);
    cache.resize((size_t)K * CT);
    text_logits.resize(c.text_card);
    reset();
  }
  void reset() {
    cache = prefix_cache;
    offset = prefix_offset;
    for (TextStage* s : text) s->reset();
  }
  int64_t& at(int k, int t) { return cache[(size_t)k * CT + t]; }
  float gumbel() {
    std::uniform_real_distribution<double> u(1e-10, 1.0 - 1e-10);
    return (float)(-std::log(-std::log(u(rng))));
  }
  int sample_text(const float* logits) {
    std::vector<int> idx(c.text_card);
    for (int i = 0; i < c.text_card; i++) idx[i] = i;
    std::nth_element(idx.begin(), idx.begin() + c.top_k_text, idx.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    int best = idx[0];
    float bs = -1e30f;
    for (int j = 0; j < c.top_k_text; j++) {
      float s = logits[idx[j]] / c.temp_text + gumbel();
      if (s > bs) { bs = s; best = idx[j]; }
    }
    return best;
  }

  // One 80 ms frame: src[n_src] -> emitted [1 + out_k] (text, audio codes) or false while delays fill.
  bool step(const int32_t* src, int32_t* emitted) {
    auto t0 = Clock::now();
    const int dq = c.dep_q;
    for (int r = dq + 1; r < K; r++) at(r, (offset + c.delays[r]) % CT) = src[r - dq - 1];
    std::vector<int64_t> inp(K);
    for (int k = 0; k < K; k++) {
      inp[k] = at(k, offset % CT);
      if (offset <= c.delays[k]) inp[k] = k == 0 ? c.text_card : c.card;
      if (inp[k] == -2) throw std::runtime_error("ungenerated token at frame " + std::to_string(offset));
    }
    std::vector<float> x(c.dim, 0.f);
    for (int cb = 0; cb < c.n_q; cb++) {
      int64_t t = inp[cb + 1];
      if (t < 0) continue;
      const uint16_t* row = &emb_audio[((size_t)cb * (c.card + 1) + t) * c.dim];
      for (int d = 0; d < c.dim; d++) x[d] += half_to_float(row[d]);
    }
    if (inp[0] >= 0) {
      const uint16_t* row = &emb_text[(size_t)inp[0] * c.dim];
      for (int d = 0; d < c.dim; d++) x[d] += half_to_float(row[d]);
    }
    // RoPE for this position (float32 like hz.model.rope_cos_sin) and the attention mask
    const int pos = offset, half = c.head_dim / 2;
    std::vector<float> cs(half), sn(half), mask(c.context + 1, c.mask_value);
    for (int i = 0; i < half; i++) {
      float freq = std::exp((float)i * (-std::log(c.max_period) * 2.f / c.head_dim));
      cs[i] = std::cos(freq * (float)pos);
      sn[i] = std::sin(freq * (float)pos);
    }
    for (int j = 0; j < std::min(pos, c.context); j++) mask[j] = 0.f;
    mask[c.context] = 0.f;
    cpu_ms += ms_since(t0);

    // The first KEEP frames anchor the attention: when the ring overwrote frame 0 (at 82 s) the output
    // turned into random words. They stay for the whole session.
    const int slot = pos < c.context ? pos : KEEP + (pos - KEEP) % (c.context - KEEP);
    for (TextStage* s : text) s->run(x.data(), cs.data(), sn.data(), mask.data(), slot, text_logits.data());

    auto t1 = Clock::now();
    int token = sample_text(text_logits.data());
    std::vector<float> dep_text(c.dep_dim);
    for (int d = 0; d < c.dep_dim; d++) dep_text[d] = half_to_float(emb_dep_text[(size_t)token * c.dep_dim + d]);
    std::vector<float> noise((size_t)c.out_k * c.top_k);
    for (auto& v : noise) v = gumbel();
    cpu_ms += ms_since(t1);

    std::vector<int32_t> audio(c.out_k);
    codes->run(x.data(), dep_text.data(), noise.data(), audio.data());

    auto t2 = Clock::now();
    offset++;
    int w = offset % CT;
    at(0, w) = token;
    for (int i = 0; i < c.out_k; i++) at(1 + i, w) = audio[i];
    for (int i = c.out_k; i < dq; i++) at(1 + i, w) = -1;
    bool ready = offset > c.max_delay;
    if (ready)
      for (int k = 0; k <= c.out_k; k++) emitted[k] = (int32_t)at(k, (offset - c.max_delay + c.delays[k]) % CT);
    cpu_ms += ms_since(t2);
    return ready;
  }
};

// ------------------------------------------------------------------ the whole pipeline
// One session at a time: 80 ms of speech in, 80 ms of translated speech and one text token out.
// Process 0's graphs load here; connect(cfg, p) builds process p's stages in that process.
struct Engine {
  Config cfg;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "hz"};
  std::unique_ptr<Graph> enc_g, dec_g;
  std::vector<Stages> stages;  // per process
  std::unique_ptr<Hibiki> lm;
  std::unique_ptr<MimiStep> enc, dec;

  Engine(const std::string& dir, uint64_t seed, const std::function<Stages(const Config&, int)>& connect)
      : cfg(Config::load(dir)) {
    Ort::SessionOptions so = npu_options();
    enc_g.reset(new Graph(env, dir, cfg.encoder, so));
    dec_g.reset(new Graph(env, dir, cfg.decoder, so));
    stages.push_back(local_stages(env, so, dir, cfg, 0));
    for (int p = 1; p < (int)cfg.processes.size(); p++) stages.push_back(connect(cfg, p));
    std::vector<TextStage*> text;
    CodeStage* codes = nullptr;
    for (auto& s : stages) {
      if (s.text) text.push_back(s.text.get());
      if (s.codes) codes = s.codes.get();
    }
    lm.reset(new Hibiki(cfg, text, codes, dir, seed));
    enc.reset(new MimiStep(*enc_g, cfg.n_src));
    dec.reset(new MimiStep(*dec_g, cfg.out_k));
  }

  void reset() {
    lm->reset();
    enc->reset();
    dec->reset();
  }

  // Milliseconds spent so far: codec in, text model, audio codes, codec out, CPU work.
  std::array<double, 5> stage_ms() const {
    double text = 0;
    for (TextStage* s : lm->text) text += s->ms;
    return {enc_g->total_ms, text, lm->codes->ms, dec_g->total_ms, lm->cpu_ms};
  }

  // pcm[FRAME] in; eos marks the end of the input (every source code is the end marker). Returns
  // false while the delays fill; otherwise out_pcm[FRAME] and the text token are set.
  bool step(const float* pcm, bool eos, float* out_pcm, int32_t* text) {
    std::vector<int32_t> src = enc->encode(pcm);
    if (eos) std::fill(src.begin(), src.end(), cfg.card);
    std::vector<int32_t> emitted(1 + cfg.out_k);
    if (!lm->step(src.data(), emitted.data())) return false;
    *text = emitted[0];
    dec->decode(emitted.data() + 1, out_pcm);
    return true;
  }
};

}  // namespace hz
