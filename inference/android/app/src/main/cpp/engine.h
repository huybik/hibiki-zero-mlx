// The two-way 3B (release/twoway_grpo1400) on a Snapdragon NPU, one 80 ms frame at a time: the 9
// precompiled QNN graphs through ONNX Runtime's QNN execution provider, the host work on the CPU.
//
// Copied from onevoice-ai-challenge's snapdragon/hz_engine.h (An Quach, commit abea4df), which
// built and benchmarked these graphs; cut to what the app runs (no file tools, no Windows path,
// no tensor dumps). Its constants come from hz_config.h, which that repository's
// scripts/export_phone_host.py writes beside the host files.
#pragma once

#include <android/log.h>
#include <dirent.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hz_config.h"
#include "onnxruntime_cxx_api.h"

namespace hz {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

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
    session = Ort::Session(env, path.c_str(), so);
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
  std::vector<float> conv, keys, values;
  int steps = 0;
  explicit MimiStep(Graph& g_) : g(g_) { reset(); }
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
  // encoder: pcm[FRAME] -> codes[ENC_CODEBOOKS]
  std::vector<int32_t> encode(const float* pcm) {
    std::vector<float> mask, cs, sn; float first;
    step_inputs(mask, cs, sn, first);
    auto out = g.run({{"pcm", pcm}, {"conv", conv.data()}, {"keys", keys.data()}, {"values", values.data()},
                      {"mask", mask.data()}, {"cos", cs.data()}, {"sin", sn.data()}, {"first", &first}});
    const int32_t* c = out[0].GetTensorData<int32_t>();
    std::vector<int32_t> codes(c, c + ENC_CODEBOOKS);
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

// ------------------------------------------------------------------ the LM streaming loop
struct Hibiki {
  std::vector<Graph*> parts;   // temporal_p0..p4
  Graph *dep0, *dep1;          // depformer_s0_4, depformer_s4_8
  std::vector<uint16_t> emb_audio, emb_text, emb_dep_text;
  std::vector<std::vector<float>> kv;  // per layer: k, v  [KV_HEADS, CONTEXT, HEAD_DIM]
  static constexpr int K = N_Q + 1, CT = MAX_DELAY + 2, KEEP = 4;
  int64_t cache[K][CT];
  int offset = 0;
  std::mt19937_64 rng;
  double cpu_ms = 0;

  std::vector<int64_t> prefix_cache;
  std::vector<float> prefix_kv;
  int prefix_offset = 0, prefix_pos = 0;

  Hibiki(std::vector<Graph*> p, Graph* d0, Graph* d1, const std::string& dir, uint64_t seed)
      : parts(std::move(p)), dep0(d0), dep1(d1), rng(seed) {
    // Session start precomputed on the Mac (export_phone_prefix.py): the warmup frames are
    // always identical, and frame 0's activations do not fit the 8/16-bit graphs.
    std::ifstream f(dir + "/host/prefix.bin", std::ios::binary);
    if (!f) throw std::runtime_error("missing host/prefix.bin");
    int32_t hdr[4];
    f.read((char*)hdr, sizeof(hdr));
    if (hdr[0] != 0x48505246 || hdr[1] != 1) throw std::runtime_error("bad prefix.bin");
    prefix_offset = hdr[2]; prefix_pos = hdr[3];
    prefix_cache.resize(K * CT);
    f.read((char*)prefix_cache.data(), prefix_cache.size() * 8);
    int layers = 0;
    for (int i = 0; i < NUM_PARTS; i++) layers += PART_LAYERS[i];
    prefix_kv.resize((size_t)layers * 2 * KV_HEADS * prefix_pos * HEAD_DIM);
    f.read((char*)prefix_kv.data(), prefix_kv.size() * 4);
    if (!f) throw std::runtime_error("short prefix.bin");
    emb_audio = read_u16(dir + "/host/emb_audio.f16", (size_t)N_Q * (CARD + 1) * DIM);
    emb_text = read_u16(dir + "/host/emb_text.f16", (size_t)(TEXT_CARD + 1) * DIM);
    emb_dep_text = read_u16(dir + "/host/emb_dep_text.f16", (size_t)(TEXT_CARD + 1) * DEP_DIM);
    kv.assign(2 * layers, std::vector<float>((size_t)KV_HEADS * CONTEXT * HEAD_DIM, 0.f));
    reset();
  }
  void reset() {
    for (int k = 0; k < K; k++) for (int c = 0; c < CT; c++) cache[k][c] = prefix_cache[k * CT + c];
    for (auto& b : kv) std::fill(b.begin(), b.end(), 0.f);
    const size_t L = kv.size() / 2;
    for (size_t l = 0; l < L; l++)
      for (int j = 0; j < 2; j++)
        for (int h = 0; h < KV_HEADS; h++)
          for (int p = 0; p < prefix_pos; p++)
            std::memcpy(kv[2 * l + j].data() + ((size_t)h * CONTEXT + p) * HEAD_DIM,
                        prefix_kv.data() + ((((l * 2 + j) * KV_HEADS + h) * prefix_pos + p) * HEAD_DIM), HEAD_DIM * 4);
    offset = prefix_offset;
  }
  float gumbel() {
    std::uniform_real_distribution<double> u(1e-10, 1.0 - 1e-10);
    return (float)(-std::log(-std::log(u(rng))));
  }
  int sample_text(const float* logits) {
    std::vector<int> idx(TEXT_CARD);
    for (int i = 0; i < TEXT_CARD; i++) idx[i] = i;
    std::nth_element(idx.begin(), idx.begin() + TOP_K_TEXT, idx.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    int best = idx[0];
    float bs = -1e30f;
    for (int j = 0; j < TOP_K_TEXT; j++) {
      float s = logits[idx[j]] / TEMP_TEXT + gumbel();
      if (s > bs) { bs = s; best = idx[j]; }
    }
    return best;
  }

  // One 80 ms frame: src[N_SRC] -> emitted [1 + OUT_K] (text, audio codes) or false while delays fill.
  bool step(const int32_t* src, int32_t* emitted) {
    auto t0 = Clock::now();
    const int dq = DEP_Q;
    for (int r = dq + 1; r < K; r++) cache[r][(offset + DELAYS[r]) % CT] = src[r - dq - 1];
    int64_t inp[K];
    for (int k = 0; k < K; k++) {
      inp[k] = cache[k][offset % CT];
      if (offset <= DELAYS[k]) inp[k] = k == 0 ? TEXT_CARD : CARD;
      if (inp[k] == -2) throw std::runtime_error("ungenerated token at frame " + std::to_string(offset));
    }
    std::vector<float> x(DIM, 0.f);
    for (int cb = 0; cb < N_Q; cb++) {
      int64_t t = inp[cb + 1];
      if (t < 0) continue;
      const uint16_t* row = &emb_audio[((size_t)cb * (CARD + 1) + t) * DIM];
      for (int d = 0; d < DIM; d++) x[d] += half_to_float(row[d]);
    }
    if (inp[0] >= 0) {
      const uint16_t* row = &emb_text[(size_t)inp[0] * DIM];
      for (int d = 0; d < DIM; d++) x[d] += half_to_float(row[d]);
    }
    // RoPE for this position (float32 like hz.model.rope_cos_sin) and the attention mask
    const int pos = offset, half = HEAD_DIM / 2;
    std::vector<float> cs(half), sn(half), mask(CONTEXT + 1, MASK_VALUE);
    for (int i = 0; i < half; i++) {
      float freq = std::exp((float)i * (-std::log(MAX_PERIOD) * 2.f / HEAD_DIM));
      cs[i] = std::cos(freq * (float)pos);
      sn[i] = std::sin(freq * (float)pos);
    }
    for (int j = 0; j < std::min(pos, CONTEXT); j++) mask[j] = 0.f;
    mask[CONTEXT] = 0.f;
    cpu_ms += ms_since(t0);

    // temporal transformer parts
    std::vector<float> hidden(x), text_logits;
    // The first KEEP frames anchor the attention: when the ring overwrote frame 0 (at 82 s) the output
    // turned into random words. They stay for the whole session.
    const int slot = pos < CONTEXT ? pos : KEEP + (pos - KEEP) % (CONTEXT - KEEP);
    for (int p = 0; p < NUM_PARTS; p++) {
      std::unordered_map<std::string, const void*> in{{"x", hidden.data()}, {"cos", cs.data()},
                                                       {"sin", sn.data()}, {"mask", mask.data()}};
      std::vector<std::string> keys;  // keep name strings alive
      for (int l = 0; l < PART_LAYERS[p]; l++) {
        int lid = PART_FIRST[p] + l;
        keys.push_back("past_k_" + std::to_string(lid));
        keys.push_back("past_v_" + std::to_string(lid));
      }
      for (int l = 0; l < PART_LAYERS[p]; l++) {
        int lid = PART_FIRST[p] + l;
        in[keys[2 * l]] = kv[2 * lid].data();
        in[keys[2 * l + 1]] = kv[2 * lid + 1].data();
      }
      auto out = parts[p]->run(in);
      bool last = p == NUM_PARTS - 1;
      std::memcpy(hidden.data(), out[0].GetTensorData<float>(), DIM * 4);
      if (last) {
        const float* tl = out[1].GetTensorData<float>();
        text_logits.assign(tl, tl + TEXT_CARD);
      }
      int base = last ? 2 : 1;
      for (int l = 0; l < PART_LAYERS[p]; l++) {
        int lid = PART_FIRST[p] + l;
        for (int kvi = 0; kvi < 2; kvi++) {
          const float* nw = out[base + 2 * l + kvi].GetTensorData<float>();  // [1, KV_HEADS, 1, HEAD_DIM]
          float* buf = kv[2 * lid + kvi].data();
          for (int h = 0; h < KV_HEADS; h++)
            std::memcpy(buf + ((size_t)h * CONTEXT + slot) * HEAD_DIM, nw + (size_t)h * HEAD_DIM, HEAD_DIM * 4);
        }
      }
    }

    auto t1 = Clock::now();
    int text = sample_text(text_logits.data());
    std::vector<float> dep_text(DEP_DIM);
    for (int d = 0; d < DEP_DIM; d++) dep_text[d] = half_to_float(emb_dep_text[(size_t)text * DEP_DIM + d]);
    std::vector<float> noise0(4 * TOP_K), noise1(4 * TOP_K);
    for (auto& v : noise0) v = gumbel();
    for (auto& v : noise1) v = gumbel();
    cpu_ms += ms_since(t1);

    // depformer: codes 0-3, then 4-7 (in-frame K/V handed over)
    int32_t audio[OUT_K];
    auto o0 = dep0->run({{"hidden", hidden.data()}, {"text_emb", dep_text.data()}, {"noise", noise0.data()}});
    const int32_t* t0p = o0[0].GetTensorData<int32_t>();
    for (int i = 0; i < 4; i++) audio[i] = t0p[i];
    std::unordered_map<std::string, const void*> in1{{"hidden", hidden.data()}, {"prev_token", &audio[3]},
                                                      {"noise", noise1.data()}};
    std::vector<std::string> pk;
    for (int l = 0; l < DEP_LAYERS; l++) { pk.push_back("past_k_" + std::to_string(l)); pk.push_back("past_v_" + std::to_string(l)); }
    for (int l = 0; l < DEP_LAYERS; l++) {
      in1[pk[2 * l]] = o0[1 + 2 * l].GetTensorData<float>();
      in1[pk[2 * l + 1]] = o0[2 + 2 * l].GetTensorData<float>();
    }
    auto o1 = dep1->run(in1);
    const int32_t* t1p = o1[0].GetTensorData<int32_t>();
    for (int i = 0; i < 4; i++) audio[4 + i] = t1p[i];

    auto t2 = Clock::now();
    offset++;
    int w = offset % CT;
    cache[0][w] = text;
    for (int i = 0; i < OUT_K; i++) cache[1 + i][w] = audio[i];
    for (int i = OUT_K; i < dq; i++) cache[1 + i][w] = -1;
    bool ready = offset > MAX_DELAY;
    if (ready)
      for (int k = 0; k <= OUT_K; k++) emitted[k] = (int32_t)cache[k][(offset - MAX_DELAY + DELAYS[k]) % CT];
    cpu_ms += ms_since(t2);
    return ready;
  }
};

// ------------------------------------------------------------------ the whole pipeline
// One session at a time: 80 ms of speech in, 80 ms of translated speech and one text token out.
struct Engine {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "hz"};
  std::vector<std::unique_ptr<Graph>> graphs;
  Graph *enc_g, *dec_g, *dep0, *dep1;
  std::vector<Graph*> parts;
  std::unique_ptr<Hibiki> lm;
  std::unique_ptr<MimiStep> enc, dec;

  Engine(const std::string& dir, uint64_t seed) {
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(1);
    so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    std::unordered_map<std::string, std::string> qnn{{"backend_path", "libQnnHtp.so"},
                                                     {"htp_performance_mode", "burst"}};
    so.AppendExecutionProvider("QNN", qnn);
    auto load = [&](const std::string& n) {
      auto t0 = std::chrono::steady_clock::now();
      try {
        graphs.emplace_back(new Graph(env, dir, n, so));
      } catch (const Ort::Exception& e) {
        throw std::runtime_error(n + ": " + e.what());
      }
      __android_log_print(ANDROID_LOG_INFO, "SpeechLive", "loaded %s in %.0f ms", n.c_str(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      return graphs.back().get();
    };
    enc_g = load("mimi_encoder_cb16");
    dec_g = load("mimi_decoder_cb8");
    for (int p = 0; p < NUM_PARTS; p++) parts.push_back(load("temporal_p" + std::to_string(p)));
    dep0 = load("depformer_s0_4");
    dep1 = load("depformer_s4_8");
    lm.reset(new Hibiki(parts, dep0, dep1, dir, seed));
    enc.reset(new MimiStep(*enc_g));
    dec.reset(new MimiStep(*dec_g));
  }

  void reset() {
    lm->reset();
    enc->reset();
    dec->reset();
  }

  // Milliseconds spent so far: codec in, text model, audio codes, codec out, CPU work.
  std::array<double, 5> stage_ms() const {
    double text = 0;
    for (Graph* p : parts) text += p->total_ms;
    return {enc_g->total_ms, text, dep0->total_ms + dep1->total_ms, dec_g->total_ms, lm->cpu_ms};
  }

  // pcm[FRAME] in; eos marks the end of the input (every source code is the end marker). Returns
  // false while the delays fill; otherwise out_pcm[FRAME] and the text token are set.
  bool step(const float* pcm, bool eos, float* out_pcm, int32_t* text) {
    std::vector<int32_t> src = enc->encode(pcm);
    if (eos) std::fill(src.begin(), src.end(), CARD);
    int32_t emitted[1 + OUT_K];
    if (!lm->step(src.data(), emitted)) return false;
    *text = emitted[0];
    dec->decode(emitted + 1, out_pcm);
    return true;
  }
};

}  // namespace hz
