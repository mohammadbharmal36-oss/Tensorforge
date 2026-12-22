#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <set>
#include <vector>
namespace py = pybind11;
using namespace std;
constexpr int D = 768, H = 12, L = 12, T = 1024, V = 50257, K = D / H;
using Vec = vector<float>;
struct Tensor {
  int rows, cols;
  Vec a;
  Tensor(int r, int c) : rows(r), cols(c), a(r * c) {}
  float *operator[](int i) { return a.data() + i * cols; }
};
template <typename T = float>
vector<T> read(py::dict &w, string name, vector<py::ssize_t> shape) {
  auto a = w[py::str(name)].cast<py::buffer>().request();
  if (a.shape != shape || a.format != py::format_descriptor<T>::format())
    throw invalid_argument(name + " shape or dtype");
  py::ssize_t stride = sizeof(T);
  for (int i = int(shape.size()) - 1; i >= 0; --i) {
    if (a.strides[i] != stride)
      throw invalid_argument(name + " not contiguous");
    stride *= shape[i];
  }
  vector<T> values(a.size);
  std::memcpy(values.data(), a.ptr, a.size * sizeof(T));
  return values;
}
// Each output channel has contiguous weights, and optionally one INT8 scale.
struct Linear {
  int in, out;
  Vec weights, bias, scale;
  vector<int8_t> packed;
  Linear(py::dict &w, string name, int i, int o, bool quant, bool tied = false)
      : in(i), out(o), bias(o) {
    if (quant && w.contains(py::str(name + ".scale"))) {
      packed = read<int8_t>(w, name + ".weight", {o, i});
      scale = read(w, name + ".scale", {o});
      if (!tied)
        bias = read(w, name + ".bias", {o});
      return;
    }
    Vec raw =
        read(w, name + ".weight",
             tied ? vector<py::ssize_t>{o, i} : vector<py::ssize_t>{i, o});
    if (!tied)
      bias = read(w, name + ".bias", {o});
    if (quant) {
      packed.resize(i * o);
      scale.resize(o);
    } else
      weights.resize(i * o);
    for (int j = 0; j < o; j++) {
      float peak = 0;
      auto at = [&](int k) { return tied ? raw[j * i + k] : raw[k * o + j]; };
      if (quant) {
        for (int k = 0; k < i; k++)
          peak = max(peak, abs(at(k)));
        scale[j] = peak ? peak / 127 : 1;
        for (int k = 0; k < i; k++)
          packed[j * i + k] = clamp(lround(at(k) / scale[j]), -127L, 127L);
      } else
        for (int k = 0; k < i; k++)
          weights[j * i + k] = at(k);
    }
  }
  float lookup(int j, int k) const {
    return scale.empty() ? weights[j * in + k] : packed[j * in + k] * scale[j];
  }
  template <typename B>
  void kernel(Tensor &x, Tensor &y, const B *matrix) const {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < out; j++) {
      auto row = matrix + j * in;
      for (int n = 0; n < x.rows; n++) {
        float s = 0;
        auto p = x[n];
#pragma omp simd reduction(+ : s)
        for (int k = 0; k < in; k++)
          s += p[k] * row[k];
        y[n][j] = bias[j] + s * (scale.empty() ? 1 : scale[j]);
      }
    }
  }
  Tensor operator()(Tensor &x) const {
    Tensor y(x.rows, out);
    if (scale.empty())
      kernel(x, y, weights.data());
    else
      kernel(x, y, packed.data());
    return y;
  }
};
struct Norm {
  Vec gain, bias;
  Norm(py::dict &w, string name)
      : gain(read(w, name + ".weight", {D})),
        bias(read(w, name + ".bias", {D})) {}
  Tensor operator()(Tensor &x) const {
    Tensor y(x.rows, D);
    for (int b = 0; b < x.rows; b++) {
      double mean = 0, var = 0;
      for (int i = 0; i < D; i++)
        mean += x[b][i];
      mean /= D;
      for (int i = 0; i < D; i++) {
        double d = x[b][i] - mean;
        var += d * d;
      }
      float inv = 1 / sqrt(var / D + 1e-5);
      for (int i = 0; i < D; i++)
        y[b][i] = (x[b][i] - mean) * inv * gain[i] + bias[i];
    }
    return y;
  }
};
struct Cache {
  int pos = 0;
  Vec kv[L];
  void reset() {
    pos = 0;
    for (auto &row : kv)
      row.clear();
  }
};
using Batch = vector<Cache *>;
struct Block {
  Norm first, second;
  Linear qkv, project, up, down;
  Block(py::dict &w, string p, bool q)
      : first(w, p + "ln_1"), second(w, p + "ln_2"),
        qkv(w, p + "attn.c_attn", D, 3 * D, q),
        project(w, p + "attn.c_proj", D, D, q),
        up(w, p + "mlp.c_fc", D, 4 * D, q),
        down(w, p + "mlp.c_proj", 4 * D, D, q) {}
  void apply(Tensor &x, Batch &batch, int layer) const {
    auto a = first(x);
    auto q = qkv(a);
    Tensor ctx(x.rows, D);
    for (int n = 0; n < x.rows; n++) {
      auto &kv = batch[n]->kv[layer];
      kv.insert(kv.end(), q[n] + D, q[n] + 3 * D);
      // Only the current token and its predecessors are in this sequence's
      // cache.
      for (int h = 0; h < D; h += K) {
        float scores[T], peak = -INFINITY, total = 0;
        int len = batch[n]->pos + 1;
        for (int t = 0; t < len; t++) {
          float dot = 0;
#pragma omp simd reduction(+ : dot)
          for (int k = 0; k < K; k++)
            dot += q[n][h + k] * kv[t * 2 * D + h + k];
          scores[t] = dot / sqrtf(K);
          peak = max(peak, scores[t]);
        }
        for (int t = 0; t < len; t++) {
          scores[t] = expf(scores[t] - peak);
          total += scores[t];
        }
        for (int t = 0; t < len; t++) {
          float alpha = scores[t] / total;
          for (int k = 0; k < K; k++)
            ctx[n][h + k] += alpha * kv[t * 2 * D + D + h + k];
        }
      }
    }
    auto att = project(ctx);
    for (size_t i = 0; i < x.a.size(); i++)
      x.a[i] += att.a[i];
    auto z = second(x);
    auto hidden = up(z);
    for (float &u : hidden.a)
      u *= 0.5f * (1 + tanhf(0.79788456f * (u + 0.044715f * u * u * u)));
    auto mlp = down(hidden);
    for (size_t i = 0; i < x.a.size(); i++)
      x.a[i] += mlp.a[i];
  }
};
struct Model {
  Linear embedding;
  Vec positions;
  Norm final_norm;
  vector<Block> blocks;
  int threads;
  Model(py::dict w, bool q, int nt)
      : embedding(w, "wte", D, V, q, true),
        positions(read(w, "wpe.weight", {T, D})), final_norm(w, "ln_f"),
        threads(clamp(nt, 1, 32)) {
    for (int i = 0; i < L; i++)
      blocks.emplace_back(w, "h." + to_string(i) + ".", q);
  }
#ifdef FORGE_DEMO
  using Output = vector<Vec>;
#else
  using Output = py::array_t<float>;
#endif
  Output step(vector<int> ids, Batch batch, bool logits) {
    int n = ids.size();
    if (n < 1 || n > 32 || batch.size() != ids.size() ||
        set<Cache *>(batch.begin(), batch.end()).size() != ids.size())
      throw invalid_argument("invalid batch");
    Tensor x(n, D);
    for (int b = 0; b < n; b++) {
      if (!batch[b] || batch[b]->pos >= T || ids[b] < 0 || ids[b] >= V)
        throw invalid_argument("invalid token or context length");
      for (int i = 0; i < D; i++)
        x[b][i] =
            embedding.lookup(ids[b], i) + positions[batch[b]->pos * D + i];
    }
#ifdef FORGE_DEMO
    Output output(n);
#else
    py::array_t<float> output({n, logits ? V : 0});
    auto dest = output.mutable_data();
#endif
    {
      py::gil_scoped_release release;
#ifdef _OPENMP
      omp_set_num_threads(threads);
#endif
      for (int l = 0; l < L; l++)
        blocks[l].apply(x, batch, l);
      for (auto c : batch)
        c->pos++;
      if (logits) {
        auto y = final_norm(x);
        auto scores = embedding(y);
#ifdef FORGE_DEMO
        for (int i = 0; i < n; i++)
          output[i].assign(scores[i], scores[i] + V);
#else
        copy(scores.a.begin(), scores.a.end(), dest);
#endif
      }
    }
    return output;
  }
};
PYBIND11_MODULE(forge, m) {
  py::class_<Cache>(m, "Cache")
      .def(py::init<>())
      .def("reset", &Cache::reset)
      .def_readonly("length", &Cache::pos);
  py::class_<Model>(m, "Model")
      .def(py::init<py::dict, bool, int>())
      .def("step", &Model::step, py::arg("tokens"), py::arg("caches"),
           py::arg("logits") = true);
}
