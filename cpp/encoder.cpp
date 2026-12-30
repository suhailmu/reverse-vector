#include "encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "simd.hpp"

namespace rv {
namespace {

float from_half(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
  if (e == 0) { const float v = float(m) / 16777216.f; return sign ? -v : v; }
  const std::uint32_t bits = sign | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13);
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

struct Reader {
  const char* p; const char* end; const char* begin;
  const char* take(std::size_t n) {
    if (n > std::size_t(end - p)) throw std::runtime_error("the model file is too short");
    return std::exchange(p, p + n);
  }
  int integer() { std::int32_t v; std::memcpy(&v, take(4), 4); return v; }
  void align() { take((4 - (p - begin) % 4) % 4); }
  std::vector<float> halves(std::size_t n) {
    const char* from = take(2 * n);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) { std::uint16_t h; std::memcpy(&h, from + 2 * i, 2); out[i] = from_half(h); }
    return out;
  }
};

bool is_space(unsigned char c) { return c == ' ' || (c >= 9 && c <= 13); }
bool is_mark(unsigned char c) { return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126); }
int bytes_of(unsigned char c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

}  // namespace

Encoder::Encoder(const void* data, std::size_t size) {
  Reader r{static_cast<const char*>(data), static_cast<const char*>(data) + size, static_cast<const char*>(data)};
  if (size < 32 || std::memcmp(r.take(4), "RVM1", 4)) throw std::runtime_error("not a model file");
  layers_ = r.integer(), d_ = r.integer(), heads_ = r.integer(), inner_ = r.integer(), vocab_ = r.integer(), positions_ = r.integer();
  if (std::min({layers_, d_, heads_, inner_, vocab_, positions_}) <= 0) throw std::runtime_error("the model has an unexpected shape");
  const std::size_t length = r.integer();
  const std::string all_words(r.take(length), length);
  r.align();
  for (std::size_t a = 0; a <= all_words.size();) {
    const std::size_t b = std::min(all_words.find('\n', a), all_words.size());
    index_.emplace(all_words.substr(a, b - a), int(words_.size()));
    words_.push_back(all_words.substr(a, b - a));
    a = b + 1;
  }
  if (int(words_.size()) != vocab_ || d_ % 8 || inner_ % 8 || d_ % heads_ || (d_ / heads_) % 4) throw std::runtime_error("the model has an unexpected shape");
  scale_.resize(vocab_);
  std::memcpy(scale_.data(), r.take(4 * std::size_t(vocab_)), 4 * std::size_t(vocab_));
  const char* table = r.take(std::size_t(vocab_) * d_);
  table_.assign(table, table + std::size_t(vocab_) * d_);
  r.align();
  place_ = r.halves(std::size_t(positions_) * d_);
  auto norm = [&] { Norm n; n.w = r.halves(d_), n.b = r.halves(d_); return n; };
  auto dense = [&](int in, int out) {
    const std::vector<float> plain = r.halves(std::size_t(in) * out);
    Dense m{in, out, std::vector<float>(plain.size()), r.halves(out)};
    for (int j = 0; j < out; j += 8)
      for (int i = 0; i < in; ++i) std::copy_n(&plain[std::size_t(i) * out + j], 8, &m.w[std::size_t(j) * in + 8 * i]);
    return m;
  };
  first_ = norm();
  for (int i = 0; i < layers_; ++i) {
    Layer l;
    l.q = dense(d_, d_), l.k = dense(d_, d_), l.v = dense(d_, d_), l.o = dense(d_, d_), l.n1 = norm();
    l.up = dense(d_, inner_), l.down = dense(inner_, d_), l.n2 = norm();
    stack_.push_back(std::move(l));
  }
}

Tokens Encoder::tokenize(std::string_view text) const {
  // First words and single punctuation marks. Longer marks are the ones that phones and word processors insert.
  std::vector<std::string> parts;
  bool open = false;
  for (std::size_t i = 0; i < text.size();) {
    const unsigned char c = text[i];
    const std::string sign(text.substr(i, bytes_of(c)));
    i += sign.size();
    const bool long_mark = sign.size() == 3 && sign.compare(0, 2, "\xE2\x80") == 0 && (unsigned char)sign[2] >= 0x90 && (unsigned char)sign[2] <= 0xA7;
    if (is_space(c) || sign == "\xC2\xA0") open = false;
    else if (is_mark(c) || long_mark) parts.push_back(sign), open = false;
    else {
      if (!open) parts.emplace_back(), open = true;
      parts.back() += c >= 'A' && c <= 'Z' ? std::string(1, char(c + 32)) : sign;
    }
  }
  Tokens out;
  for (const std::string& w : parts) {
    Tokens pieces;
    for (std::size_t a = 0; a < w.size();) {
      std::size_t b = w.size();
      auto found = index_.end();
      for (; b > a; --b) {
        if (b < w.size() && ((unsigned char)w[b] & 0xC0) == 0x80) continue;  // not inside a letter
        if ((found = index_.find((a ? "##" : "") + w.substr(a, b - a))) != index_.end()) break;
      }
      if (found == index_.end()) { pieces = {index_.at("[UNK]")}; break; }
      pieces.push_back(found->second);
      a = b;
    }
    out.insert(out.end(), pieces.begin(), pieces.end());
  }
  return out;
}

std::string Encoder::text(const Tokens& tokens) const {
  std::string out;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const std::string& w = words_.at(tokens[i]);
    if (w.starts_with("##")) { out += w.substr(2); continue; }
    if (i && !(w.size() == 1 && std::strchr(".,?!;:)", w[0]))) out += ' ';
    out += w;
  }
  return out;
}

void Encoder::apply(const Dense& m, const float* x, int rows, float* y) const {
  for (int j = 0; j < m.out; j += 8) {
    const float* w = &m.w[std::size_t(j) * m.in];
    const f4 b0 = load(&m.b[j]), b1 = load(&m.b[j + 4]);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const float *x0 = x + std::size_t(r) * m.in, *x1 = x0 + m.in, *x2 = x1 + m.in, *x3 = x2 + m.in;
      f4 a0 = b0, a1 = b1, c0 = b0, c1 = b1, e0 = b0, e1 = b1, g0 = b0, g1 = b1;
      for (int i = 0; i < m.in; ++i) {
        const f4 w0 = load(w + 8 * i), w1 = load(w + 8 * i + 4);
        a0 += w0 * x0[i], a1 += w1 * x0[i], c0 += w0 * x1[i], c1 += w1 * x1[i];
        e0 += w0 * x2[i], e1 += w1 * x2[i], g0 += w0 * x3[i], g1 += w1 * x3[i];
      }
      float* t = y + std::size_t(r) * m.out + j;
      store(t, a0), store(t + 4, a1), t += m.out, store(t, c0), store(t + 4, c1), t += m.out;
      store(t, e0), store(t + 4, e1), t += m.out, store(t, g0), store(t + 4, g1);
    }
    for (; r < rows; ++r) {
      const float* x0 = x + std::size_t(r) * m.in;
      f4 a0 = b0, a1 = b1;
      for (int i = 0; i < m.in; ++i) a0 += load(w + 8 * i) * x0[i], a1 += load(w + 8 * i + 4) * x0[i];
      float* t = y + std::size_t(r) * m.out + j;
      store(t, a0), store(t + 4, a1);
    }
  }
}

void Encoder::normalize(const Norm& n, float* x, int rows) const {
  const f4 share = all(1.f / float(d_));
  for (int r = 0; r < rows; ++r, x += d_) {
    f4 s = all(0), v = all(0);
    for (int i = 0; i < d_; i += 4) s += load(x + i);
    const f4 mean = all(sum(s)) * share;
    for (int i = 0; i < d_; i += 4) { const f4 a = load(x + i) - mean; v += a * a; }
    const f4 scale = all(1.f / std::sqrt(sum(v) / float(d_) + 1e-12f));
    for (int i = 0; i < d_; i += 4) store(x + i, (load(x + i) - mean) * scale * load(&n.w[i]) + load(&n.b[i]));
  }
}

void Encoder::embed(const int* ids, int count, int length, float* out) const {
  thread_local std::vector<float> x_, q_, k_, v_, y_, h_, a_;
  if (length < 1 || length > longest()) throw std::runtime_error("the text is empty or too long");
  constexpr int Group = 32;  // enough to keep the arithmetic busy, small enough for the cache
  if (count > Group) {
    for (int i = 0; i < count; i += Group) embed(ids + std::size_t(i) * length, std::min(Group, count - i), length, out + std::size_t(i) * d_);
    return;
  }
  const int n = length + 2, rows = n * count, wide = d_ / heads_;
  for (auto* v : {&x_, &q_, &k_, &v_, &y_}) v->resize(std::size_t(rows) * d_);
  h_.resize(std::size_t(rows) * inner_), a_.resize(n + 3);
  const int start = 101, stop = 102;
  for (int c = 0; c < count; ++c)
    for (int t = 0; t < n; ++t) {
      const int id = t == 0 ? start : t == n - 1 ? stop : ids[std::size_t(c) * length + t - 1];
      if (id < 0 || id >= vocab_) throw std::runtime_error("unknown token");
      const std::int8_t* e = &table_[std::size_t(id) * d_];
      const float s = scale_[id], *p = &place_[std::size_t(t) * d_];
      float* x = &x_[std::size_t(c * n + t) * d_];
      for (int i = 0; i < d_; ++i) x[i] = float(e[i]) * s + p[i];
    }
  normalize(first_, x_.data(), rows);
  const f4 shrink = all(1.f / std::sqrt(float(wide)));
  for (const Layer& l : stack_) {
    apply(l.q, x_.data(), rows, q_.data()), apply(l.k, x_.data(), rows, k_.data()), apply(l.v, x_.data(), rows, v_.data());
    std::vector<float>& mixed = y_;
    for (int c = 0; c < count; ++c)
      for (int h = 0; h < heads_; ++h) {
        const std::size_t base = std::size_t(c) * n * d_ + h * wide;
        for (int i = 0; i < n; ++i) {
          const float* q = &q_[base + std::size_t(i) * d_];
          float top = -1e30f;
          for (int j = 0; j < n; ++j) {
            const float* k = &k_[base + std::size_t(j) * d_];
            f4 s = all(0);
            for (int u = 0; u < wide; u += 4) s += load(q + u) * load(k + u);
            a_[j] = sum(s * shrink), top = std::max(top, a_[j]);
          }
          for (int j = n; j < int(a_.size()); ++j) a_[j] = -1e30f;
          float total = 0;
          for (int j = 0; j < n; j += 4) store(&a_[j], exp4(load(&a_[j]) - all(top)));
          for (int j = 0; j < n; ++j) total += a_[j];
          float* to = &mixed[base + std::size_t(i) * d_];
          for (int u = 0; u < wide; u += 4) {
            f4 s = all(0);
            for (int j = 0; j < n; ++j) s += load(&v_[base + std::size_t(j) * d_ + u]) * a_[j];
            store(to + u, s / all(total));
          }
        }
      }
    apply(l.o, mixed.data(), rows, q_.data());
    for (int i = 0; i < rows * d_; i += 4) store(&x_[i], load(&x_[i]) + load(&q_[i]));
    normalize(l.n1, x_.data(), rows);
    apply(l.up, x_.data(), rows, h_.data());
    for (int i = 0; i < rows * inner_; i += 4) store(&h_[i], gelu4(load(&h_[i])));
    apply(l.down, h_.data(), rows, q_.data());
    for (int i = 0; i < rows * d_; i += 4) store(&x_[i], load(&x_[i]) + load(&q_[i]));
    normalize(l.n2, x_.data(), rows);
  }
  for (int c = 0; c < count; ++c) {
    float* to = out + std::size_t(c) * d_;
    f4 size = all(0);
    for (int i = 0; i < d_; i += 4) {
      f4 s = all(0);
      for (int t = 0; t < n; ++t) s += load(&x_[std::size_t(c * n + t) * d_ + i]);
      store(to + i, s), size += s * s;
    }
    const f4 shorter = all(1.f / std::sqrt(sum(size)));
    for (int i = 0; i < d_; i += 4) store(to + i, load(to + i) * shorter);
  }
}

std::vector<float> Encoder::embed(const Tokens& tokens) const {
  std::vector<float> out(d_);
  embed(tokens.data(), 1, int(tokens.size()), out.data());
  return out;
}

}  // namespace rv
