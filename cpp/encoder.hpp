// A small BERT embedding model: text in, one vector of length 1 out.
// The arithmetic uses no library functions that differ between machines, so the browser and the terminal give the same numbers.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rv {

using Tokens = std::vector<int>;

class Encoder {
 public:
  Encoder(const void* data, std::size_t size);  // the bytes of a .rvm file; throws std::runtime_error if they are not one

  int size() const { return d_; }  // numbers in one vector
  int layers() const { return layers_; }
  int longest() const { return positions_ - 2; }  // most tokens in one text
  const std::vector<std::string>& vocabulary() const { return words_; }

  Tokens tokenize(std::string_view text) const;  // lower case, split at spaces and punctuation, then the longest known pieces
  std::string text(const Tokens& tokens) const;  // pieces joined, single spaces between words

  // `count` texts of `length` tokens each, one after the other in `ids`. Writes count * size() numbers, each vector of length 1.
  // Several threads may use one Encoder at the same time.
  void embed(const int* ids, int count, int length, float* out) const;
  std::vector<float> embed(const Tokens& tokens) const;

 private:
  struct Dense { int in, out; std::vector<float> w, b; };  // w is packed in panels of 8 outputs
  struct Norm { std::vector<float> w, b; };
  struct Layer { Dense q, k, v, o, up, down; Norm n1, n2; };
  void apply(const Dense& m, const float* x, int rows, float* y) const;
  void normalize(const Norm& n, float* x, int rows) const;

  int layers_, d_, heads_, inner_, vocab_, positions_;
  std::vector<std::string> words_;
  std::unordered_map<std::string, int> index_;
  std::vector<float> scale_, place_;
  std::vector<std::int8_t> table_;
  Norm first_;
  std::vector<Layer> stack_;
};

}  // namespace rv
