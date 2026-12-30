// How many texts per second the model reads, on one core. Usage: build/speed models/tiny.rvm
#include <chrono>
#include <cstdio>
#include "../tests/files.hpp"
#include "encoder.hpp"
int main(int argc, char** argv) {
  const std::string bytes = read_file(argc > 1 ? argv[1] : "models/tiny.rvm");
  rv::Encoder e(bytes.data(), bytes.size());
  const rv::Tokens t = e.tokenize("the train to london leaves at seven tonight");
  std::vector<int> ids;
  for (int i = 0; i < 256; ++i) ids.insert(ids.end(), t.begin(), t.end());
  std::vector<float> out(256 * e.size());
  const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const double start = now();
  int done = 0;
  while (now() - start < 1) e.embed(ids.data(), 256, int(t.size()), out.data()), done += 256;
  std::printf("%.0f texts of %zu words per second\n", done / (now() - start), t.size());
}
