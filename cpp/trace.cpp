// Prints every generation of a run, with the exact bits of the numbers. The browser code has to print the same (tests/test_wasm.mjs).
// Usage: build/trace <model.rvm> <stay|change> <generations> <attempts> <phrase>
#include <bit>
#include <cstdio>

#include "../tests/files.hpp"
#include "hand.hpp"
#include "search.hpp"

int main(int argc, char** argv) {
  if (argc != 6) return std::puts("usage: trace <model.rvm> <stay|change> <generations> <attempts> <phrase>"), 2;
  const std::string bytes = read_file(argv[1]);
  const rv::Encoder model(bytes.data(), bytes.size());
  const rv::Dictionary words = rv::make_dictionary(model);
  const auto mix = [](unsigned h, float v) { return (h ^ std::bit_cast<unsigned>(v)) * 16777619u; };
  for (int i = 0; i < std::stoi(argv[4]); ++i) {
    rv::Attempt a(model, words, model.embed(model.tokenize(argv[5])), i, std::string(argv[2]) == "stay", 7319);
    for (int g = 1; g <= std::stoi(argv[3]) && !a.over(); ++g) {
      const int planned = a.plan();
      while (a.test(1000)) {}
      unsigned sign = 2166136261u;
      for (const auto& t : a.tested()) sign = mix(mix(mix(sign, t.likeness), t.across), t.up);
      a.settle();
      const rv::Writing w = rv::write(model.text(a.guess()), i, 7319);
      std::printf("%d %d %d %08x %08x %08x %d%d %s\n", i, g, planned, sign, std::bit_cast<unsigned>(a.likeness()), std::bit_cast<unsigned>(w.width), a.found(), a.over(), model.text(a.guess()).c_str());
    }
  }
}
