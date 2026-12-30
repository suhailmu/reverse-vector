// The C++ model has to give the tokens and the vectors that PyTorch gives (tests/golden, written by tools/export_model.py).
#include <cmath>
#include <sstream>

#include "../cpp/encoder.hpp"
#include "check.hpp"
#include "files.hpp"

static double dot(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
  return s;
}

static void check_model(const std::string& name) {
  const std::string bytes = read_file("models/" + name + ".rvm");
  rv::Encoder e(bytes.data(), bytes.size());
  std::istringstream golden(read_file("tests/golden/" + name + ".txt"));
  std::string text, ids, numbers;
  double lowest = 1;
  std::vector<rv::Tokens> all;
  while (std::getline(golden, text) && std::getline(golden, ids) && std::getline(golden, numbers)) {
    for (std::size_t p; (p = text.find("\\t")) != std::string::npos;) text.replace(p, 2, "\t");
    rv::Tokens want;
    std::istringstream a(ids);
    for (int v; a >> v;) want.push_back(v);
    const rv::Tokens got = e.tokenize(text);
    CHECK(got == want);
    if (got != want) std::printf("  tokens differ: %s\n", text.c_str());
    std::vector<float> reference;
    std::istringstream b(numbers);
    for (float v; b >> v;) reference.push_back(v);
    const auto mine = e.embed(want);
    CHECK(int(mine.size()) == e.size() && mine.size() == reference.size());
    CHECK(std::abs(dot(mine, mine) - 1) < 1e-5);
    lowest = std::min(lowest, dot(mine, reference));
    all.push_back(want);
  }
  CHECK(all.size() == 12);
  std::printf("  %s: lowest likeness to PyTorch %.6f\n", name.c_str(), lowest);
  CHECK(lowest > 0.9995);

  // A text gives the same vector alone and among others, to the last bit. Otherwise "the same vector" would depend on luck.
  const rv::Tokens one = e.tokenize("the train leaves at seven"), two = e.tokenize("my password is orange tiger");
  std::vector<int> many;
  for (int i = 0; i < 37; ++i) { const auto& t = i == 21 ? one : two; many.insert(many.end(), t.begin(), t.end()); }
  std::vector<float> out(37 * e.size());
  e.embed(many.data(), 37, int(one.size()), out.data());
  const auto alone = e.embed(one);
  CHECK(std::equal(alone.begin(), alone.end(), out.begin() + 21 * e.size()));
}

int main() {
  for (const char* name : {"tiny", "l3", "l6"}) check_model(name);

  const std::string bytes = read_file("models/tiny.rvm");
  rv::Encoder e(bytes.data(), bytes.size());
  CHECK(e.size() == 128 && e.layers() == 2 && e.vocabulary().size() == 30522);
  CHECK(e.text(e.tokenize("Can you send it before lunch?")) == "can you send it before lunch?");
  CHECK(e.text(e.tokenize("electroencephalography")) == "electroencephalography");
  CHECK(e.tokenize("").empty() && e.tokenize("  \n").empty());
  const auto a = e.embed(e.tokenize("dog bites man")), b = e.embed(e.tokenize("man bites dog"));
  CHECK(dot(a, b) < 0.99999);  // the order of the words changes the vector

  bool refused = false;
  try { rv::Encoder bad("nonsense", 8); } catch (const std::runtime_error&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { rv::Encoder cut(bytes.data(), bytes.size() / 2); } catch (const std::runtime_error&) { refused = true; }
  CHECK(refused);
  // A damaged header is refused before it is used: layers, numbers, heads, inner size, words, places.
  for (int field = 0; field < 6; ++field)
    for (std::int32_t value : {0, -8}) {
      std::string damaged = bytes;
      std::memcpy(&damaged[4 + 4 * field], &value, 4);
      refused = false;
      try { rv::Encoder bad(damaged.data(), damaged.size()); } catch (const std::runtime_error&) { refused = true; }
      CHECK(refused);
    }
  DONE("test_encoder");
}
