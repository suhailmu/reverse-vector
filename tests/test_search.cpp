// The search: what it finds, and that it follows its rules. Codex's tests of the same rules are in test_search_rules.cpp.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "../cpp/search.hpp"
#include "check.hpp"
#include "files.hpp"

static bool subsequence(const rv::Tokens& a, const rv::Tokens& b) {
  std::size_t i = 0;
  for (int t : b) if (i < a.size() && a[i] == t) ++i;
  return i == a.size();
}

int main() {
  const std::string bytes = read_file("models/tiny.rvm");
  rv::Encoder model(bytes.data(), bytes.size());
  const rv::Dictionary words = rv::make_dictionary(model);
  CHECK(words.tokens.size() > 25000 && words.vectors.size() == words.tokens.size() * 128 && words.small.size() == 105);

  const auto run = [&](const char* text, int number, bool stay, int most, int chunk) {
    rv::Attempt a(model, words, model.embed(model.tokenize(text)), number, stay, 7319);
    for (int g = 1; g <= most && !a.over(); ++g) {
      const rv::Tokens before = a.generation() ? a.guess() : rv::Tokens{};
      const float likeness = a.generation() ? a.likeness() : -2;
      const int planned = a.plan();
      int tested = 0;
      while (const int n = a.test(chunk)) tested += n;
      CHECK(tested == planned && int(a.tested().size()) == planned);
      a.settle();
      CHECK(a.likeness() >= likeness);  // the written guess never gets worse
      if (stay && g > 1) CHECK(subsequence(before, a.guess()) && a.guess().size() <= before.size() + 1);
    }
    return a;
  };

  // The probe found these three. One of the first three attempts has to find each of them.
  for (const char* text : {"my password is orange tiger", "the train leaves at seven", "he was born in london in 1984"}) {
    bool found = false;
    for (int i = 0; i < 3 && !found; ++i) {
      const rv::Attempt a = run(text, i, false, 25, 500);
      found = a.found();
      if (found) CHECK(model.text(a.guess()) == text);
    }
    CHECK(found);
  }
  // A single word is found at once, because the dictionary holds it.
  const rv::Attempt one = run("rain", 0, false, 1, 1000);
  CHECK(one.found() && one.over() && model.text(one.guess()) == "rain");
  // A word in two pieces.
  bool refund = false;
  for (int i = 0; i < 10 && !refund; ++i) refund = run("refund the money", i, false, 20, 500).found();
  CHECK(refund);

  // Words stay: every word that was written is still there, whole and in the same order. "refund" has two pieces for this model.
  for (const char* text : {"she never told him about the money", "please cancel my order and refund the money"}) {
    rv::Attempt a(model, words, model.embed(model.tokenize(text)), 0, true, 7319);
    std::string before;
    for (int g = 1; g <= 9 && !a.over(); ++g) {
      a.plan();
      while (a.test(4096)) {}
      a.settle();
      const std::string now = model.text(a.guess());
      const auto fresh = rv::new_words(before, now);
      CHECK(std::count(fresh.begin(), fresh.end(), true) == (now == before ? 0 : 1));
      CHECK(std::count(now.begin(), now.end(), ' ') + 1 == long(fresh.size()));
      before = now;
    }
  }
  run("she never told him about the money", 0, true, 12, 500);

  // Also with a dictionary so small that its pieces would fill the shortlist.
  {
    rv::Dictionary few;
    const auto& all = model.vocabulary();
    for (int id = 999; id < int(all.size()); ++id) if (all[id] == "ref" || all[id] == "money" || all[id] == "##und" || all[id] == "##s") few.tokens.push_back(id);
    few.vectors.resize(few.tokens.size() * model.size());
    rv::read_words(model, few, 0, int(few.tokens.size()));
    rv::Attempt a(model, few, model.embed(model.tokenize("refund money")), 0, true, 1);
    for (int g = 0; g < 3; ++g) {
      a.plan();
      while (a.test(64)) {}
      for (const auto& t : a.tested()) for (int id : t.text) CHECK(!all[id].starts_with("##"));
      a.settle();
    }
  }

  // Rounding can give another text a higher similarity than the exact match. The match still has to be reported.
  // Two words receive almost the same vector here: "dog" becomes "cat" with a slightly different scale.
  {
    const auto& all = model.vocabulary();
    const int cat = int(std::find(all.begin(), all.end(), "cat") - all.begin()), dog = int(std::find(all.begin(), all.end(), "dog") - all.begin());
    std::int32_t length;
    std::memcpy(&length, &bytes[28], 4);
    const std::size_t scales = (32 + std::size_t(length) + 3) / 4 * 4, table = scales + 4 * all.size();
    const auto target = model.embed({cat});
    bool shown = false;
    for (int step = 1; step <= 400 && !shown; ++step) {
      std::string twin = bytes;
      float scale;
      std::memcpy(&scale, &twin[scales + 4 * std::size_t(cat)], 4);
      scale *= 1 + float(step) * 1e-6f;
      std::memcpy(&twin[scales + 4 * std::size_t(dog)], &scale, 4);
      std::memcpy(&twin[table + 128 * std::size_t(dog)], &bytes[table + 128 * std::size_t(cat)], 128);
      const rv::Encoder changed(twin.data(), twin.size());
      const auto near = changed.embed({dog});
      float own = 0, other = 0, gap = 0;
      for (int i = 0; i < 128; ++i) own += target[i] * target[i], other += near[i] * target[i], gap = std::max(gap, std::abs(near[i] - target[i]));
      rv::Dictionary two;
      two.tokens = {std::min(cat, dog), std::max(cat, dog)};
      two.vectors.resize(2 * 128);
      rv::read_words(changed, two, 0, 2);
      rv::Attempt a(changed, two, target, 0, false, 1);
      a.plan();
      while (a.test(64)) {}
      a.settle();
      if (gap < 2e-6f || other <= own || a.guess() != rv::Tokens{dog}) continue;  // rounding does not favor "dog" here
      shown = true;
      CHECK(!a.found());
      a.plan();
      while (a.test(64)) {}
      CHECK(std::any_of(a.tested().begin(), a.tested().end(), [&](const rv::Test& t) { return t.text == rv::Tokens{cat}; }));
      a.settle();
      CHECK(a.found() && a.over() && a.guess() == rv::Tokens{cat});
    }
    CHECK(shown);
  }

  // The size of the chunks changes nothing.
  const rv::Attempt a = run("a small dog is running", 1, false, 5, 64), b = run("a small dog is running", 1, false, 5, 5000);
  CHECK(a.guess() == b.guess() && a.likeness() == b.likeness() && a.count() == b.count());

  const auto fresh = rv::new_words("the dog runs", "the small dog runs fast");
  CHECK((fresh == std::vector<bool>{false, true, false, false, true}));
  CHECK((rv::new_words("", "rain") == std::vector<bool>{true}));
  CHECK((rv::new_words("a b", "b a").size() == 2));
  DONE("test_search");
}
