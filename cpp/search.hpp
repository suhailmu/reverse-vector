// The search for a hidden text. It gets a vector, never the text. Rules: SPEC.md, sections 2 to 5.
#pragma once
#include <optional>
#include <set>
#include <span>

#include "encoder.hpp"

namespace rv {

constexpr int MostTokens = 24, Shortlist = 20, SmallWords = 100, SmallTried = 30, Drafts = 3;

struct Dictionary {
  std::vector<int> tokens;     // usable tokens, in the order of the word list
  std::vector<float> vectors;  // the vector of each token on its own, one after the other
  std::vector<int> small;      // places in `tokens` of the small words
};
Dictionary list_words(const Encoder& model);                                     // without the vectors
void read_words(const Encoder& model, Dictionary& words, int from, int to);            // fills vectors [from, to)
Dictionary make_dictionary(const Encoder& model);                                      // both
bool legal(const Encoder& model, const Tokens& text);                            // short enough, and reads back as the same tokens
std::vector<int> closest_words(const Dictionary& words, const Encoder& model, std::span<const float> target, int count);  // places in `tokens`, best first, no pieces

// Two axes at right angles to the target and to each other. They turn a vector into a place on the bullseye.
struct View {
  std::vector<float> across, up;
  View(std::span<const float> target, unsigned seed);
};

struct Test {
  Tokens text;
  float likeness;    // cosine similarity to the target
  float across, up;  // the vector seen along two fixed axes at right angles to the target
};

class Attempt {
 public:
  // `number` counts from 0. `target` has length 1 and model.size() numbers.
  Attempt(const Encoder& model, const Dictionary& words, std::vector<float> target, int number, bool words_stay, unsigned seed);

  // One generation: plan(), then test() until it returns 0, then settle().
  int plan();                                              // number of texts that will be tested. 0: nothing is left to try
  int test(int most);                                      // tests up to `most` further texts and returns how many
  bool settle();                                           // keeps the best drafts. False: no new text was good enough, or none was planned
  const std::vector<Test>& tested() const { return tests_; }  // the tests of this generation so far, in order

  int generation() const { return generation_; }           // 0 before the first settle()
  const Tokens& guess() const { return drafts_.front().text; }  // valid from generation 1
  float likeness() const { return drafts_.front().likeness; }
  const std::vector<float>& vector() const { return drafts_.front().vector; }
  float across() const { return drafts_.front().across; }  // the place of the guess, from its own test
  float up() const { return drafts_.front().up; }
  bool found() const { return found_; }
  bool over() const { return over_; }                      // found, or nothing new was good enough
  long long count() const { return count_; }               // all tests of this attempt

 private:
  struct Draft { Tokens text; float likeness, across, up; std::vector<float> vector; };
  void add_changes(const Draft& d);
  std::vector<int> shortlist(const std::vector<float>& base) const;

  const Encoder& model_;
  const Dictionary& words_;
  std::vector<float> target_;
  View view_;
  int number_, generation_ = 0;
  bool stay_, found_ = false, over_ = false;
  long long count_ = 0;
  std::vector<Draft> drafts_, fresh_;
  std::optional<Draft> match_;                             // the first tested text whose vector is the target
  std::set<Tokens> seen_;
  std::vector<Tokens> plan_[MostTokens + 1];
  std::vector<int> order_;                                 // lengths of the next batches
  std::size_t done_[MostTokens + 1] = {}, next_ = 0;
  std::vector<Test> tests_;
};

// Marks the words of `now` that are new compared with `before` (longest common sequence of words, split at spaces).
std::vector<bool> new_words(const std::string& before, const std::string& now);

}  // namespace rv
