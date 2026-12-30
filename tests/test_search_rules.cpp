// Contract tests: no search implementation, private members, or held-out phrases
// are used by the oracle. Run from the repository root, with models/tiny.rvm.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "../cpp/search.hpp"
#include "check.hpp"
#include "files.hpp"

namespace {
using rv::Tokens;
using Texts = std::set<Tokens>;
constexpr double ScoreError = 2e-6;

void require(bool ok, const char* explanation) {
  if (!ok) throw std::runtime_error(explanation);
}

bool letters(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= 'a' && c <= 'z'; });
}
bool digits(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}
bool mark(const std::string& s) {
  if (s.size() != 1) return false;
  const unsigned char c = s[0];
  return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
         (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}
bool piece(const std::string& s) { return s.starts_with("##"); }
bool usable(const std::string& s) {
  if (letters(s) || digits(s) || mark(s)) return true;
  return piece(s) && s.size() > 2 && std::all_of(s.begin() + 2, s.end(), [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  });
}

double dot(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "vector dimensions differ");
  double result = 0;
  for (std::size_t i = 0; i < a.size(); ++i) result += double(a[i]) * b[i];
  return result;
}
bool found(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(std::abs(double(a[i]) - b[i]) < 0.000001)) return false;
  return true;
}
bool legal_text(const rv::Encoder& e, const Tokens& t) {
  if (t.empty() || t.size() > 24) return false;
  for (std::size_t i = 0; i < t.size(); ++i) {
    if (t[i] < 0 || std::size_t(t[i]) >= e.vocabulary().size()) return false;
    if (piece(e.vocabulary()[t[i]]) && (i == 0 || mark(e.vocabulary()[t[i - 1]]))) return false;
  }
  return e.tokenize(e.text(t)) == t;
}
int id(const rv::Encoder& e, const std::string& word) {
  const auto& v = e.vocabulary();
  const auto it = std::find(v.begin(), v.end(), word);
  require(it != v.end(), "fixture token missing from tiny vocabulary");
  return int(it - v.begin());
}
bool subsequence(const Tokens& before, const Tokens& now) {
  std::size_t p = 0;
  for (int t : now) if (p < before.size() && before[p] == t) ++p;
  return p == before.size();
}

// Independent black-box evaluations, batched only by equal token count. Reuse
// them across chunk-size runs so test overhead does not multiply model work.
struct Vectors {
  const rv::Encoder& model;
  std::map<Tokens, std::vector<float>> saved;
  void prepare(const Texts& texts) {
    std::map<std::size_t, std::vector<Tokens>> groups;
    for (const auto& t : texts) if (!saved.contains(t)) groups[t.size()].push_back(t);
    for (const auto& [length, group] : groups) {
      for (std::size_t from = 0; from < group.size(); from += 32) {
        const std::size_t count = std::min(std::size_t(32), group.size() - from);
        Tokens flat;
        for (std::size_t k = 0; k < count; ++k) flat.insert(flat.end(), group[from + k].begin(), group[from + k].end());
        std::vector<float> out(count * model.size());
        model.embed(flat.data(), int(count), int(length), out.data());
        for (std::size_t k = 0; k < count; ++k)
          saved.emplace(group[from + k], std::vector<float>(out.begin() + k * model.size(), out.begin() + (k + 1) * model.size()));
      }
    }
  }
  const std::vector<float>& get(const Tokens& t) {
    if (!saved.contains(t)) prepare(Texts{t});
    return saved.at(t);
  }
};

rv::Dictionary reference_dictionary(const rv::Encoder& e, Vectors& vectors) {
  rv::Dictionary d;
  int small_count = 0;
  for (std::size_t t = 999; t < e.vocabulary().size(); ++t) {
    const auto& word = e.vocabulary()[t];
    if (!usable(word)) continue;
    if ((letters(word) && small_count++ < 100) ||
        (word.size() == 1 && std::string(".,?!'").find(word[0]) != std::string::npos))
      d.small.push_back(int(d.tokens.size()));
    d.tokens.push_back(int(t));
  }
  Texts singletons;
  for (int t : d.tokens) singletons.insert(Tokens{t});
  vectors.prepare(singletons);
  for (int t : d.tokens) {
    const auto& v = vectors.get(Tokens{t});
    d.vectors.insert(d.vectors.end(), v.begin(), v.end());
  }
  return d;
}

std::vector<float> word_vector(const rv::Dictionary& d, int place, int width) {
  return {d.vectors.begin() + std::size_t(place) * width, d.vectors.begin() + std::size_t(place + 1) * width};
}

rv::Dictionary subset(const rv::Encoder& e, const rv::Dictionary& all, std::vector<int> ids) {
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  rv::Dictionary d;
  for (int token : ids) {
    const auto it = std::find(all.tokens.begin(), all.tokens.end(), token);
    require(it != all.tokens.end(), "fixture token is not usable");
    const int p = int(it - all.tokens.begin());
    if (std::find(all.small.begin(), all.small.end(), p) != all.small.end()) d.small.push_back(int(d.tokens.size()));
    d.tokens.push_back(token);
    const auto v = word_vector(all, p, e.size());
    d.vectors.insert(d.vectors.end(), v.begin(), v.end());
  }
  return d;
}

void dictionary_rules(const rv::Encoder& e, const rv::Dictionary& want) {
  CHECK(rv::MostTokens == 24 && rv::Shortlist == 20 && rv::SmallTried == 30 && rv::SmallWords == 100 && rv::Drafts == 3);
  auto listed = rv::list_words(e);
  CHECK(listed.tokens == want.tokens);
  const std::set<int> small(listed.small.begin(), listed.small.end());
  CHECK(small == std::set<int>(want.small.begin(), want.small.end()));
  CHECK(small.size() == 105 && listed.small.size() == small.size());
  require(listed.tokens == want.tokens, "cannot test dictionary ranges with wrong token indexing");

  // Check half-open ranges, overlap, the tail, and an empty range. Sentinel
  // values expose writes outside the requested range, including reallocations.
  listed.vectors.assign(want.vectors.size(), -17.25f);
  auto expected = listed.vectors;
  const int count = int(want.tokens.size());
  const auto first_piece = std::find_if(want.tokens.begin(), want.tokens.end(), [&](int t) { return piece(e.vocabulary()[t]); });
  require(first_piece != want.tokens.end(), "tiny has no word pieces");
  const int p = int(first_piece - want.tokens.begin());
  for (const auto [from, to] : {std::pair{0, 7}, {3, 11}, {p, p + 3}, {count - 3, count}, {19, 19}}) {
    rv::read_words(e, listed, from, to);
    std::copy(want.vectors.begin() + std::size_t(from) * e.size(), want.vectors.begin() + std::size_t(to) * e.size(),
              expected.begin() + std::size_t(from) * e.size());
    CHECK(listed.vectors == expected);
  }
  const auto made = rv::make_dictionary(e);
  CHECK(made.tokens == want.tokens);
  CHECK(std::set<int>(made.small.begin(), made.small.end()) == small);
  CHECK(made.small.size() == small.size());
  CHECK(made.vectors == want.vectors);
}

void legality_rules(const rv::Encoder& e) {
  const int cat = id(e, "cat"), s = id(e, "##s"), stop = id(e, ".");
  CHECK(!rv::legal(e, {}));
  CHECK(rv::legal(e, Tokens(24, cat)));
  CHECK(!rv::legal(e, Tokens(25, cat)));
  CHECK(!rv::legal(e, Tokens{s}));
  CHECK(!rv::legal(e, Tokens{cat, stop, s}));
  // Joining pieces is not sufficient: 'cat' + '##s' retokenizes as 'cats'.
  CHECK(e.tokenize(e.text(Tokens{cat, s})) != (Tokens{cat, s}));
  CHECK(!rv::legal(e, Tokens{cat, s}));
  const auto long_word = e.tokenize("electroencephalography");
  CHECK(long_word.size() > 1 && rv::legal(e, long_word));
  std::vector<int> sample{cat, s, stop, id(e, "##ing"), id(e, "##1"), id(e, "7"), id(e, "!"), id(e, "'")};
  for (int a : sample) {
    CHECK(rv::legal(e, Tokens{a}) == legal_text(e, Tokens{a}));
    for (int b : sample) {
      CHECK(rv::legal(e, Tokens{a, b}) == legal_text(e, Tokens{a, b}));
      for (int c : sample) CHECK(rv::legal(e, Tokens{a, b, c}) == legal_text(e, Tokens{a, b, c}));
    }
  }
}

std::vector<int> rank_words(const rv::Dictionary& d, const rv::Encoder& e, const std::vector<float>& target) {
  std::vector<int> places;
  for (std::size_t p = 0; p < d.tokens.size(); ++p)
    if (!piece(e.vocabulary()[d.tokens[p]])) places.push_back(int(p));
  std::vector<double> scores(d.tokens.size());
  for (int p : places) scores[p] = dot(word_vector(d, p, e.size()), target);
  std::stable_sort(places.begin(), places.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  return places;
}

void closest_rules(const rv::Encoder& e, const rv::Dictionary& d, const std::vector<float>& target) {
  const auto ranked = rank_words(d, e, target);
  for (int n : {0, 1, 10, 43}) {
    const auto got = rv::closest_words(d, e, target, n);
    CHECK(int(got.size()) == n);
    CHECK(std::set<int>(got.begin(), got.end()).size() == got.size());
    for (std::size_t k = 0; k < got.size(); ++k) {
      require(got[k] >= 0 && std::size_t(got[k]) < d.tokens.size(), "closest_words returned an invalid place");
      CHECK(!piece(e.vocabulary()[d.tokens[got[k]]]));
      CHECK(std::abs(dot(word_vector(d, got[k], e.size()), target) - dot(word_vector(d, ranked[k], e.size()), target)) < ScoreError);
      // A score tolerance is not permission to return a different rank.
      const double score = dot(word_vector(d, ranked[k], e.size()), target);
      const bool separated_before = k == 0 || dot(word_vector(d, ranked[k - 1], e.size()), target) - score > 2 * ScoreError;
      const bool separated_after = k + 1 == ranked.size() || score - dot(word_vector(d, ranked[k + 1], e.size()), target) > 2 * ScoreError;
      if (separated_before && separated_after) CHECK(got[k] == ranked[k]);
    }
  }
  // Deliberately tied dictionary estimates. The spec does not choose a tie
  // order here; require a repeatable permutation, never duplicates or pieces.
  auto tied = subset(e, d, {id(e, "cat"), id(e, "dog"), id(e, "bird"), id(e, "##s")});
  for (std::size_t p = 0; p < tied.tokens.size(); ++p)
    std::copy(target.begin(), target.end(), tied.vectors.begin() + p * e.size());
  const auto a = rv::closest_words(tied, e, target, 3);
  CHECK(a == rv::closest_words(tied, e, target, 3));
  CHECK(a.size() == 3 && std::set<int>(a.begin(), a.end()).size() == 3);
  for (int p : a) {
    require(p >= 0 && std::size_t(p) < tied.tokens.size(), "invalid tied rank");
    CHECK(!piece(e.vocabulary()[tied.tokens[p]]));
  }
  // Put the piece strictly above all ordinary words; it must still be skipped.
  for (std::size_t p = 0; p < tied.tokens.size(); ++p) {
    const float sign = piece(e.vocabulary()[tied.tokens[p]]) ? 1.f : -1.f;
    for (int j = 0; j < e.size(); ++j) tied.vectors[p * e.size() + j] = sign * target[j];
  }
  const auto excluded = rv::closest_words(tied, e, target, 3);
  CHECK(excluded.size() == 3);
  for (int p : excluded) {
    require(p >= 0 && std::size_t(p) < tied.tokens.size(), "invalid piece-exclusion rank");
    CHECK(!piece(e.vocabulary()[tied.tokens[p]]));
  }
}

struct Draft { Tokens text; std::vector<float> vector; double score; };

struct Oracle {
  const rv::Encoder& model;
  const rv::Dictionary& words;
  Vectors& vectors;
  std::vector<float> target;
  bool stay;
  std::vector<Draft> drafts;
  Texts seen;
  bool move_witness = false, swap_witness = false, small_witness = false;
  bool three_witness = false, unchanged_but_entered = false, stopped = false;
  bool third_witness = false;
  bool estimate_differs = false, normalization_witness = false, replacement_witness = false;

  // Normalize n*v + w (or n*v - u + w). A raw dot product is not cosine.
  double estimate(const std::vector<double>& base, int p) const {
    double numerator = 0, squared = 0;
    for (int j = 0; j < model.size(); ++j) {
      const double x = base[j] + words.vectors[std::size_t(p) * model.size() + j];
      numerator += x * target[j];
      squared += x * x;
    }
    return squared == 0 ? 0 : numerator / std::sqrt(squared);
  }

  std::vector<int> shortlist(const std::vector<double>& base, bool small, bool normalize = true) const {
    std::vector<int> order(words.tokens.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> scores(order.size());
    for (int p : order) {
      // Demote pieces before either cutoff, below every cosine similarity.
      if (stay && piece(model.vocabulary()[words.tokens[p]])) scores[p] = std::numeric_limits<double>::lowest();
      else if (normalize) scores[p] = estimate(base, p);
      else for (int j = 0; j < model.size(); ++j)
        scores[p] += (base[j] + words.vectors[std::size_t(p) * model.size() + j]) * target[j];
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    const auto truncate = [&](std::vector<int>& ranked, std::size_t count) {
      if (ranked.size() <= count) return;
      const double gap = scores[ranked[count - 1]] - scores[ranked[count]];
      // Exact ties use vocabulary order. Near ties need a specified arithmetic
      // reduction; keep the real-model fixtures away from such cutoffs.
      if (normalize) require(gap == 0 || gap > 2 * ScoreError, "shortlist fixture has an ambiguous cutoff");
      ranked.resize(count);
    };
    truncate(order, 20);
    if (small) {
      auto common = words.small;
      std::sort(common.begin(), common.end());
      std::stable_sort(common.begin(), common.end(), [&](int a, int b) { return scores[a] > scores[b]; });
      truncate(common, 30);  // Choose thirty BEFORE removing overlap; never refill.
      for (int p : common)
        if (std::find(order.begin(), order.end(), p) == order.end()) order.push_back(p);
    }
    // An undersized dictionary can still have pieces after the cuts.
    if (stay) std::erase_if(order, [&](int p) { return piece(model.vocabulary()[words.tokens[p]]); });
    return order;
  }

  Texts changes(bool moves = true, bool swaps = true, bool small = true, std::size_t draft_limit = 3,
                bool normalize = true, bool subtract_replaced = true) const {
    Texts result;
    const auto offer = [&](Tokens text) {
      if (legal_text(model, text) && !seen.contains(text)) result.insert(std::move(text));
    };
    for (std::size_t draft = 0; draft < drafts.size(); ++draft) {
      if (draft == draft_limit) break;
      const auto& d = drafts[draft];
      const int n = int(d.text.size());
      std::vector<double> base(model.size());
      for (int j = 0; j < model.size(); ++j) base[j] = n * double(d.vector[j]);
      if (n < 24) for (int token : shortlist(base, small, normalize)) for (int p = 0; p <= n; ++p) {
        auto t = d.text;
        t.insert(t.begin() + p, words.tokens[token]);
        offer(std::move(t));
      }
      if (stay) continue;
      for (int p = 0; p < n; ++p) {
        const auto it = std::find(words.tokens.begin(), words.tokens.end(), d.text[p]);
        require(it != words.tokens.end(), "oracle draft contains a token outside the dictionary");
        const auto u = word_vector(words, int(it - words.tokens.begin()), model.size());
        auto replaced = base;
        if (subtract_replaced) for (int j = 0; j < model.size(); ++j) replaced[j] -= u[j];
        for (int token : shortlist(replaced, small, normalize)) {
          auto t = d.text;
          t[p] = words.tokens[token];
          offer(std::move(t));
        }
        if (n > 1) {
          auto t = d.text;
          t.erase(t.begin() + p);
          offer(std::move(t));
        }
        if (moves) for (int q = 0; q < n; ++q) if (q != p) {
          auto t = d.text;
          const int token = t[p];
          t.erase(t.begin() + p);
          t.insert(t.begin() + q, token);
          offer(std::move(t));
        }
        if (swaps) for (int q = p + 1; q < n; ++q) {
          auto t = d.text;
          std::swap(t[p], t[q]);
          offer(std::move(t));
        }
      }
    }
    return result;
  }
};

struct Round {
  std::vector<rv::Test> tests;
  Tokens guess;
  std::vector<float> vector;
  float likeness;
  long long count;
  int generation;
  bool kept, found, over;
};
using Trace = std::vector<Round>;

Round generation(rv::Attempt& a, Oracle& o, int number, int chunk) {
  const bool first = o.drafts.empty();
  const auto old_drafts = o.drafts;
  const auto old_count = a.count();
  const int old_generation = a.generation();
  Texts expected;
  std::vector<int> ranked;
  if (first) ranked = rank_words(o.words, o.model, o.target);
  else {
    expected = o.changes();
    o.move_witness |= expected != o.changes(false);
    o.swap_witness |= expected != o.changes(true, false);
    if (o.words.tokens.size() > 20) o.small_witness |= expected != o.changes(true, true, false);
    o.three_witness |= o.drafts.size() == 3 && expected != o.changes(true, true, true, 1);
    o.third_witness |= o.drafts.size() == 3 && expected != o.changes(true, true, true, 2);
    if (o.words.tokens.size() > 20) {
      o.normalization_witness |= expected != o.changes(true, true, true, 3, false);
      o.replacement_witness |= expected != o.changes(true, true, true, 3, true, false);
    }
  }
  const int planned = a.plan();
  CHECK(planned == (first ? 1 : int(expected.size())));
  CHECK(a.tested().empty());
  CHECK(a.count() == old_count && a.generation() == old_generation);
  CHECK(a.test(0) == 0 && a.tested().empty() && a.count() == old_count);
  require(planned >= 0 && planned <= 20000, "invalid or excessive test plan");
  Texts got;
  int total = 0;
  for (int calls = 0; ; ++calls) {
    require(calls <= planned + 1, "test() did not terminate");
    const std::size_t before = a.tested().size();
    constexpr int varying[] = {1, 17, 2, 127, 3};
    const int requested = chunk > 0 ? chunk : varying[calls % 5];
    const int n = a.test(requested);
    CHECK(n >= 0 && n <= requested);
    require(n >= 0 && int(a.tested().size()) == int(before) + n, "test() count disagrees with its trace");
    total += n;
    CHECK(a.count() == old_count + total);
    require(total <= planned, "test() exceeded plan()");
    for (std::size_t k = before; k < a.tested().size(); ++k) {
      const auto& t = a.tested()[k];
      CHECK(legal_text(o.model, t.text));
      require(legal_text(o.model, t.text), "search emitted an illegal text");
      CHECK(got.insert(t.text).second);
      CHECK(!o.seen.contains(t.text));
      CHECK(std::isfinite(t.likeness) && std::isfinite(t.across) && std::isfinite(t.up));
    }
    if (n == 0) break;
  }
  CHECK(total == planned);
  CHECK(a.test(127) == 0);
  CHECK(a.count() == old_count + total);
  if (first) {
    require(a.tested().size() == 1, "generation 1 must test one word");
    const auto& t = a.tested()[0].text;
    require(t.size() == 1, "generation 1 must contain one token");
    CHECK(!piece(o.model.vocabulary()[t[0]]));
    const auto it = std::find(o.words.tokens.begin(), o.words.tokens.end(), t[0]);
    require(it != o.words.tokens.end(), "initial token not in dictionary");
    const double wanted = dot(word_vector(o.words, ranked.at(number), o.model.size()), o.target);
    CHECK(std::abs(dot(o.vectors.get(t), o.target) - wanted) < ScoreError);
    // Allow an unspecified starting tie, but demand the exact token otherwise.
    const bool tied = std::any_of(ranked.begin(), ranked.end(), [&](int p) {
      return p != ranked.at(number) && std::abs(dot(word_vector(o.words, p, o.model.size()), o.target) - wanted) <= 2 * ScoreError;
    });
    if (!tied) CHECK(t == Tokens{o.words.tokens[ranked.at(number)]});
  } else CHECK(got == expected);

  o.vectors.prepare(got);
  std::vector<Draft> candidates = old_drafts;
  bool any_found = false;
  for (const auto& t : a.tested()) {
    const auto& v = o.vectors.get(t.text);
    const double score = dot(v, o.target);
    CHECK(std::abs(double(t.likeness) - score) < ScoreError);
    any_found |= found(v, o.target);
    candidates.push_back({t.text, v, score});
    o.seen.insert(t.text);
  }
  // The non-finding fixtures exercise complete plans, without depending on
  // whether an implementation announces a find during test() or settle().
  require(!any_found, "ordinary oracle fixture unexpectedly found its target");
  std::stable_sort(candidates.begin(), candidates.end(), [](const Draft& x, const Draft& y) { return x.score > y.score; });
  const std::size_t keep = std::min(candidates.size(), std::size_t(o.stay ? 1 : 3));
  require(keep != 0, "no draft after generation");
  // Distinct scores near a decision boundary need a specified float reduction
  // order. Exact ties (including the dedicated tie fixture) are intentional.
  for (std::size_t k : {std::size_t(1), keep}) if (k < candidates.size()) {
    const double gap = candidates[k - 1].score - candidates[k].score;
    require(gap == 0 || gap > 2 * ScoreError, "fixture has an ambiguous draft score boundary");
  }
  candidates.resize(keep);
  const bool entered = std::any_of(candidates.begin(), candidates.end(), [&](const Draft& d) {
    return std::none_of(old_drafts.begin(), old_drafts.end(), [&](const Draft& old) { return old.text == d.text; });
  });
  const bool kept = a.settle();
  CHECK(kept == entered);
  CHECK(a.guess() == candidates.front().text);
  CHECK(a.vector() == candidates.front().vector);
  CHECK(std::abs(double(a.likeness()) - candidates.front().score) < ScoreError);
  CHECK(!a.found());
  CHECK(a.over() == !entered);
  if (planned != 0) CHECK(a.generation() == old_generation + 1);
  if (!old_drafts.empty()) {
    o.unchanged_but_entered |= entered && candidates.front().text == old_drafts.front().text;
    if (o.stay) CHECK(subsequence(old_drafts.front().text, a.guess()));
    if (!got.empty()) {
      std::vector<double> base(o.model.size());
      const auto& d = old_drafts.front();
      for (int j = 0; j < o.model.size(); ++j) base[j] = double(d.text.size()) * d.vector[j];
      for (std::size_t p = 0; p < o.words.tokens.size(); ++p) {
        auto t = d.text;
        t.push_back(o.words.tokens[p]);
        if (got.contains(t)) o.estimate_differs |= std::abs(o.estimate(base, int(p)) - dot(o.vectors.get(t), o.target)) > .001;
      }
    }
  }
  o.drafts = std::move(candidates);
  o.stopped |= !entered;
  return {a.tested(), a.guess(), a.vector(), a.likeness(), a.count(), a.generation(), kept, a.found(), a.over()};
}

void stopped_rules(rv::Attempt& a) {
  const auto count = a.count();
  const auto guess = a.guess();
  const auto vector = a.vector();
  const int generation = a.generation();
  const bool found = a.found();
  CHECK(a.over());
  CHECK(a.plan() == 0);
  CHECK(a.test(1) == 0 && a.test(127) == 0);
  CHECK(a.count() == count);
  CHECK(a.guess() == guess && a.vector() == vector);
  CHECK(a.generation() == generation && a.found() == found && a.over());
}

Trace run(const rv::Encoder& e, const rv::Dictionary& d, Vectors& v, const std::vector<float>& target,
          int number, bool stay, unsigned seed, int chunk, int rounds, Oracle* evidence = nullptr) {
  rv::Attempt a(e, d, target, number, stay, seed);
  CHECK(a.generation() == 0 && a.count() == 0 && !a.found() && !a.over());
  Oracle o{e, d, v, target, stay, {}, {}};
  Trace trace;
  for (int k = 0; k < rounds && !a.over(); ++k) trace.push_back(generation(a, o, number, chunk));
  if (a.over()) stopped_rules(a);
  if (evidence) {
    evidence->move_witness = o.move_witness;
    evidence->swap_witness = o.swap_witness;
    evidence->small_witness = o.small_witness;
    evidence->three_witness = o.three_witness;
    evidence->third_witness = o.third_witness;
    evidence->unchanged_but_entered = o.unchanged_but_entered;
    evidence->stopped = o.stopped;
    evidence->estimate_differs = o.estimate_differs;
    evidence->normalization_witness = o.normalization_witness;
    evidence->replacement_witness = o.replacement_witness;
  }
  return trace;
}

bool same_float(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }
void same_trace(const Trace& a, const Trace& b, bool axes = true) {
  CHECK(a.size() == b.size());
  for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
    const auto& x = a[k];
    const auto& y = b[k];
    CHECK(x.guess == y.guess && x.count == y.count && x.generation == y.generation);
    CHECK(x.kept == y.kept && x.found == y.found && x.over == y.over);
    CHECK(same_float(x.likeness, y.likeness));
    CHECK(x.vector.size() == y.vector.size());
    for (std::size_t i = 0; i < std::min(x.vector.size(), y.vector.size()); ++i) CHECK(same_float(x.vector[i], y.vector[i]));
    CHECK(x.tests.size() == y.tests.size());
    for (std::size_t i = 0; i < std::min(x.tests.size(), y.tests.size()); ++i) {
      CHECK(x.tests[i].text == y.tests[i].text);
      CHECK(same_float(x.tests[i].likeness, y.tests[i].likeness));
      if (axes) CHECK(same_float(x.tests[i].across, y.tests[i].across) && same_float(x.tests[i].up, y.tests[i].up));
    }
  }
}

// Workers only collect traces: CHECK's counters and the oracle cache are not
// thread safe. Compare on the calling thread after both workers have joined.
Trace observe(const rv::Encoder& e, const rv::Dictionary& d, const std::vector<float>& target,
              int number, int chunk, int rounds) {
  rv::Attempt a(e, d, target, number, false, 19);
  Trace trace;
  for (int k = 0; k < rounds && !a.over(); ++k) {
    const int planned = a.plan();
    require(planned >= 0 && planned < 20000, "invalid worker plan");
    int done = 0;
    for (int calls = 0; ; ++calls) {
      require(calls <= planned + 1, "worker test() did not terminate");
      const int n = a.test(chunk);
      require(n >= 0 && n <= chunk, "invalid worker test count");
      done += n;
      require(done <= planned, "worker exceeded plan");
      if (n == 0) break;
    }
    require(done == planned, "worker did not finish plan");
    const bool kept = a.settle();
    trace.push_back({a.tested(), a.guess(), a.vector(), a.likeness(), a.count(), a.generation(), kept, a.found(), a.over()});
  }
  return trace;
}

void view_rules(const std::vector<float>& target) {
  for (unsigned seed : {0u, 19u, std::numeric_limits<unsigned>::max()}) {
    const rv::View a(target, seed), b(target, seed);
    CHECK(a.across.size() == target.size() && a.up.size() == target.size());
    CHECK(std::abs(dot(a.across, target)) < 2e-5 && std::abs(dot(a.up, target)) < 2e-5);
    CHECK(std::abs(dot(a.across, a.up)) < 2e-5);
    CHECK(std::abs(dot(a.across, a.across) - 1) < 2e-5 && std::abs(dot(a.up, a.up) - 1) < 2e-5);
    CHECK(a.across == b.across && a.up == b.up);
  }
}

std::vector<float> perturbed(std::vector<float> target) {
  target[0] += .01f;
  const double length = std::sqrt(dot(target, target));
  for (float& x : target) x = float(x / length);
  return target;
}

void shortlist_rules(const rv::Encoder& e, const rv::Dictionary& all, Vectors& v) {
  // Controlled dictionary estimates isolate both cutoffs and exact ties. The
  // start entry stays authentic; all tested texts still use the real encoder.
  // Dictionary construction itself is checked against every real singleton.
  const int cat = id(e, "cat");
  const auto anchor = v.get(Tokens{cat});
  const auto target = perturbed(anchor);
  Tokens ids{cat};
  for (int p : all.small) ids.push_back(all.tokens[p]);
  for (auto it = all.tokens.rbegin(); ids.size() < 131 && it != all.tokens.rend(); ++it)
    if (letters(e.vocabulary()[*it]) && std::find(ids.begin(), ids.end(), *it) == ids.end()) ids.push_back(*it);
  const auto plain = subset(e, all, ids);
  require(plain.small.size() == 105 && plain.tokens.size() == 131, "shortlist fixture has wrong size");
  auto tangent = v.get(Tokens{id(e, "dog")});
  const double projection = dot(tangent, anchor) / dot(anchor, anchor);
  for (int j = 0; j < e.size(); ++j) tangent[j] -= float(projection * anchor[j]);
  const double norm = std::sqrt(dot(tangent, tangent));
  for (float& x : tangent) x = float(x / norm);
  const auto direction = [&](double angle) {
    auto result = anchor;
    for (int j = 0; j < e.size(); ++j) result[j] = float(std::cos(angle) * anchor[j] + std::sin(angle) * tangent[j]);
    const double length = std::sqrt(dot(result, result));
    for (float& x : result) x = float(x / length);
    return result;
  };
  const auto near = direction(.4), middle = direction(.8), far = direction(1.2);
  for (bool overlap : {true, false}) {
    auto d = plain;
    for (std::size_t p = 0; p < d.tokens.size(); ++p) {
      if (d.tokens[p] == cat) continue;
      const auto it = std::find(d.small.begin(), d.small.end(), int(p));
      const bool small = it != d.small.end();
      const auto& vector = overlap ? middle : !small ? near : it - d.small.begin() >= 65 ? middle : far;
      std::copy(vector.begin(), vector.end(), d.vectors.begin() + p * e.size());
    }
    // Membership order is not the tie breaker: vocabulary order is.
    std::reverse(d.small.begin(), d.small.end());
    rv::Attempt a(e, d, target, 0, false, 37);
    Oracle o{e, d, v, target, false, {}, {}};
    generation(a, o, 0, 5);
    require(a.guess() == Tokens{cat}, "controlled shortlist fixture must start at cat");
    const std::vector<double> base(anchor.begin(), anchor.end());
    const auto chosen = o.shortlist(base, true);
    CHECK(chosen.size() == std::size_t(overlap ? 31 : 50));
    std::set<int> chosen_set(chosen.begin(), chosen.end());
    CHECK(chosen.size() == chosen_set.size());
    if (overlap) {
      for (int j = 0; j < 105; ++j) CHECK(chosen_set.contains(plain.small[j]) == (j < 30));
    } else {
      for (int j = 0; j < 105; ++j) CHECK(chosen_set.contains(plain.small[j]) == (j >= 65 && j < 95));
    }
    generation(a, o, 0, 7);  // Exact candidate set catches refill, 40, and all 105.
  }
}

void stay_piece_rules(const rv::Encoder& e, const rv::Dictionary& all, Vectors& v) {
  const auto split_word = e.tokenize("electroencephalography");
  require(split_word.size() > 1, "words-stay fixture needs a split word");
  const int stem = split_word[0], suffix = split_word[1];
  require(!piece(e.vocabulary()[stem]) && piece(e.vocabulary()[suffix]) && legal_text(e, Tokens{stem, suffix}),
          "words-stay fixture needs a legal piece addition");
  const auto anchor = v.get(Tokens{stem}), other = v.get(Tokens{id(e, "dog")});
  const auto target = perturbed(anchor);
  const std::vector<double> base(anchor.begin(), anchor.end());
  // With one ordinary token the demoted piece survives the cut and must be
  // dropped. With 21, cutting before demotion would lose an ordinary token.
  for (int ordinary : {1, 21}) {
    Tokens ids{stem, suffix};
    for (int p = int(all.tokens.size()) - 1; p >= 0 && int(ids.size()) < ordinary + 1; --p) {
      if (letters(e.vocabulary()[all.tokens[p]]) &&
          std::find(all.small.begin(), all.small.end(), p) == all.small.end() &&
          std::find(ids.begin(), ids.end(), all.tokens[p]) == ids.end()) ids.push_back(all.tokens[p]);
    }
    auto d = subset(e, all, ids);
    require(int(d.tokens.size()) == ordinary + 1 && d.small.empty(), "invalid words-stay dictionary fixture");
    // Give the legal suffix a top estimate; keep the starting vector genuine.
    for (std::size_t p = 0; p < d.tokens.size(); ++p) {
      const auto& vector = d.tokens[p] == stem || d.tokens[p] == suffix ? anchor : other;
      std::copy(vector.begin(), vector.end(), d.vectors.begin() + p * e.size());
    }
    rv::Attempt a(e, d, target, 0, true, 37);
    Oracle o{e, d, v, target, true, {}, {}};
    generation(a, o, 0, 5);
    require(a.guess() == Tokens{stem}, "words-stay fixture must start at its stem");
    const auto chosen = o.shortlist(base, true);
    CHECK(int(chosen.size()) == std::min(20, ordinary));
    for (int p : chosen) CHECK(!piece(e.vocabulary()[d.tokens[p]]));
    auto unrestricted = o;
    unrestricted.stay = false;
    auto cut_first = unrestricted.shortlist(base, true);
    require(std::any_of(cut_first.begin(), cut_first.end(), [&](int p) { return d.tokens[p] == suffix; }),
            "piece must rank inside the unrestricted shortlist");
    std::erase_if(cut_first, [&](int p) { return piece(e.vocabulary()[d.tokens[p]]); });
    if (ordinary > 20) CHECK(cut_first.size() + 1 == chosen.size());
    generation(a, o, 0, 7);  // Check the exact additions through Attempt.
    for (const auto& test : a.tested())
      for (int token : test.text) CHECK(!piece(e.vocabulary()[token]));
  }
}

void start_rules(const rv::Encoder& e, const rv::Dictionary& d, Vectors& v, const std::vector<float>& target) {
  Texts starts;
  // Keep all ten alive at once: each must do its own test, with its own count.
  std::vector<std::unique_ptr<rv::Attempt>> attempts;
  for (int i = 0; i < 10; ++i) attempts.push_back(std::make_unique<rv::Attempt>(e, d, target, i, false, 91));
  for (int i = 9; i >= 0; --i) {
    Oracle o{e, d, v, target, false, {}, {}};
    const auto r = generation(*attempts[i], o, i, i + 1);
    CHECK(starts.insert(r.guess).second);
    CHECK(r.count == 1 && r.generation == 1);
    const auto alone = run(e, d, v, target, i, false, 91, 1, 1);
    same_trace(Trace{r}, alone);
  }
}

void find_rules(const rv::Encoder& e, const rv::Dictionary& all, Vectors& v) {
  const auto d = subset(e, all, {id(e, "cat")});
  const auto base = v.get(Tokens{d.tokens[0]});
  const auto p = std::size_t(std::min_element(base.begin(), base.end(), [](float a, float b) {
    return std::abs(a) < std::abs(b);
  }) - base.begin());
  // Both sides of the strict component threshold, including adjacent floats.
  float below = float(double(base[p]) + .000001);
  while (double(below) - base[p] >= .000001) below = std::nextafter(below, -std::numeric_limits<float>::infinity());
  const float above = std::nextafter(below, std::numeric_limits<float>::infinity());
  require(double(below) - base[p] < .000001 && double(above) - base[p] >= .000001, "threshold fixture invalid");
  for (float delta : {0.f, .0000005f, .0000015f, .01f}) {
    auto target = base;
    target[p] += delta;
    // Such tiny perturbations of the smallest coordinate preserve unit length
    // to the encoder's float precision; a cosine-only found test is insufficient.
    if (delta == .01f) target = perturbed(base);
    rv::Attempt a(e, d, target, 0, false, 1);
    CHECK(a.plan() == 1);
    CHECK(a.test(8) == 1 && a.test(8) == 0);
    CHECK(a.settle());
    CHECK(a.guess() == Tokens{d.tokens[0]});
    CHECK(a.vector() == base);
    CHECK(a.found() == found(base, target));
    CHECK(a.over() == a.found());
    if (a.found()) stopped_rules(a);
  }
  for (float value : {below, above}) {
    auto target = base;
    target[p] = value;
    rv::Attempt a(e, d, target, 0, true, 17);
    CHECK(a.plan() == 1 && a.test(1) == 1 && a.test(1) == 0);
    CHECK(a.settle());
    CHECK(a.found() == found(base, target));
    CHECK(a.count() == 1);
  }
  // The violating coordinate must not have to be the first one.
  for (int p2 = 0; p2 < e.size(); ++p2) for (float delta : {-.000008f, .000008f}) {
    auto target = base;
    target[p2] += delta;
    const double norm = std::sqrt(dot(target, target));
    for (float& x : target) x = float(x / norm);
    require(!found(base, target), "component fixture became a vector match");
    rv::Attempt a(e, d, target, 0, false, 3);
    CHECK(a.plan() == 1 && a.test(2) == 1 && a.test(2) == 0);
    CHECK(a.settle());
    CHECK(!a.found());
  }

  // A find in generation 2 must stop the attempt too. Its target is a legal
  // two-token development fixture, never one of the held-out phrases.
  const Tokens pair{d.tokens[0], d.tokens[0]};
  for (int chunk : {1, 7, 127}) {
    rv::Attempt a(e, d, v.get(pair), 0, true, 3);
    CHECK(a.plan() == 1 && a.test(chunk) == 1 && a.test(chunk) == 0);
    CHECK(a.settle() && !a.found());
    CHECK(a.plan() == 1 && a.test(chunk) == 1 && a.test(chunk) == 0);
    CHECK(a.tested().size() == 1 && a.tested()[0].text == pair);
    CHECK(a.settle() && a.found() && a.over());
    CHECK(a.guess() == pair && a.vector() == v.get(pair) && a.count() == 2);
    stopped_rules(a);
  }

  // Finding one text among several planned tests must also be independent of
  // chunk size. Allow either finding during test() or announcing it at settle().
  const auto two = subset(e, all, {id(e, "cat"), id(e, "dog")});
  const Tokens wanted{id(e, "cat"), id(e, "dog")};
  const auto target = v.get(wanted);
  const auto finding = [&](int chunk) {
    rv::Attempt a(e, two, target, 0, false, 31);
    Trace trace;
    Texts seen;
    for (int round = 0; round < 2 && !a.over(); ++round) {
      const int planned = a.plan();
      require(planned > 0 && planned < 16, "invalid finding fixture plan");
      if (round == 1) CHECK(planned > 1);
      int total = 0;
      for (int calls = 0; ; ++calls) {
        require(calls <= planned + 1, "finding test() did not terminate");
        const int n = a.test(chunk);
        require(n >= 0 && n <= chunk, "invalid finding test count");
        total += n;
        require(total <= planned, "finding test() exceeded plan");
        if (n == 0) break;
      }
      CHECK(int(a.tested().size()) == total);
      bool matched = false;
      for (const auto& test : a.tested()) {
        require(legal_text(e, test.text), "illegal text in finding trace");
        CHECK(seen.insert(test.text).second);
        const auto& vector = v.get(test.text);
        CHECK(std::abs(double(test.likeness) - dot(vector, target)) < ScoreError);
        matched |= found(vector, target);
      }
      const bool kept = a.settle();
      CHECK(a.found() == matched);
      CHECK(a.count() == static_cast<long long>(seen.size()));
      CHECK(total == planned || a.found());
      trace.push_back({a.tested(), a.guess(), a.vector(), a.likeness(), a.count(), a.generation(), kept, a.found(), a.over()});
    }
    CHECK(a.found() && a.over());
    CHECK(a.guess() == wanted && a.vector() == target);
    stopped_rules(a);
    return trace;
  };
  const auto baseline = finding(1);
  for (int chunk : {2, 7, std::numeric_limits<int>::max()}) same_trace(baseline, finding(chunk));
}

// A unit coordinate target makes equal embedding coordinates EXACT score
// ties, independent of summation order. Find a small real-model witness whose
// doubled/two-word texts are worse, so the old singleton must win the tie.
void tie_rules(const rv::Encoder& e, const rv::Dictionary& all, Vectors& v) {
  int tried = 0;
  for (int axis = 0; axis < e.size(); ++axis) {
    std::map<float, int> earlier;
    for (std::size_t p = 0; p < all.tokens.size(); ++p) {
      if (!letters(e.vocabulary()[all.tokens[p]])) continue;
      const float value = all.vectors[p * e.size() + axis];
      const auto [it, inserted] = earlier.emplace(value, int(p));
      if (inserted) continue;
      const int a = all.tokens[it->second], b = all.tokens[p];
      const Texts pairs{Tokens{a, a}, Tokens{a, b}, Tokens{b, a}, Tokens{b, b}};
      v.prepare(pairs);
      ++tried;
      for (int sign : {1, -1}) {
        const double score = sign * double(value);
        const bool all_worse = std::all_of(pairs.begin(), pairs.end(), [&](const Tokens& t) {
          return sign * double(v.get(t)[axis]) < score - .0001;
        });
        if (!all_worse) continue;
        const auto d = subset(e, all, {a, b});
        std::vector<float> target(e.size(), 0);
        target[axis] = float(sign);
        Texts initial;
        for (int number : {0, 1}) {
          const auto trace = run(e, d, v, target, number, false, 11, 3, 2);
          require(trace.size() == 2, "tie fixture stopped too soon");
          CHECK(initial.insert(trace.front().guess).second);
          CHECK(trace[0].guess == trace[1].guess);
          CHECK(same_float(trace[0].likeness, trace[1].likeness));
          CHECK(trace[1].kept && !trace[1].over);  // new beam members, unchanged best
        }
        return;
      }
      require(tried < 96, "could not find a bounded real-model tie fixture");
    }
  }
  require(false, "tiny dictionary has no suitable exact tie");
}

std::vector<std::string> split(const std::string& text) {
  std::istringstream in(text);
  std::vector<std::string> words;
  for (std::string word; in >> word;) words.push_back(word);
  return words;
}
int lcs(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  std::vector<std::vector<int>> length(a.size() + 1, std::vector<int>(b.size() + 1));
  for (std::size_t i = 1; i <= a.size(); ++i) for (std::size_t j = 1; j <= b.size(); ++j)
    length[i][j] = a[i - 1] == b[j - 1] ? length[i - 1][j - 1] + 1 : std::max(length[i - 1][j], length[i][j - 1]);
  return length.back().back();
}
void new_word_rules() {
  std::vector<std::string> texts{""};
  // All sequences of up to three words over a three-word alphabet; duplicates
  // and reordered words exercise LCS, not just membership in a set.
  std::vector<std::string> level{""};
  for (int n = 1; n <= 3; ++n) {
    std::vector<std::string> next;
    for (const auto& prefix : level) for (const char* word : {"a", "b", "c"})
      next.push_back(prefix.empty() ? word : prefix + " " + word);
    texts.insert(texts.end(), next.begin(), next.end());
    level = std::move(next);
  }
  texts.insert(texts.end(), {"hi, all", "hi all", "electroencephalography helps", "it's 7", "7 it's"});
  for (const auto& before : texts) for (const auto& now : texts) {
    const auto a = split(before), b = split(now);
    const auto flags = rv::new_words(before, now);
    CHECK(flags.size() == b.size());
    require(flags.size() == b.size(), "new_words has wrong mask length");
    std::size_t p = 0;
    int kept = 0;
    for (std::size_t j = 0; j < b.size(); ++j) if (!flags[j]) {
      while (p < a.size() && a[p] != b[j]) ++p;
      CHECK(p < a.size());
      if (p < a.size()) ++p;
      ++kept;
    }
    CHECK(kept == lcs(a, b));  // Accept either optimal alignment on LCS ties.
    CHECK(flags == rv::new_words(before, now));
  }
}

void search_rules(const rv::Encoder& e, const rv::Dictionary& d, Vectors& v) {
  // These development fixtures are intentionally independent of phrases.txt.
  const auto target = perturbed(v.get(e.tokenize("red fox follows blue bird")));
  view_rules(target);
  std::vector<float> axis(e.size(), 0);
  axis.front() = 1;
  view_rules(axis);
  closest_rules(e, d, target);
  start_rules(e, d, v, target);
  Oracle large{e, d, v, target, false, {}, {}};
  run(e, d, v, target, 0, false, 13, 127, 3, &large);
  CHECK(large.small_witness && large.estimate_differs && large.normalization_witness && large.replacement_witness);

  auto ids = e.tokenize("red fox follows blue bird");
  ids.push_back(id(e, "."));
  ids.push_back(id(e, "##s"));
  const auto small = subset(e, d, ids);
  Oracle evidence{e, small, v, target, false, {}, {}};
  const auto baseline = run(e, small, v, target, 0, false, 19, 127, 6, &evidence);
  CHECK(evidence.move_witness && evidence.swap_witness && evidence.three_witness && evidence.third_witness);
  for (int chunk : {1, 7, 32, std::numeric_limits<int>::max(), -1})
    same_trace(baseline, run(e, small, v, target, 0, false, 19, chunk, 6));
  same_trace(baseline, run(e, small, v, target, 0, false, 99, 23, 6), false);
  const auto stay = run(e, small, v, target, 0, true, 19, 31, 6);
  CHECK(stay.size() >= 3);
  same_trace(stay, run(e, small, v, target, 0, true, 19, 1, 6));

  // Interleave complete generations of two independent attempts sharing the
  // encoder/dictionary; their results must equal isolated runs.
  const auto other_target = perturbed(v.get(e.tokenize("bird follows red fox")));
  rv::Attempt a(e, small, target, 0, false, 19), b(e, small, other_target, 1, false, 19);
  Oracle oa{e, small, v, target, false, {}, {}}, ob{e, small, v, other_target, false, {}, {}};
  Trace ta, tb;
  for (int n = 0; n < 6; ++n) {
    if (!b.over()) tb.push_back(generation(b, ob, 1, 11));
    if (!a.over()) ta.push_back(generation(a, oa, 0, 5));
  }
  same_trace(baseline, ta);
  const auto other = run(e, small, v, other_target, 1, false, 19, 127, 6);
  same_trace(other, tb);
  auto worker_a = std::async(std::launch::async, [&] { return observe(e, small, target, 0, 1, 6); });
  auto worker_b = std::async(std::launch::async, [&] { return observe(e, small, other_target, 1, 23, 6); });
  same_trace(baseline, worker_a.get());
  same_trace(other, worker_b.get());

  const auto one = subset(e, d, {id(e, "cat")});
  const auto near_cat = perturbed(v.get(Tokens{id(e, "cat")}));
  Oracle stop{e, one, v, near_cat, false, {}, {}};
  run(e, one, v, near_cat, 0, false, 5, 8, 10, &stop);
  CHECK(stop.unchanged_but_entered && stop.stopped);
  Oracle stop_stay{e, one, v, near_cat, true, {}, {}};
  run(e, one, v, near_cat, 0, true, 5, 8, 4, &stop_stay);
  CHECK(stop_stay.stopped);

  // Reach the actual 24-token cap through the public API. Deduplicating all
  // insertion positions here is essential: every candidate is repeated cats.
  const auto cap_target = perturbed(v.get(Tokens(24, id(e, "cat"))));
  const auto cap = run(e, one, v, cap_target, 0, true, 5, 7, 26);
  require(!cap.empty(), "empty cap trace");
  CHECK(cap.back().guess == Tokens(24, id(e, "cat")));
  CHECK(cap.back().count == 24 && cap.back().over && !cap.back().found);
  CHECK(cap.back().tests.empty());

  const auto pieces = subset(e, d, e.tokenize("electroencephalography"));
  const auto piece_trace = run(e, pieces, v, perturbed(v.get(e.tokenize("electroencephalography"))), 0, false, 7, 9, 4);
  CHECK(std::any_of(piece_trace.begin(), piece_trace.end(), [&](const Round& round) {
    return std::any_of(round.tests.begin(), round.tests.end(), [&](const rv::Test& test) {
      return std::any_of(test.text.begin(), test.text.end(), [&](int t) { return piece(e.vocabulary()[t]); });
    });
  }));
}
}  // namespace

int main() {
  static_assert(std::is_constructible_v<rv::Attempt, const rv::Encoder&, const rv::Dictionary&, std::vector<float>, int, bool, unsigned>);
  static_assert(!std::is_constructible_v<rv::Attempt, const rv::Encoder&, const rv::Dictionary&, std::string, int, bool, unsigned>);
  try {
    const std::string bytes = read_file("models/tiny.rvm");
    const rv::Encoder e(bytes.data(), bytes.size());
    Vectors vectors{e, {}};
    const auto dictionary = reference_dictionary(e, vectors);
    dictionary_rules(e, dictionary);
    legality_rules(e);
    new_word_rules();
    shortlist_rules(e, dictionary, vectors);
    stay_piece_rules(e, dictionary, vectors);
    find_rules(e, dictionary, vectors);
    tie_rules(e, dictionary, vectors);
    search_rules(e, dictionary, vectors);
  } catch (const std::exception& error) {
    std::printf("test_search_rules: %s\n", error.what());
    CHECK(false);
  }
  DONE("test_search_rules");
}
