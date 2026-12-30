#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>

#include "simd.hpp"

namespace rv {
namespace {

constexpr int Batch = 32;
constexpr float Never = -2;  // below every cosine similarity

bool only(std::string_view s, bool letters, bool digits) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [&](char c) { return (letters && c >= 'a' && c <= 'z') || (digits && c >= '0' && c <= '9'); });
}
bool piece(const std::string& w) { return w.size() > 2 && w.starts_with("##"); }

float dot(const float* a, const float* b, int n) {
  f4 s = all(0);
  for (int i = 0; i < n; i += 4) s += load(a + i) * load(b + i);
  return sum(s);
}

// Places of the `count` highest values, best first. Equal values keep their order.
std::vector<int> highest(const std::vector<float>& values, int count) {
  std::vector<int> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  count = std::min<int>(count, int(order.size()));
  std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int a, int b) { return values[a] != values[b] ? values[a] > values[b] : a < b; });
  order.resize(count);
  return order;
}

}  // namespace

Dictionary list_words(const Encoder& model) {
  Dictionary d;
  const auto& all_words = model.vocabulary();
  int letters = 0;
  for (int id = 999; id < int(all_words.size()); ++id) {
    const std::string& w = all_words[id];
    const bool word = only(w, true, false), mark = w.size() == 1 && std::ispunct((unsigned char)w[0]);
    if (!word && !mark && !only(w, false, true) && !(piece(w) && only(std::string_view(w).substr(2), true, true))) continue;
    if ((word && ++letters <= SmallWords) || (mark && std::strchr(".,?!'", w[0]))) d.small.push_back(int(d.tokens.size()));
    d.tokens.push_back(id);
  }
  return d;
}

void read_words(const Encoder& model, Dictionary& words, int from, int to) {
  words.vectors.resize(words.tokens.size() * model.size());
  model.embed(&words.tokens[from], to - from, 1, &words.vectors[std::size_t(from) * model.size()]);
}

Dictionary make_dictionary(const Encoder& model) {
  Dictionary d = list_words(model);
  read_words(model, d, 0, int(d.tokens.size()));
  return d;
}

bool legal(const Encoder& model, const Tokens& text) {
  if (text.empty() || int(text.size()) > MostTokens) return false;
  return model.tokenize(model.text(text)) == text;
}

std::vector<int> closest_words(const Dictionary& words, const Encoder& model, std::span<const float> target, int count) {
  std::vector<float> likeness(words.tokens.size());
  for (std::size_t i = 0; i < likeness.size(); ++i)
    likeness[i] = piece(model.vocabulary()[words.tokens[i]]) ? -2.f : dot(&words.vectors[i * model.size()], target.data(), model.size());
  return highest(likeness, count);
}

View::View(std::span<const float> target, unsigned seed) {
  std::mt19937 luck(seed);
  const int d = int(target.size());
  for (std::vector<float>* axis : {&across, &up}) {
    axis->resize(d);
    float* a = axis->data();
    for (int i = 0; i < d; ++i) a[i] = float(luck() % 20001) / 10000.f - 1.f;
    const auto turn_away_from = [&](const float* o) { const float s = dot(a, o, d); for (int i = 0; i < d; ++i) a[i] -= s * o[i]; };
    for (int round = 0; round < 2; ++round) {
      turn_away_from(target.data());
      if (axis == &up) turn_away_from(across.data());
    }
    const float length = std::sqrt(dot(a, a, d));
    for (int i = 0; i < d; ++i) a[i] /= length;
  }
}

Attempt::Attempt(const Encoder& model, const Dictionary& words, std::vector<float> target, int number, bool words_stay, unsigned seed)
    : model_(model), words_(words), target_(std::move(target)), view_(target_, seed), number_(number), stay_(words_stay) {}

std::vector<int> Attempt::shortlist(const std::vector<float>& base) const {
  const int d = model_.size();
  const float with_target = dot(base.data(), target_.data(), d), own = dot(base.data(), base.data(), d);
  std::vector<float> estimate(words_.tokens.size());
  for (std::size_t i = 0; i < estimate.size(); ++i) {
    const float* w = &words_.vectors[i * d];
    f4 st = all(0), sb = all(0);
    for (int j = 0; j < d; j += 4) { const f4 x = load(w + j); st += x * load(&target_[j]), sb += x * load(&base[j]); }
    estimate[i] = (with_target + sum(st)) / std::sqrt(own + 2 * sum(sb) + 1);  // dictionary vectors have length 1
    if (stay_ && piece(model_.vocabulary()[words_.tokens[i]])) estimate[i] = Never;  // a piece would change a word that is written
  }
  std::vector<int> best = highest(estimate, Shortlist);
  std::vector<int> small = words_.small;
  const auto better = [&](int a, int b) { return estimate[a] != estimate[b] ? estimate[a] > estimate[b] : a < b; };
  std::sort(small.begin(), small.end(), better);
  small.resize(std::min<std::size_t>(small.size(), SmallTried));
  const std::vector<int> first = best;
  std::copy_if(small.begin(), small.end(), std::back_inserter(best), [&](int s) { return std::find(first.begin(), first.end(), s) == first.end(); });
  std::erase_if(best, [&](int w) { return estimate[w] == Never; });
  return best;
}

void Attempt::add_changes(const Draft& draft) {
  const int n = int(draft.text.size()), d = model_.size();
  const auto propose = [&](Tokens t) {
    if (t.size() > MostTokens || t.empty()) return;
    if (seen_.contains(t) || !legal(model_, t)) return;
    seen_.insert(t);
    plan_[t.size()].push_back(std::move(t));
  };
  std::vector<float> whole(d);
  for (int i = 0; i < d; ++i) whole[i] = float(n) * draft.vector[i];
  if (n < MostTokens)
    for (int w : shortlist(whole))
      for (int p = 0; p <= n; ++p) { Tokens t = draft.text; t.insert(t.begin() + p, words_.tokens[w]); propose(std::move(t)); }
  if (stay_) return;
  for (int p = 0; p < n; ++p) {
    const auto place = std::lower_bound(words_.tokens.begin(), words_.tokens.end(), draft.text[p]) - words_.tokens.begin();
    std::vector<float> rest(d);
    for (int i = 0; i < d; ++i) rest[i] = whole[i] - words_.vectors[std::size_t(place) * d + i];
    for (int w : shortlist(rest)) { Tokens t = draft.text; t[p] = words_.tokens[w]; propose(std::move(t)); }
    Tokens without = draft.text;
    without.erase(without.begin() + p);
    propose(without);
    for (int to = 0; to < n; ++to) if (to != p) { Tokens t = without; t.insert(t.begin() + to, draft.text[p]); propose(std::move(t)); }
    for (int other = p + 1; other < n; ++other) { Tokens t = draft.text; std::swap(t[p], t[other]); propose(std::move(t)); }
  }
}

int Attempt::plan() {
  for (auto& p : plan_) p.clear();
  std::fill(std::begin(done_), std::end(done_), 0);
  tests_.clear(), fresh_.clear(), order_.clear(), next_ = 0;
  if (over_) return 0;
  if (generation_ == 0) {
    const auto start = closest_words(words_, model_, target_, number_ + 1);
    const Tokens first{words_.tokens[start.back()]};
    seen_.insert(first), plan_[1].push_back(first);
  } else {
    for (const Draft& d : drafts_) add_changes(d);
  }
  // Batches of one length each, mixed in proportion, so that every kind of change appears early.
  std::size_t total = 0, batches = 0;
  for (const auto& p : plan_) total += p.size(), batches = std::max(batches, (p.size() + Batch - 1) / Batch);
  std::vector<std::pair<double, int>> turns;
  for (int n = 1; n <= MostTokens; ++n) {
    const std::size_t count = (plan_[n].size() + Batch - 1) / Batch;
    for (std::size_t i = 0; i < count; ++i) turns.push_back({(double(i) + .5) / double(count), n});
  }
  std::sort(turns.begin(), turns.end());
  for (const auto& t : turns) order_.push_back(t.second);
  return int(total);
}

int Attempt::test(int most) {
  const int d = model_.size();
  int ran = 0;
  std::vector<int> ids;
  std::vector<float> out(std::size_t(Batch) * d);
  while (next_ < order_.size() && ran < most) {
    const int n = order_[next_];
    const std::size_t from = done_[n], end_of_batch = std::min((from / Batch + 1) * Batch, plan_[n].size());
    const int count = int(std::min<std::size_t>(end_of_batch - from, std::size_t(most - ran)));
    ids.clear();
    for (int i = 0; i < count; ++i) ids.insert(ids.end(), plan_[n][from + i].begin(), plan_[n][from + i].end());
    model_.embed(ids.data(), count, n, out.data());
    for (int i = 0; i < count; ++i) {
      const float* v = &out[std::size_t(i) * d];
      const float likeness = dot(v, target_.data(), d);
      tests_.push_back({plan_[n][from + i], likeness, dot(v, view_.across.data(), d), dot(v, view_.up.data(), d)});
      // Only the best few can become drafts, so only their vectors are kept.
      const std::size_t room = stay_ ? 1 : Drafts;
      const auto place = std::find_if(fresh_.begin(), fresh_.end(), [&](const Draft& x) { return likeness > x.likeness; });
      const auto draft = [&] { return Draft{tests_.back().text, likeness, tests_.back().across, tests_.back().up, std::vector<float>(v, v + d)}; };
      if (std::size_t(place - fresh_.begin()) < room) {
        fresh_.insert(place, draft());
        if (fresh_.size() > room) fresh_.pop_back();
      }
      if (!match_ && std::equal(v, v + d, target_.begin(), [](float a, float b) { return std::abs(a - b) < 1e-6f; })) match_ = draft();
    }
    ran += count, done_[n] += count;
    if (done_[n] == end_of_batch) ++next_;
  }
  count_ += ran;
  return ran;
}

bool Attempt::settle() {
  if (over_) return false;
  ++generation_;
  const std::size_t room = stay_ ? 1 : Drafts;
  bool changed = false;
  for (Draft& f : fresh_) {
    const auto place = std::find_if(drafts_.begin(), drafts_.end(), [&](const Draft& x) { return f.likeness > x.likeness; });
    if (std::size_t(place - drafts_.begin()) >= room) continue;
    drafts_.insert(place, std::move(f)), changed = true;
    if (drafts_.size() > room) drafts_.pop_back();
  }
  fresh_.clear();
  if (match_) {  // the match comes first, also when rounding gives another text a higher likeness
    std::erase_if(drafts_, [&](const Draft& x) { return x.text == match_->text; });
    drafts_.insert(drafts_.begin(), *match_);
    if (drafts_.size() > room) drafts_.pop_back();
    found_ = true;
  }
  over_ = found_ || !changed;
  return changed;
}

std::vector<bool> new_words(const std::string& before, const std::string& now) {
  const auto split = [](const std::string& s) { std::istringstream in(s); std::vector<std::string> v; for (std::string w; in >> w;) v.push_back(w); return v; };
  const auto a = split(before), b = split(now);
  std::vector<std::vector<int>> common(a.size() + 1, std::vector<int>(b.size() + 1));
  for (std::size_t i = a.size(); i-- > 0;)
    for (std::size_t j = b.size(); j-- > 0;) common[i][j] = a[i] == b[j] ? common[i + 1][j + 1] + 1 : std::max(common[i + 1][j], common[i][j + 1]);
  std::vector<bool> fresh(b.size(), true);
  for (std::size_t i = 0, j = 0; i < a.size() && j < b.size();) {
    if (a[i] == b[j]) fresh[j] = false, ++i, ++j;
    else if (common[i + 1][j] >= common[i][j + 1]) ++i;
    else ++j;
  }
  return fresh;
}

}  // namespace rv
