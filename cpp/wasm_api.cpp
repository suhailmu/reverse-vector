// The functions that the page and its workers call. All logic stays in encoder.cpp, search.cpp and hand.cpp.
#include <emscripten/emscripten.h>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <utility>

#include "hand.hpp"
#include "search.hpp"

namespace {
std::unique_ptr<rv::Encoder> model;
rv::Dictionary words;
std::vector<float> target, numbers;
std::array<std::optional<rv::Attempt>, 10> attempts;
std::string words_out;
const char* say(std::string s) { return (words_out = std::move(s)).c_str(); }
const float* give(std::vector<float> v) { return (numbers = std::move(v)).data(); }
}  // namespace

#define API extern "C" EMSCRIPTEN_KEEPALIVE

API void rv_clear() { for (auto& a : attempts) a.reset(); }  // before a new run, and before the model that they refer to goes away
API void rv_load(const char* data, int size) {
  rv_clear();
  model = std::make_unique<rv::Encoder>(data, size);
  words = rv::list_words(*model);
  words.vectors.resize(words.tokens.size() * model->size());
  target.resize(model->size());
}
API int rv_size() { return model->size(); }
API int rv_words() { return int(words.tokens.size()); }
API void rv_read_words(int from, int to) { rv::read_words(*model, words, from, to); }
API float* rv_word_vectors() { return words.vectors.data(); }

// The phrase side: used by the page only, never by the workers.
API int rv_count_tokens(const char* text) { return int(model->tokenize(text).size()); }
API const char* rv_as_read(const char* text) { return say(model->text(model->tokenize(text))); }
API const float* rv_embed(const char* text) { return give(model->embed(model->tokenize(text))); }

// The search side.
API float* rv_target() { return target.data(); }
API void rv_begin(int number, int stay, unsigned seed) { attempts[number].emplace(*model, words, target, number, stay != 0, seed); }
API int rv_plan(int number) { return attempts[number]->plan(); }
API int rv_test(int number, int most) { return attempts[number]->test(most); }
// Likeness, across and up for each test from number `from` on.
API const float* rv_results(int number, int from) {
  const auto& t = attempts[number]->tested();
  std::vector<float> out;
  for (std::size_t i = from; i < t.size(); ++i) out.insert(out.end(), {t[i].likeness, t[i].across, t[i].up});
  return give(std::move(out));
}
API const char* rv_test_text(int number, int i) { return say(model->text(attempts[number]->tested()[i].text)); }
API int rv_settle(int number) { return attempts[number]->settle(); }
API const char* rv_guess(int number) { return say(model->text(attempts[number]->guess())); }
API float rv_likeness(int number) { return attempts[number]->likeness(); }
API const float* rv_vector(int number) { return attempts[number]->vector().data(); }
API const float* rv_place(int number) { return give({attempts[number]->across(), attempts[number]->up()}); }  // the guess on the two axes
API int rv_found(int number) { return attempts[number]->found(); }
API int rv_over(int number) { return attempts[number]->over(); }

// Every word of the dictionary against the target: likeness, across, up.
API const float* rv_scan(unsigned seed) {
  const rv::View view(target, seed);
  const int d = model->size();
  std::vector<float> out;
  for (std::size_t w = 0; w < words.tokens.size(); ++w)
    for (const std::vector<float>* with : {&std::as_const(target), &view.across, &view.up}) {
      float s = 0;
      for (int i = 0; i < d; ++i) s += words.vectors[w * d + i] * (*with)[i];
      out.push_back(s);
    }
  return give(std::move(out));
}
API int rv_closest(int rank) { return rv::closest_words(words, *model, target, rank + 1).back(); }  // place in the dictionary
API const char* rv_word(int place) { return say(model->vocabulary()[words.tokens[place]]); }

API const char* rv_new_words(const char* before, const char* now) {
  std::string s;
  for (bool b : rv::new_words(before, now)) s += b ? '1' : '0';
  return say(s);
}
// Width, number of paths, then for each path its word, its number of points and x, y pairs.
API const float* rv_write(const char* text, int hand, unsigned seed) {
  const rv::Writing w = rv::write(text, hand, seed);
  std::vector<float> out{w.width, float(w.strokes.size())};
  for (const auto& s : w.strokes) {
    out.insert(out.end(), {float(s.word), float(s.points.size())});
    for (const auto& p : s.points) out.insert(out.end(), {p.x, p.y});
  }
  return give(std::move(out));
}
