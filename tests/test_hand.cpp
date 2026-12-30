// Handwriting: complete, repeatable, readable in size, and in the order of the pen.
#include <algorithm>
#include <cmath>

#include "../cpp/hand.hpp"
#include "check.hpp"

int main() {
  for (int hand = 0; hand < rv::Hands; ++hand) {
    for (char c = 33; c < 127; ++c) CHECK(!rv::write(std::string(1, c), hand, 1).strokes.empty());  // no sign is missing in any hand
    const rv::Writing w = rv::write("the small dog, 1984?", hand, 7319), again = rv::write("the small dog, 1984?", hand, 7319);
    CHECK(w.strokes.size() == again.strokes.size() && w.width == again.width);
    int word = 0;
    float low = 1e9, high = -1e9, left = 1e9, right = -1e9;
    for (std::size_t i = 0; i < w.strokes.size(); ++i) {
      const auto& s = w.strokes[i];
      CHECK(s.points.size() >= 1 && s.word >= word && s.word <= word + 1);  // words are written from left to right, none is skipped
      word = s.word;
      for (const auto& p : s.points) low = std::min(low, p.y), high = std::max(high, p.y), left = std::min(left, p.x), right = std::max(right, p.x);
      for (std::size_t k = 0; k < s.points.size(); ++k) CHECK(s.points[k].x == again.strokes[i].points[k].x);
    }
    CHECK(word == 3);
    CHECK(low < -120 && low > -420 && high > 0 && high < 260);     // ascenders and descenders, within reason
    CHECK(left > -150 && right < w.width + 150 && w.width > 600);

    // "small" keeps its shape when a word is put in front of it: only its place moves.
    const rv::Writing a = rv::write("small dog", hand, 5), b = rv::write("the small dog", hand, 5);
    std::vector<const rv::Stroke*> in_a, in_b;
    for (const auto& s : a.strokes) if (s.word == 0) in_a.push_back(&s);
    for (const auto& s : b.strokes) if (s.word == 1) in_b.push_back(&s);
    CHECK(in_a.size() == in_b.size());
    const float moved = in_b[0]->points[0].x - in_a[0]->points[0].x;
    CHECK(moved > 50);
    for (std::size_t i = 0; i < std::min(in_a.size(), in_b.size()); ++i)
      for (std::size_t k = 0; k < in_a[i]->points.size(); ++k)
        CHECK(std::abs(in_b[i]->points[k].x - in_a[i]->points[k].x - moved) < .01f && in_b[i]->points[k].y == in_a[i]->points[k].y);
  }
  // Two equal letters in one word are not drawn exactly alike.
  const rv::Writing oo = rv::write("oo", 0, 1);
  CHECK(oo.strokes.size() >= 2 && oo.strokes[0].points[0].y != oo.strokes[oo.strokes.size() / 2].points[0].y);
  CHECK(rv::write("", 0, 1).strokes.empty() && rv::write("  ", 3, 1).strokes.empty());
  CHECK(rv::write("rain", 0, 1).width != rv::write("rain", 1, 1).width);
  DONE("test_hand");
}
