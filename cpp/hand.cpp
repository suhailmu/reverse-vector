#include "hand.hpp"

#include <algorithm>
#include <sstream>

#include "hands.inc"

namespace rv {
namespace {

// A small number generator, so that every machine draws the same letters.
struct Luck {
  unsigned s;
  float around() { s = s * 1664525u + 1013904223u; return float(s >> 8) / float(1 << 23) - 1.f; }  // -1 to 1
};

const short* glyph(int hand, char c) {
  const short* p = hand_numbers + hand_starts[hand] + 1;
  for (int i = 32; i < c; ++i) {
    int paths = p[1];
    for (p += 2; paths-- > 0;) p += 1 + 2 * p[0];
  }
  return p;
}

}  // namespace

Writing write(const std::string& text, int hand, unsigned seed) {
  hand = std::clamp(hand, 0, Hands - 1);
  const float scale = 100.f / float(hand_numbers[hand_starts[hand]]);
  Writing out;
  std::istringstream in(text);
  int word = 0;
  for (std::string w; in >> w; ++word) {
    Luck luck{seed * 31u + unsigned(hand)};
    for (char c : w) luck.s = luck.s * 33u + (unsigned char)c;  // each word has its own variation, wherever it stands
    if (word) out.width += 95 + .22f * float(glyph(hand, ' ')[0]) * scale;
    for (char c : w) {
      if (c < 33 || c > 126) continue;
      const short* g = glyph(hand, c);
      const float size = scale * (1 + .045f * luck.around()), lean = .05f * luck.around(), rise = 3.5f * luck.around();
      const float wide = float(g[0]) * size;
      const short* p = g + 2;
      for (int path = 0; path < g[1]; ++path) {
        Stroke s{word, {}};
        const int n = *p++;
        for (int i = 0; i < n; ++i, p += 2) s.points.push_back({out.width + float(p[0]) * size - lean * float(p[1]) * size, float(p[1]) * size + rise});
        out.strokes.push_back(std::move(s));
      }
      out.width += wide;
    }
  }
  return out;
}

}  // namespace rv
