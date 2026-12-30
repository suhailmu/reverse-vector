// Handwriting: a text becomes the paths of a pen, in the order in which a hand would write them. Rules: SPEC.md, section 6.
#pragma once
#include <string>
#include <vector>

namespace rv {

constexpr int Hands = 10;
struct Point { float x, y; };
struct Stroke { int word; std::vector<Point> points; };  // word: which word of the text, from 0, split at spaces
struct Writing { float width = 0; std::vector<Stroke> strokes; };  // the baseline is y = 0, up is negative, the letter x is 100 high

// hand: 0 to 9. The same text, hand and seed give the same writing. Signs outside ASCII 33 to 126 are left out.
// A word keeps its shape when words are added around it, so a line that is written again looks the same.
Writing write(const std::string& text, int hand, unsigned seed);

}  // namespace rv
