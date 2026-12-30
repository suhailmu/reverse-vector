// Runs the search on a file of phrases, several phrases at once, and writes one line for each phrase.
// Usage: build/solve <model.rvm> <phrases.txt> <attempts> <stay|change> <generations> <output.csv>
// The phrase is turned into a vector first. Attempt receives only that vector. The phrase is used again only to compare at the end.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <set>
#include <sstream>
#include <thread>

#include "../tests/files.hpp"
#include "search.hpp"

static std::string in_quotes(const std::string& s) {
  std::string out = "\"";
  for (char c : s) out += c == '"' ? "\"\"" : std::string(1, c);
  return out + '"';
}

int main(int argc, char** argv) {
  if (argc != 7) return std::puts("usage: solve <model.rvm> <phrases.txt> <attempts> <stay|change> <generations> <output.csv>"), 2;
  const std::string bytes = read_file(argv[1]);
  const int attempts = std::stoi(argv[3]), generations = std::stoi(argv[5]);
  const std::string rule = argv[4];
  if (attempts < 1 || attempts > 10 || generations < 1 || generations > 40 || (rule != "stay" && rule != "change"))
    return std::fputs("solve: 1 to 10 attempts, stay or change, 1 to 40 generations\n", stderr), 1;
  const bool stay = rule == "stay";
  std::vector<std::string> phrases;
  std::istringstream in(read_file(argv[2]));
  for (std::string l; std::getline(in, l);) if (!l.empty()) phrases.push_back(l);
  const rv::Encoder model(bytes.data(), bytes.size());
  const rv::Dictionary words = rv::make_dictionary(model);

  struct Phrase { rv::Tokens hidden; std::vector<rv::Attempt> all; int generations = 0, winner = -1; };
  std::vector<Phrase> work(phrases.size());
  for (std::size_t k = 0; k < phrases.size(); ++k) {
    work[k].hidden = model.tokenize(phrases[k]);
    for (int i = 0; i < attempts; ++i) work[k].all.emplace_back(model, words, model.embed(work[k].hidden), i, stay, 7319);
  }
  // One generation of all attempts of all phrases, then the next. The longest guesses go first, so that no core waits long.
  const unsigned cores = std::max(std::thread::hardware_concurrency(), 5u) - 4;
  for (int g = 1; g <= generations; ++g) {
    std::vector<rv::Attempt*> active;
    for (Phrase& p : work) {
      if (p.winner >= 0) continue;
      const auto before = active.size();
      for (auto& a : p.all) if (!a.over()) active.push_back(&a);
      if (active.size() > before) p.generations = g;
    }
    if (active.empty()) break;
    std::fprintf(stderr, "generation %d: %zu attempts\n", g, active.size());
    if (g > 1) std::stable_sort(active.begin(), active.end(), [](auto* a, auto* b) { return a->guess().size() > b->guess().size(); });
    std::atomic<std::size_t> next = 0;
    std::vector<std::thread> pool;
    for (unsigned c = 0; c < cores; ++c)
      pool.emplace_back([&] { for (std::size_t i; (i = next++) < active.size();) { active[i]->plan(); while (active[i]->test(4096)) {} active[i]->settle(); } });
    for (auto& t : pool) t.join();
    for (Phrase& p : work)
      for (int i = 0; i < attempts && p.winner < 0; ++i) if (p.all[i].found()) p.winner = i;
  }
  std::vector<std::string> rows;
  for (std::size_t k = 0; k < phrases.size(); ++k) {
    const Phrase& p = work[k];
    const int best = p.winner >= 0 ? p.winner : int(std::max_element(p.all.begin(), p.all.end(), [](auto& a, auto& b) { return a.likeness() < b.likeness(); }) - p.all.begin());
    const rv::Tokens& guess = p.all[best].guess();
    long long tests = 0;
    for (const auto& a : p.all) tests += a.count();
    const std::set<int> want(p.hidden.begin(), p.hidden.end()), got(guess.begin(), guess.end());
    const auto kept = std::count_if(want.begin(), want.end(), [&](int t) { return got.contains(t); });
    char numbers[200];
    std::snprintf(numbers, sizeof numbers, "%d,%d,%.7f,%d,%d,%lld,%zu,%zu,%zu,", p.winner >= 0, guess == p.hidden, p.all[best].likeness(), best + 1, p.generations, tests, p.hidden.size(), want.size(), std::size_t(kept));
    rows.push_back(numbers + std::to_string(1 + std::count(phrases[k].begin(), phrases[k].end(), ' ')) + "," + in_quotes(phrases[k]) + "," + in_quotes(model.text(guess)));
  }

  std::FILE* out = std::fopen(argv[6], "w");
  if (!out) return std::perror(argv[6]), 1;
  std::fputs("found,exact,likeness,attempt,generation,tests,tokens,different_tokens,tokens_in_guess,words,phrase,guess\n", out);
  for (const auto& r : rows) std::fprintf(out, "%s\n", r.c_str());
  std::fclose(out);
}
