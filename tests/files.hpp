#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
inline std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path + " (run: make models)");
  return {std::istreambuf_iterator<char>(f), {}};
}
