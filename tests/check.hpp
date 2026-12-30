#pragma once
#include <cstdio>
#include <cstdlib>
inline int failures = 0, checks = 0;
#define CHECK(ok) (++checks, (ok) ? 0 : (++failures, std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #ok)))
#define DONE(name) return std::printf("%s: %d checks, %d failed\n", name, checks, failures), failures ? 1 : 0
