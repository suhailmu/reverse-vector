// Four numbers at a time, written once for the terminal (NEON) and the browser (WebAssembly SIMD).
// exp is a polynomial here: library versions differ between machines in the last digits.
#pragma once
#include <cstdint>
#include <cstring>

namespace rv {

typedef float f4 __attribute__((vector_size(16)));
typedef std::int32_t i4 __attribute__((vector_size(16)));

inline f4 all(float v) { return f4{v, v, v, v}; }
inline f4 load(const float* p) { f4 v; std::memcpy(&v, p, 16); return v; }
inline void store(float* p, f4 v) { std::memcpy(p, &v, 16); }
inline float sum(f4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }
inline f4 pick(i4 mask, f4 a, f4 b) { return (f4)(((i4)a & mask) | ((i4)b & ~mask)); }

// e to the power x, for x between -87 and 87. Coefficients: Cephes expf.
inline f4 exp4(f4 x) {
  x = pick(x < all(-87.f), all(-87.f), pick(x > all(87.f), all(87.f), x));
  const f4 scaled = x * all(1.44269504088896341f);
  const f4 half = pick(scaled < all(0.f), all(-.5f), all(.5f));
  const i4 n = __builtin_convertvector(scaled + half, i4);
  const f4 whole = __builtin_convertvector(n, f4);
  const f4 r = (x - whole * all(.693359375f)) + whole * all(2.12194440e-4f), z = r * r;
  f4 y = all(1.9875691500e-4f);
  y = y * r + all(1.3981999507e-3f);
  y = y * r + all(8.3334519073e-3f);
  y = y * r + all(4.1665795894e-2f);
  y = y * r + all(1.6666665459e-1f);
  y = y * r + all(5.0000001201e-1f);
  y = y * z + r + all(1.f);
  return y * (f4)((n + 127) << 23);
}

// x times the normal distribution function (the exact GELU). erf: Abramowitz and Stegun 7.1.26, error below 1.5e-7.
inline f4 gelu4(f4 x) {
  const f4 s = x * all(.70710678118654752f), a = pick(s < all(0.f), -s, s);
  const f4 t = all(1.f) / (all(1.f) + all(.3275911f) * a);
  const f4 p = ((((all(1.061405429f) * t + all(-1.453152027f)) * t + all(1.421413741f)) * t + all(-.284496736f)) * t + all(.254829592f)) * t;
  const f4 tail = p * exp4(-(a * a));  // 1 - erf(a)
  return x * all(.5f) * pick(s < all(0.f), tail, all(2.f) - tail);
}

}  // namespace rv
