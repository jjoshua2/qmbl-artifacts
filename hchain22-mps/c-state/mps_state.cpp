// log psi of a matrix product state of an open hydrogen chain (spin-1/2 fermions, N and Sz conserved).
//
// Input x: occupations, the n down orbitals first, then the n up orbitals (NetKet's SpinOrbitalFermions), n <= 64.
// psi(x) = sign(x) * A_0[s_0] A_1[s_1] ... A_{n-1}[s_{n-1}], sites in chain order, s = up + 2 * down.
// sign(x) reorders the creation operators from (up_0 dn_0 up_1 dn_1 ...) to (dn_0 dn_1 ... up_0 up_1 ...).
//
// N and Sz are conserved, so every A_i[s] is block diagonal and each site needs one small matrix. Within one call,
// configurations with the same left (right) half share the contraction of that half; nothing is kept between calls.
//
// Parameter file (little endian): int32 magic 0x4d505331, n; per site int32 n_blocks, per block int32 s, n_left,
// z_left (N_up - N_dn), rows, columns, then rows * columns float64, row major.
// Build: g++ -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC -o libmps_state.so mps_state.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
extern "C" {
int qmbl_init(const char* path);
void logpsi(const int8_t* x, int n_conf, int n_dof, double* re, double* im);
}
namespace {
struct Block { int dl = 0, dr = 0; std::vector<double> a, t; };  // a: dl x dr; t: its transpose
int n = 0, n_up = 0, n_dn = 0;
std::vector<std::unordered_map<int, Block>> site;                // per site: key(n_left, z_left, s) -> block
int key(int nl, int zl, int s) { return (nl * 512 + zl + 128) * 4 + s; }

// open-addressing table: occupations of one half (up and down words) -> its contraction, in pool
struct Table {
  struct E { uint64_t u, d; int64_t off; int len; };             // off < 0: empty slot; len 0: zero vector
  std::vector<E> e; size_t mask, used = 0;
  Table() : e(1 << 12, E{0, 0, -1, 0}), mask((1 << 12) - 1) {}
  static size_t h(uint64_t u, uint64_t d) {
    uint64_t v = (u * 0x9E3779B97F4A7C15ull) ^ (d * 0xC2B2AE3D27D4EB4Full); return v ^ (v >> 29); }
  E* slot(uint64_t u, uint64_t d) {
    size_t i = h(u, d) & mask;
    while (e[i].off >= 0 && (e[i].u != u || e[i].d != d)) i = (i + 1) & mask;
    return &e[i];
  }
  void put(const E& v) {
    if (2 * ++used > mask) {
      std::vector<E> old; old.swap(e); mask = 2 * mask + 1; e.assign(mask + 1, E{0, 0, -1, 0});
      for (auto& o : old) if (o.off >= 0) *slot(o.u, o.d) = o;
    }
    *slot(v.u, v.d) = v;
  }
};
void matvec(const double* m, int rows, int cols, const double* v, double* out) {
  for (int r = 0; r < rows; ++r, m += cols) { double s = 0; for (int c = 0; c < cols; ++c) s += m[c] * v[c]; out[r] = s; }
}
int pop(uint64_t v) { return __builtin_popcountll(v); }
uint64_t low(int k) { return k >= 64 ? ~0ull : (1ull << k) - 1; }
}  // namespace

int qmbl_init(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) return 1;
  int32_t h[5];
  if (fread(h, 4, 2, f) != 2 || h[0] != 0x4d505331 || h[1] < 2 || h[1] > 64) { fclose(f); return 2; }
  n = h[1]; n_up = n_dn = n / 2; site.assign(n, {});
  for (int i = 0; i < n; ++i) {
    int32_t nb; if (fread(&nb, 4, 1, f) != 1) { fclose(f); return 3; }
    for (int b = 0; b < nb; ++b) {
      if (fread(h, 4, 5, f) != 5 || h[3] < 1 || h[4] < 1 || h[3] > 1 << 16 || h[4] > 1 << 16) { fclose(f); return 4; }
      Block B; B.dl = h[3]; B.dr = h[4]; size_t sz = (size_t)B.dl * B.dr; B.a.resize(sz); B.t.resize(sz);
      if (fread(B.a.data(), 8, sz, f) != sz) { fclose(f); return 5; }
      for (int r = 0; r < B.dl; ++r) for (int c = 0; c < B.dr; ++c) B.t[(size_t)c * B.dl + r] = B.a[(size_t)r * B.dr + c];
      site[i].emplace(key(h[1], h[2], h[0]), std::move(B));
    }
  }
  fclose(f); return 0;
}

void logpsi(const int8_t* x, int n_conf, int n_dof, double* re, double* im) {
  const int m = n / 2;
  std::vector<double> pool; pool.reserve(1 << 20);
  std::vector<Table> L(m + 1), R(n + 1);                         // L[k]: sites < k; R[k]: sites >= k
  const Block* none = nullptr;
  for (int c = 0; c < n_conf; ++c) {
    const int8_t* y = x + (int64_t)c * n_dof;
    uint64_t d = 0, u = 0;
    for (int i = 0; i < n; ++i) { d |= (uint64_t)(y[i] & 1) << i; u |= (uint64_t)(y[n + i] & 1) << i; }
    double amp = 0;
    if (pop(u) == n_up && pop(d) == n_dn) {
      auto block = [&](int i) -> const Block* {                  // the block of site i, or none
        int a = pop(u & low(i)), b = pop(d & low(i));
        auto it = site[i].find(key(a + b, a - b, (int)((u >> i & 1) + 2 * (d >> i & 1))));
        return it == site[i].end() ? none : &it->second;
      };
      // left half: the longest prefix met before, then site by site up to the middle
      Table::E l{0, 0, 0, 0}, r{0, 0, 0, 0}; int k = m;
      for (; k > 0; --k) { l = *L[k].slot(u & low(k), d & low(k)); if (l.off >= 0) break; }
      if (k == 0) { l.off = pool.size(); l.len = 1; pool.push_back(1.0); }
      for (; k < m; ++k) {
        Table::E w{u & low(k + 1), d & low(k + 1), (int64_t)pool.size(), 0};
        const Block* B = l.len ? block(k) : none;
        if (B && B->dl == l.len) { w.len = B->dr; pool.resize(pool.size() + B->dr);
          matvec(B->t.data(), B->dr, B->dl, &pool[l.off], &pool[w.off]); }
        L[k + 1].put(w); l = w;
      }
      // right half likewise; its quantum numbers follow from its own occupations because N and Sz are fixed
      for (k = m; k < n; ++k) { r = *R[k].slot(u >> k, d >> k); if (r.off >= 0) break; }
      if (k == n) { r.off = pool.size(); r.len = 1; pool.push_back(1.0); }
      for (; k > m; --k) {
        Table::E w{u >> (k - 1), d >> (k - 1), (int64_t)pool.size(), 0};
        const Block* B = r.len ? block(k - 1) : none;
        if (B && B->dr == r.len) { w.len = B->dl; pool.resize(pool.size() + B->dl);
          matvec(B->a.data(), B->dl, B->dr, &pool[r.off], &pool[w.off]); }
        R[k - 1].put(w); r = w;
      }
      if (l.len && l.len == r.len) { const double *p = &pool[l.off], *q = &pool[r.off];
        for (int j = 0; j < l.len; ++j) amp += p[j] * q[j]; }
    }
    uint64_t par = u;                                            // bit j: parity of the up electrons on sites <= j
    for (int s = 1; s < 64; s *= 2) par ^= par << s;
    if (pop(par & d) & 1) amp = -amp;
    re[c] = std::log(std::fabs(amp) + 1e-300); im[c] = amp < 0 ? M_PI : 0.0;
  }
}
