// log psi and local energy of a spin-symmetric matrix product state of the t-J model on a cylinder or an open rectangle.
// Chain position p is lattice site ord[p] (short side x, periodic if wrap = 1; long side y open; site x L + y). Blocks R[p][N][2j][kind][2j'].
// Every hop and every spin exchange swaps the states of two neighbouring sites, so a bond gives one connected configuration.
// Where the state has no weight, log psi = -700 - (sum of M^2 and (N - mean)^2 over the bonds) / 2: a chain that starts there finds its way.
// g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o libtj.so tj.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>
using std::vector;
namespace {
const int JM = 24; int L, W, n, Ne; double tJ; vector<double> mean; vector<int> ord, pos; vector<vector<int>> late; vector<float> dat;
struct B { int r = 0, c = 0; const float* a = nullptr; };
vector<B> T;                                                    // [p][N][2j][kind][up or down in 2j]
inline B& bl(int p, int N, int j, int k, int u) { return T[(((size_t)p * (Ne + 1) + N) * JM + j) * 4 + (k == 0 ? 0 : k == 2 ? 3 : 1 + u)]; }
typedef vector<vector<double>> V;                               // [2j] -> vector
inline double cg(int j, int m, int s, int j2) { if (std::abs(m + s) > j2) return 0; return j2 > j ? std::sqrt((j + s * m + 2.0) / (2 * j + 2.0)) : -s * std::sqrt((j - s * m) / (2 * j + 2.0)); }
inline void vm(const double* __restrict v, const B& b, double f, double* __restrict o) {          // o += f v b
  int i = 0; const int c = b.c;
  for (; i + 4 <= b.r; i += 4) { const float* q = b.a + (size_t)i * c; const double a0 = f * v[i], a1 = f * v[i+1], a2 = f * v[i+2], a3 = f * v[i+3]; const float *q1 = q + c, *q2 = q1 + c, *q3 = q2 + c;
#pragma GCC ivdep
    for (int k = 0; k < c; ++k) o[k] += a0 * q[k] + a1 * q1[k] + a2 * q2[k] + a3 * q3[k]; }
  for (; i < b.r; ++i) { const float* q = b.a + (size_t)i * c; const double a = f * v[i]; for (int k = 0; k < c; ++k) o[k] += a * q[k]; } }
inline void mv(const B& b, const double* __restrict v, double f, double* __restrict o) {          // o += f b v
  for (int i = 0; i < b.r; ++i) { const float* q = b.a + (size_t)i * b.c; double s = 0; for (int k = 0; k < b.c; ++k) s += q[k] * v[k]; o[i] += f * s; } }
// states: 0 empty, 1 up, 2 down, 3 both
const int DN[4] = {0, 1, 1, 2}, DM[4] = {0, 1, -1, 0};
void left(const V& v, int p, int N, int M, int s, V& o) {
  o.assign(JM, {}); if (N < 0 || N > Ne) return;
  for (int j = std::abs(M); j < JM; j += 2) { if (v[j].empty()) continue;
    if (s == 0 || s == 3) { const B& b = bl(p, N, j, DN[s], 0); if (!b.a || b.r != (int)v[j].size()) continue; if (o[j].empty()) o[j].assign(b.c, 0.0); vm(v[j].data(), b, 1.0, o[j].data()); }
    else for (int u = 0; u < 2; ++u) { int k = j + (u ? 1 : -1); if (k < 0 || k >= JM) continue; double f = cg(j, M, DM[s], k); if (f == 0) continue;
      const B& b = bl(p, N, j, 1, u); if (!b.a || b.r != (int)v[j].size()) continue; if (o[k].empty()) o[k].assign(b.c, 0.0); vm(v[j].data(), b, f, o[k].data()); } } }
void right(const V& w, int p, int N, int M, int s, V& o) {      // w lives right of p; N, M are the charges left of p
  o.assign(JM, {}); if (N < 0 || N > Ne) return;
  for (int j = std::abs(M); j < JM; j += 2) {
    if (s == 0 || s == 3) { const B& b = bl(p, N, j, DN[s], 0); if (!b.a || b.c != (int)w[j].size()) continue; if (o[j].empty()) o[j].assign(b.r, 0.0); mv(b, w[j].data(), 1.0, o[j].data()); }
    else for (int u = 0; u < 2; ++u) { int k = j + (u ? 1 : -1); if (k < 0 || k >= JM) continue; double f = cg(j, M, DM[s], k); if (f == 0) continue;
      const B& b = bl(p, N, j, 1, u); if (!b.a || b.c != (int)w[k].size()) continue; if (o[j].empty()) o[j].assign(b.r, 0.0); mv(b, w[k].data(), f, o[j].data()); } } }
double dot(const V& a, const V& b) { double s = 0; for (int j = 0; j < JM; ++j) if (!a[j].empty() && a[j].size() == b[j].size()) for (size_t k = 0; k < a[j].size(); ++k) s += a[j][k] * b[j][k]; return s; }
struct Conf { vector<int8_t> s; vector<int> N, M; };
void charges(Conf& c) { c.N.assign(n + 1, 0); c.M.assign(n + 1, 0); for (int p = 0; p < n; ++p) { c.N[p+1] = c.N[p] + DN[c.s[p]]; c.M[p+1] = c.M[p] + DM[c.s[p]]; } }
V one(int j = 0) { V v(JM); v[j] = {1.0}; return v; }
#define TOT (Ne & 1)                                              // total spin: 0 for an even electron number, 1/2 for an odd one
double order_sign(const int8_t* x) {                            // chain order up_0 dn_0 up_1 ... against the verifier's: n of one spin, then n of the other
  int c = 0; vector<int> u, d;                                  // x: down orbitals first, then up, each by verifier site
  for (int p = 0; p < n; ++p) { int site = ord[p]; if (x[n + site]) { for (int v : u) c += v > site; u.push_back(site); } if (x[site]) { for (int v : d) c += v > site; d.push_back(site); c += (int)u.size(); } }
  return c & 1 ? -1.0 : 1.0; }
void load(const int8_t* x, Conf& c) { c.s.resize(n); for (int p = 0; p < n; ++p) { int site = ord[p]; c.s[p] = x[n + site] + 2 * x[site]; } charges(c); }
struct Slot { Conf c, y; vector<V> l, r; int lv = 0, rv = 0; bool on = false; };
vector<Slot> slots; long steps = 0;
void span(const Conf& a, const Conf& b, int& i, int& j) { i = 0; while (i < n && a.s[i] == b.s[i]) ++i; j = n - 1; while (j >= i && a.s[j] == b.s[j]) --j; }
double amp(Slot& S, const Conf& x) {
  if (!S.on) { S.on = true; S.c = x; S.l.assign(n + 1, V()); S.r.assign(n + 1, V()); S.l[0] = one(); S.r[n] = one(TOT); S.lv = 0; S.rv = n; S.y = x; }
  int i, j, i1, j1; span(S.c, x, i, j); span(S.y, x, i1, j1);
  if (j1 - i1 < j - i) { int a, b; span(S.c, S.y, a, b); S.c = S.y; S.lv = std::min(S.lv, a); S.rv = std::max(S.rv, b + 1); i = i1; j = j1; }
  S.y = x;
  if (j < i) { i = n / 2; j = i - 1; }                          // the stored configuration itself
  while (S.lv < i) { left(S.l[S.lv], S.lv, S.c.N[S.lv], S.c.M[S.lv], S.c.s[S.lv], S.l[S.lv+1]); ++S.lv; }
  while (S.rv > j + 1) { --S.rv; right(S.r[S.rv+1], S.rv, S.c.N[S.rv], S.c.M[S.rv], S.c.s[S.rv], S.r[S.rv]); }
  V v = S.l[i], o; for (int p = i; p <= j; ++p) { left(v, p, x.N[p], x.M[p], x.s[p], o); v.swap(o); }
  return dot(v, S.r[j+1]); }
}
extern "C" void hub_init(int wrap, int L_, int W_, int Ne_, double J_, const int* o_, const double* mean_, int nb, const int* m, const float* d, int64_t nd) {
  L = L_; W = W_; n = L * W; Ne = Ne_; tJ = J_; mean.assign(mean_, mean_ + n + 1); ord.assign(o_, o_ + n); pos.assign(n, 0); for (int p = 0; p < n; ++p) pos[ord[p]] = p;
  late.assign(n, {}); for (int x = 0; x < W; ++x) for (int y = 0; y < L; ++y) { int a = pos[x * L + y]; auto add = [&](int b) { late[std::min(a, b)].push_back(std::max(a, b)); };
    if (wrap || x + 1 < W) add(pos[((x + 1) % W) * L + y]); if (y + 1 < L) add(pos[x * L + y + 1]); }
  for (auto& v : late) std::sort(v.begin(), v.end());
  dat.assign(d, d + nd); T.assign((size_t)n * (Ne + 1) * JM * 4, B()); size_t o = 0; slots.clear();
  for (int b = 0; b < nb; ++b, m += 7) { B& t = bl(m[0], m[1], m[2], m[3], m[4] > m[2]); t.r = m[5]; t.c = m[6]; t.a = dat.data() + o; o += (size_t)m[5] * m[6]; } }
// x: n down occupations, then n up, by verifier site. cached: row k is the next proposal of chain k (any order of requests is still right)
extern "C" void hub_logpsi(const int8_t* x, int64_t M, int cached, double* la, double* sg) {
  if (cached && (int64_t)slots.size() != M) slots.assign(M, Slot());
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040);
#pragma omp for schedule(dynamic, 1)
  for (int64_t k = 0; k < M; ++k) { Conf c; load(x + k * 2 * n, c); double a;
    if (cached) a = amp(slots[k], c); else { Slot S; a = amp(S, c); }
    a *= order_sign(x + k * 2 * n); sg[k] = a < 0 ? -1 : 1;
    if (std::fabs(a) > 1e-290) la[k] = std::log(std::fabs(a));   // no weight in the state: a slope far below it leads a chain back
    else { double g = 0; for (int p = 1; p < n; ++p) { double q = c.N[p] - mean[p]; g += c.M[p] * c.M[p] + q * q; } la[k] = -700 - 0.5 * g; sg[k] = 1; } } } }
extern "C" void hub_eloc(const int8_t* x, int64_t M, double* e) {
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040);
#pragma omp for schedule(dynamic, 1)
  for (int64_t k = 0; k < M; ++k) { Conf c; load(x + k * 2 * n, c); vector<V> l(n + 1), r(n + 1); l[0] = one(); r[n] = one(TOT);
    for (int p = 0; p < n; ++p) left(l[p], p, c.N[p], c.M[p], c.s[p], l[p+1]);
    for (int p = n - 1; p >= 0; --p) right(r[p+1], p, c.N[p], c.M[p], c.s[p], r[p]);
    double psi = l[n][TOT].empty() ? 0.0 : l[n][TOT][0], E = 0; for (int a = 0; a < n; ++a) for (int b : late[a]) if (c.s[a] + c.s[b] == 3 && c.s[a] * c.s[b] == 2) E -= 0.5 * tJ;
    if (psi == 0) { e[k] = E; continue; }
    double sum = 0; V v, o;
    for (int a = 0; a < n; ++a) for (int t = 0; t < 3; ++t) {   // site a takes state t from a later neighbour b, which takes a's
      if (t == c.s[a]) continue; int last = -1; for (int b : late[a]) if (c.s[b] == t) last = b; if (last < 0) continue;
      int dN = DN[t] - DN[c.s[a]], dM = DM[t] - DM[c.s[a]];
      left(l[a], a, c.N[a], c.M[a], t, v);
      for (int b = a + 1; b <= last; ++b) {
        if (c.s[b] == t && std::find(late[a].begin(), late[a].end(), b) != late[a].end()) {
          left(v, b, c.N[b] + dN, c.M[b] + dM, c.s[a], o); double h = (t && c.s[a]) ? 0.5 * tJ : ((c.N[b] - c.N[a + 1]) & 1 ? 1.0 : -1.0); sum += h * dot(o, r[b+1]); }
        if (b < last) { left(v, b, c.N[b] + dN, c.M[b] + dM, c.s[b], o); v.swap(o); } } }
    e[k] = E + sum / psi; } } }
// log psi of groups of nearby configurations: group k is rows at[k] .. at[k+1] - 1, its first row the sample itself. The rows of a
// group share the partial products of that sample. Used for the verifier's own sum over connected configurations.
extern "C" void hub_groups(const int8_t* x, const int64_t* at, int64_t G, double* la, double* sg) {
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040);
#pragma omp for schedule(dynamic, 1)
  for (int64_t g = 0; g < G; ++g) { Slot S; for (int64_t k = at[g]; k < at[g + 1]; ++k) { Conf c; load(x + k * 2 * n, c); double a = amp(S, c) * order_sign(x + k * 2 * n);
      sg[k] = a < 0 ? -1 : 1; la[k] = std::fabs(a) > 1e-290 ? std::log(std::fabs(a)) : -1e300; } } } }
