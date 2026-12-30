// Native geometric kernels for Naksha refinement.
// Pure mathematical/statistical geometry: PCA covariance/eigen, point-to-axis
// and point-to-curve residuals, Spatial Line Clustering connectivity, RANSAC
// quadratic fitting and robust nonlinear catenary least squares.
// OpenMP parallel loops; SIMD comes from MSVC auto-vectorization (/O2, /arch).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>
#include <omp.h>

#if defined(_WIN32)
#define NK_REFINE_API extern "C" __declspec(dllexport)
#else
#define NK_REFINE_API extern "C" __attribute__((visibility("default")))
#endif

// Thread budget set by the host; 0 keeps the OpenMP default.
static thread_local int g_nk_threads = 0;
static inline int nk_team() { return g_nk_threads > 0 ? g_nk_threads : omp_get_max_threads(); }
NK_REFINE_API void nk_set_threads(int n) { g_nk_threads = n > 0 ? n : 0; }

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

void jacobi3(double a[3][3], double eig[3], double vec[3][3]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) vec[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int rot = 0; rot < 32; ++rot) {
        int p = 0, q = 1;
        double best = std::fabs(a[0][1]);
        double v02 = std::fabs(a[0][2]), v12 = std::fabs(a[1][2]);
        if (v02 > best) { best = v02; p = 0; q = 2; }
        if (v12 > best) { best = v12; p = 1; q = 2; }
        if (best < 1e-15) break;
        double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            double akp = a[k][p], akq = a[k][q];
            a[k][p] = a[p][k] = c * akp - s * akq;
            a[k][q] = a[q][k] = s * akp + c * akq;
        }
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = a[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
            double vkp = vec[k][p], vkq = vec[k][q];
            vec[k][p] = c * vkp - s * vkq;
            vec[k][q] = s * vkp + c * vkq;
        }
    }
    eig[0] = a[0][0]; eig[1] = a[1][1]; eig[2] = a[2][2];
    int order[3] = {0, 1, 2};
    if (eig[order[0]] > eig[order[1]]) std::swap(order[0], order[1]);
    if (eig[order[1]] > eig[order[2]]) std::swap(order[1], order[2]);
    if (eig[order[0]] > eig[order[1]]) std::swap(order[0], order[1]);
    double se[3] = {eig[order[0]], eig[order[1]], eig[order[2]]};
    double sv[3][3];
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row)
            sv[row][col] = vec[row][order[col]];
    for (int i = 0; i < 3; ++i) {
        eig[i] = se[i];
        for (int j = 0; j < 3; ++j) vec[i][j] = sv[i][j];
    }
}

bool solve3(double A[3][3], double b[3], double x[3]) {
    double m[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m[i][j] = A[i][j];
        m[i][3] = b[i];
    }
    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        double best = std::fabs(m[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            double v = std::fabs(m[r][col]);
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-14) return false;
        if (pivot != col) {
            for (int j = col; j < 4; ++j) std::swap(m[col][j], m[pivot][j]);
        }
        double diag = m[col][col];
        for (int j = col; j < 4; ++j) m[col][j] /= diag;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            double f = m[r][col];
            if (f == 0.0) continue;
            for (int j = col; j < 4; ++j) m[r][j] -= f * m[col][j];
        }
    }
    for (int i = 0; i < 3; ++i) x[i] = m[i][3];
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

inline void eval_catenary(double s, double a, double b, double d,
                          double& z, double& zp, double& zpp) {
    double u = clampd((s - b) / a, -30.0, 30.0);
    double ch = std::cosh(u);
    double sh = std::sinh(u);
    z = a * (ch - 1.0) + d;
    zp = sh;
    zpp = ch / a;
}

double catenary_cost(const double* s, const double* z, int64_t n,
                     double a, double b, double d, double f_scale) {
    double sum = 0.0;
    const double inv_f2 = 1.0 / (f_scale * f_scale);
    for (int64_t i = 0; i < n; ++i) {
        double zz = 0.0, zp = 0.0, zpp = 0.0;
        eval_catenary(s[i], a, b, d, zz, zp, zpp);
        double r = zz - z[i];
        sum += 2.0 * f_scale * f_scale * (std::sqrt(1.0 + r * r * inv_f2) - 1.0);
    }
    return sum;
}

bool tls_line(const double* pts, const uint8_t* mask, int64_t n,
              double* origin, double* dir) {
    double mx = 0.0, my = 0.0, mz = 0.0;
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (mask && !mask[i]) continue;
        const double* p = pts + i * 3;
        mx += p[0]; my += p[1]; mz += p[2];
        ++count;
    }
    if (count < 2) return false;
    const double inv = 1.0 / double(count);
    mx *= inv; my *= inv; mz *= inv;
    double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (mask && !mask[i]) continue;
        const double* p = pts + i * 3;
        double dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz;
        cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
        cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
    }
    cxx *= inv; cxy *= inv; cxz *= inv; cyy *= inv; cyz *= inv; czz *= inv;
    double a[3][3] = {{cxx, cxy, cxz}, {cxy, cyy, cyz}, {cxz, cyz, czz}};
    double eig[3];
    double vec[3][3];
    jacobi3(a, eig, vec);
    if (eig[2] <= 1e-18) return false;
    double dx = vec[0][2], dy = vec[1][2], dz = vec[2][2];
    double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (norm <= 1e-18) return false;
    dx /= norm; dy /= norm; dz /= norm;
    if (std::fabs(dz) < 0.2) {
        double ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);
        double chosen = dx;
        if (ay > ax && ay >= az) chosen = dy;
        else if (az > ax && az > ay) chosen = dz;
        if (chosen < 0.0) { dx = -dx; dy = -dy; dz = -dz; }
    } else if (dz < 0.0) {
        dx = -dx; dy = -dy; dz = -dz;
    }
    origin[0] = mx; origin[1] = my; origin[2] = mz;
    dir[0] = dx; dir[1] = dy; dir[2] = dz;
    return true;
}

}  // namespace

NK_REFINE_API int nk_ransac_line(const double* pts, int64_t n, double tol,
                                 int32_t iters, uint64_t seed,
                                 double* out_origin, double* out_dir,
                                 int32_t* out_count) {
    if (!pts || !out_origin || !out_dir || !out_count || n < 2) return -1;
    if (tol <= 0.0) tol = 1e-4;
    if (iters < 1) iters = 1;
    if (seed == 0) seed = 0x9e3779b97f4a7c15ULL;
    auto rnd = [&]() -> uint64_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    double origin[3] = {0.0, 0.0, 0.0}, dir[3] = {0.0, 0.0, 1.0};
    if (n == 2) {
        if (!tls_line(pts, nullptr, n, origin, dir)) return -1;
        for (int c = 0; c < 3; ++c) { out_origin[c] = origin[c]; out_dir[c] = dir[c]; }
        *out_count = 2;
        return 0;
    }
    int64_t best_i = -1, best_j = -1;
    int32_t best_count = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    const double cap = tol * 4.0;
    for (int32_t it = 0; it < iters; ++it) {
        int64_t i = static_cast<int64_t>(rnd() % static_cast<uint64_t>(n));
        int64_t j = static_cast<int64_t>(rnd() % static_cast<uint64_t>(n));
        if (i == j) continue;
        const double* pi = pts + i * 3;
        const double* pj = pts + j * 3;
        double dx = pj[0] - pi[0], dy = pj[1] - pi[1], dz = pj[2] - pi[2];
        double len2 = dx * dx + dy * dy + dz * dz;
        if (len2 <= 1e-18) continue;
        int32_t count = 0;
        double cost = 0.0;
        for (int64_t k = 0; k < n; ++k) {
            const double* pk = pts + k * 3;
            double rx = pk[0] - pi[0], ry = pk[1] - pi[1], rz = pk[2] - pi[2];
            double t = (rx * dx + ry * dy + rz * dz) / len2;
            double ex = rx - t * dx, ey = ry - t * dy, ez = rz - t * dz;
            double dist = std::sqrt(ex * ex + ey * ey + ez * ez);
            if (dist <= tol) ++count;
            cost += std::min(dist, cap);
        }
        cost /= double(n);
        if (count > best_count || (count == best_count && cost < best_cost)) {
            best_count = count;
            best_cost = cost;
            best_i = i; best_j = j;
        }
    }
    if (best_i < 0 || best_j < 0) return -1;
    std::vector<uint8_t> mask(static_cast<size_t>(n), 0);
    const double* pi = pts + best_i * 3;
    const double* pj = pts + best_j * 3;
    double dx = pj[0] - pi[0], dy = pj[1] - pi[1], dz = pj[2] - pi[2];
    double len2 = dx * dx + dy * dy + dz * dz;
    int32_t inliers = 0;
    for (int64_t k = 0; k < n; ++k) {
        const double* pk = pts + k * 3;
        double rx = pk[0] - pi[0], ry = pk[1] - pi[1], rz = pk[2] - pi[2];
        double t = (rx * dx + ry * dy + rz * dz) / len2;
        double ex = rx - t * dx, ey = ry - t * dy, ez = rz - t * dz;
        if (ex * ex + ey * ey + ez * ez <= tol * tol) { mask[static_cast<size_t>(k)] = 1; ++inliers; }
    }
    if (inliers < 2) return -1;
    if (!tls_line(pts, mask.data(), n, origin, dir)) return -1;
    for (int c = 0; c < 3; ++c) { out_origin[c] = origin[c]; out_dir[c] = dir[c]; }
    *out_count = inliers;
    return 0;
}

static int pca_axis(const double* xyz, int64_t n_points,
                               const int32_t* idx, int32_t n_query, int32_t k,
                               double* out_eig, double* out_dir, int axis) {
    if (!xyz || !idx || !out_eig || !out_dir || n_points <= 0 || n_query <= 0 || k < 3)
        return -1;
    #pragma omp parallel for schedule(static) if(n_query >= 256) num_threads(nk_team())
    for (int32_t q = 0; q < n_query; ++q) {
        double mx = 0.0, my = 0.0, mz = 0.0;
        bool valid = true;
        for (int32_t j = 0; j < k; ++j) {
            int64_t id = idx[int64_t(q) * k + j];
            if (id < 0 || id >= n_points) { valid = false; break; }
            const double* p = xyz + id * 3;
            mx += p[0]; my += p[1]; mz += p[2];
        }
        if (!valid) {
            for (int c = 0; c < 3; ++c) {
                out_eig[int64_t(q) * 3 + c] = 0.0;
                out_dir[int64_t(q) * 3 + c] = (c == 2) ? 1.0 : 0.0;
            }
            continue;
        }
        const double inv = 1.0 / double(k);
        mx *= inv; my *= inv; mz *= inv;
        double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            int64_t id = idx[int64_t(q) * k + j];
            const double* p = xyz + id * 3;
            double dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz;
            cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
            cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
        }
        cxx *= inv; cxy *= inv; cxz *= inv; cyy *= inv; cyz *= inv; czz *= inv;
        double a[3][3] = {{cxx, cxy, cxz}, {cxy, cyy, cyz}, {cxz, cyz, czz}};
        double eig[3];
        double vec[3][3];
        jacobi3(a, eig, vec);
        for (int c = 0; c < 3; ++c) {
            out_eig[int64_t(q) * 3 + c] = std::max(0.0, eig[c]);
            out_dir[int64_t(q) * 3 + c] = vec[c][axis];
        }
    }
    return 0;
}

NK_REFINE_API int nk_pca_batch(const double* xyz, int64_t n_points,
                               const int32_t* idx, int32_t n_query, int32_t k,
                               double* out_eig, double* out_dir) {
    return pca_axis(xyz, n_points, idx, n_query, k, out_eig, out_dir, 2);
}

NK_REFINE_API int nk_roof_pca(const double* xyz, int64_t n_points,
                               const int32_t* idx, int32_t n_query, int32_t k,
                               double* out_eig, double* out_dir) {
    return pca_axis(xyz, n_points, idx, n_query, k, out_eig, out_dir, 0);
}

NK_REFINE_API int nk_pole_project(const double* pts, int64_t n,
                                  const double* origin, const double* dir,
                                  double* out_t, double* out_radial) {
    if (!pts || !origin || !dir || !out_t || !out_radial || n < 0) return -1;
    const double dx = dir[0], dy = dir[1], dz = dir[2];
    const double ox = origin[0], oy = origin[1], oz = origin[2];
    #pragma omp parallel for schedule(static) if(n >= 4096) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) {
        const double* p = pts + i * 3;
        double rx = p[0] - ox, ry = p[1] - oy, rz = p[2] - oz;
        double t = rx * dx + ry * dy + rz * dz;
        double px = rx - t * dx, py = ry - t * dy, pz = rz - t * dz;
        out_t[i] = t;
        out_radial[i] = std::sqrt(px * px + py * py + pz * pz);
    }
    return 0;
}

NK_REFINE_API int nk_project_model(const double* pts, int64_t n, int32_t type,
                                   const double* p, double smin, double smax,
                                   double ext, double* out_s, double* out_dist,
                                   double* out_tan, double* out_curv) {
    if (!pts || !p || !out_s || !out_dist || !out_tan || !out_curv || n < 0 ||
        (type != 0 && type != 1 && type != 2))
        return -1;
    if (ext < 0.0) ext = 0.0;
    const double lo = smin - ext;
    const double hi = smax + ext;
    if (type == 0) {
        const double ox = p[0], oy = p[1], oz = p[2];
        const double dx = p[3], dy = p[4], dz = p[5];
        const double den = dx * dx + dy * dy + dz * dz;
        const double norm = std::sqrt(std::max(den, 1e-30));
        const double tx = dx / norm, ty = dy / norm, tz = dz / norm;
        #pragma omp parallel for schedule(static) if(n >= 4096) num_threads(nk_team())
        for (int64_t i = 0; i < n; ++i) {
            const double* q = pts + i * 3;
            double rx = q[0] - ox, ry = q[1] - oy, rz = q[2] - oz;
            double s = den > 1e-18 ? (rx * dx + ry * dy + rz * dz) / den : 0.0;
            s = clampd(s, lo, hi);
            double cx = ox + dx * s, cy = oy + dy * s, cz = oz + dz * s;
            double ex = q[0] - cx, ey = q[1] - cy, ez = q[2] - cz;
            out_s[i] = s;
            out_dist[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
            out_tan[i * 3] = tx; out_tan[i * 3 + 1] = ty; out_tan[i * 3 + 2] = tz;
            out_curv[i] = 0.0;
        }
        return 0;
    }
    const double ox = p[0], oy = p[1], dx = p[2], dy = p[3];
    const double den_xy = dx * dx + dy * dy;
    const bool is_cat = (type == 2);
    const double a = is_cat ? p[4] : 0.0;
    const double b = is_cat ? p[5] : 0.0;
    const double d = is_cat ? p[6] : 0.0;
    const double A = is_cat ? 0.0 : p[4];
    const double B = is_cat ? 0.0 : p[5];
    const double C = is_cat ? 0.0 : p[6];
    #pragma omp parallel for schedule(static) if(n >= 4096) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) {
        const double* q = pts + i * 3;
        double s = den_xy > 1e-18
            ? ((q[0] - ox) * dx + (q[1] - oy) * dy) / den_xy
            : 0.5 * (smin + smax);
        s = clampd(s, lo, hi);
        double x = ox + dx * s, y = oy + dy * s;
        double z = 0.0, zp = 0.0, zpp = 0.0;
        for (int it = 0; it < 6; ++it) {
            if (is_cat) eval_catenary(s, a, b, d, z, zp, zpp);
            else {
                z = A * s * s + B * s + C;
                zp = 2.0 * A * s + B;
                zpp = 2.0 * A;
            }
            double fx = x - q[0], fy = y - q[1], fz = z - q[2];
            double f = fx * dx + fy * dy + fz * zp;
            double fp = dx * dx + dy * dy + zp * zp + fz * zpp;
            if (std::fabs(fp) < 1e-12) break;
            double s_new = clampd(s - f / fp, lo, hi);
            if (std::fabs(s_new - s) <= 1e-10) { s = s_new; break; }
            s = s_new;
            x = ox + dx * s; y = oy + dy * s;
        }
        if (is_cat) eval_catenary(s, a, b, d, z, zp, zpp);
        else {
            z = A * s * s + B * s + C;
            zp = 2.0 * A * s + B;
            zpp = 2.0 * A;
        }
        double cx = ox + dx * s, cy = oy + dy * s, cz = z;
        double ex = q[0] - cx, ey = q[1] - cy, ez = q[2] - cz;
        out_s[i] = s;
        out_dist[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
        double tx = dx, ty = dy, tz = zp;
        double tn = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tn < 1e-12) tn = 1.0;
        out_tan[i * 3] = tx / tn; out_tan[i * 3 + 1] = ty / tn; out_tan[i * 3 + 2] = tz / tn;
        double speed2 = dx * dx + dy * dy + zp * zp;
        out_curv[i] = std::fabs(zpp) / std::pow(std::max(speed2, 1e-12), 1.5);
    }
    return 0;
}

NK_REFINE_API int nk_slc_components(const double* pts, const double* dirs,
                                    int64_t n, const int32_t* pa, const int32_t* pb,
                                    int64_t np, double cos_dir, double cos_along,
                                    double noise, int32_t* out_labels) {
    if (!pts || !dirs || !out_labels || n < 0 || np < 0) return -1;
    std::vector<int32_t> parent(static_cast<size_t>(n));
    std::vector<uint8_t> accepted(static_cast<size_t>(std::max<int64_t>(np, 0)), 0);
    for (int64_t i = 0; i < n; ++i) parent[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    #pragma omp parallel for schedule(static) if(np >= 8192) num_threads(nk_team())
    for (int64_t e = 0; e < np; ++e) {
        int32_t i = pa[e], j = pb[e];
        if (i < 0 || j < 0 || i >= n || j >= n) continue;
        const double* pi = pts + int64_t(i) * 3;
        const double* pj = pts + int64_t(j) * 3;
        double dx = pj[0] - pi[0], dy = pj[1] - pi[1], dz = pj[2] - pi[2];
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist <= 1e-9) { accepted[static_cast<size_t>(e)] = 1; continue; }
        const double* vi = dirs + int64_t(i) * 3;
        const double* vj = dirs + int64_t(j) * 3;
        if (std::fabs(vi[0] * vj[0] + vi[1] * vj[1] + vi[2] * vj[2]) < cos_dir) continue;
        double di = std::fabs(vi[0] * dx + vi[1] * dy + vi[2] * dz) / dist;
        double dj = std::fabs(vj[0] * dx + vj[1] * dy + vj[2] * dz) / dist;
        if (di < cos_along && dj < cos_along) continue;
        if (std::fabs(dz) > std::max(0.5, 0.65 * dist + 4.0 * noise)) continue;
        accepted[static_cast<size_t>(e)] = 1;
    }
    auto find_root = [&](int32_t a) {
        while (parent[static_cast<size_t>(a)] != a) {
            parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(parent[static_cast<size_t>(a)])];
            a = parent[static_cast<size_t>(a)];
        }
        return a;
    };
    for (int64_t e = 0; e < np; ++e) {
        if (!accepted[static_cast<size_t>(e)]) continue;
        int32_t ra = find_root(pa[e]);
        int32_t rb = find_root(pb[e]);
        if (ra != rb) parent[static_cast<size_t>(rb)] = ra;
    }
    std::vector<int32_t> remap(static_cast<size_t>(n), -1);
    int32_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        int32_t r = find_root(static_cast<int32_t>(i));
        int32_t& slot = remap[static_cast<size_t>(r)];
        if (slot < 0) slot = count++;
        out_labels[i] = slot;
    }
    return count;
}

NK_REFINE_API int nk_ransac_quadratic(const double* s, const double* z, int64_t n,
                                      double tol, int32_t iters, uint64_t seed,
                                      double* out_coef, int32_t* out_count) {
    if (!s || !z || !out_coef || !out_count || n < 2 || tol <= 0.0) return -1;
    auto rnd = [&]() -> uint64_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    double best[3] = {0.0, 0.0, 0.0};
    int32_t best_count = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    if (n < 3 || iters < 1) {
        double sum_s = 0.0, sum_z = 0.0, sum_ss = 0.0, sum_sz = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            sum_s += s[i]; sum_z += z[i]; sum_ss += s[i] * s[i]; sum_sz += s[i] * z[i];
        }
        double den = double(n) * sum_ss - sum_s * sum_s;
        double m = std::fabs(den) > 1e-15 ? (double(n) * sum_sz - sum_s * sum_z) / den : 0.0;
        double b0 = (sum_z - m * sum_s) / double(n);
        best[0] = 0.0; best[1] = m; best[2] = b0;
        out_coef[0] = 0.0; out_coef[1] = m; out_coef[2] = b0;
        *out_count = static_cast<int32_t>(n);
        return 0;
    }
    int64_t span_lo = 0, span_hi = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (s[i] < s[span_lo]) span_lo = i;
        if (s[i] > s[span_hi]) span_hi = i;
    }
    double span = s[span_hi] - s[span_lo];
    if (span <= 1e-12) return -1;
    for (int32_t it = 0; it < iters; ++it) {
        int64_t i0 = static_cast<int64_t>(rnd() % static_cast<uint64_t>(n));
        int64_t i1 = static_cast<int64_t>(rnd() % static_cast<uint64_t>(n));
        int64_t i2 = static_cast<int64_t>(rnd() % static_cast<uint64_t>(n));
        if (i0 == i1 || i0 == i2 || i1 == i2) continue;
        double ss[3] = {s[i0], s[i1], s[i2]};
        if (std::max(ss[0], std::max(ss[1], ss[2])) -
            std::min(ss[0], std::min(ss[1], ss[2])) < 0.2 * span) continue;
        double M[3][3] = {
            {ss[0] * ss[0], ss[0], 1.0},
            {ss[1] * ss[1], ss[1], 1.0},
            {ss[2] * ss[2], ss[2], 1.0},
        };
        double rhs[3] = {z[i0], z[i1], z[i2]};
        double coef[3];
        if (!solve3(M, rhs, coef)) continue;
        int32_t count = 0;
        double cost = 0.0;
        const double cap = tol * 4.0;
        for (int64_t i = 0; i < n; ++i) {
            double res = std::fabs(coef[0] * s[i] * s[i] + coef[1] * s[i] + coef[2] - z[i]);
            if (res <= tol) ++count;
            cost += std::min(res, cap);
        }
        cost /= double(n);
        if (count > best_count || (count == best_count && cost < best_cost)) {
            best_count = count;
            best_cost = cost;
            best[0] = coef[0]; best[1] = coef[1]; best[2] = coef[2];
        }
    }
    if (best_count < 0) return -1;
    out_coef[0] = best[0]; out_coef[1] = best[1]; out_coef[2] = best[2];
    *out_count = best_count;
    return 0;
}

NK_REFINE_API int nk_catenary_fit(const double* s, const double* z, int64_t n,
                                  double a0, double b0, double d0,
                                  double f_scale, double a_lo, double a_hi,
                                  double b_lo, double b_hi, double d_lo, double d_hi,
                                  double* out_params, double* out_rms) {
    if (!s || !z || !out_params || !out_rms || n < 3 || f_scale <= 0.0)
        return -1;
    if (a_lo <= 0.0) a_lo = 0.2;
    if (a_hi <= a_lo) return -1;
    double a = clampd(a0, a_lo, a_hi);
    double b = clampd(b0, b_lo, b_hi);
    double d = clampd(d0, d_lo, d_hi);
    double cost = catenary_cost(s, z, n, a, b, d, f_scale);
    double lambda = 1e-3;
    for (int iter = 0; iter < 80; ++iter) {
        double H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        double g[3] = {0, 0, 0};
        const double inv_f2 = 1.0 / (f_scale * f_scale);
        for (int64_t i = 0; i < n; ++i) {
            double zz = 0.0, zp = 0.0, zpp = 0.0;
            eval_catenary(s[i], a, b, d, zz, zp, zpp);
            double u = clampd((s[i] - b) / a, -30.0, 30.0);
            double ch = std::cosh(u);
            double sh = std::sinh(u);
            double r = zz - z[i];
            double w = 1.0 / std::sqrt(1.0 + r * r * inv_f2);
            double j0 = (ch - 1.0) - u * sh;
            double j1 = -sh;
            double j2 = 1.0;
            double J[3] = {j0, j1, j2};
            for (int r0 = 0; r0 < 3; ++r0) {
                for (int c0 = 0; c0 < 3; ++c0) H[r0][c0] += w * J[r0] * J[c0];
                g[r0] += w * J[r0] * r;
            }
        }
        bool improved = false;
        for (int trial = 0; trial < 8; ++trial) {
            double M[3][3];
            for (int r0 = 0; r0 < 3; ++r0) {
                for (int c0 = 0; c0 < 3; ++c0) {
                    M[r0][c0] = H[r0][c0] + (r0 == c0
                        ? lambda * std::max(H[r0][c0], 1e-6) + 1e-12
                        : 0.0);
                }
            }
            double neg_g[3] = {-g[0], -g[1], -g[2]};
            double delta[3];
            if (!solve3(M, neg_g, delta)) { lambda *= 10.0; continue; }
            double na = clampd(a + delta[0], a_lo, a_hi);
            double nb = clampd(b + delta[1], b_lo, b_hi);
            double nd = clampd(d + delta[2], d_lo, d_hi);
            double new_cost = catenary_cost(s, z, n, na, nb, nd, f_scale);
            if (new_cost < cost) {
                a = na; b = nb; d = nd;
                cost = new_cost;
                lambda = std::max(1e-9, lambda * 0.3);
                improved = true;
                double step = std::fabs(delta[0]) + std::fabs(delta[1]) + std::fabs(delta[2]);
                if (step < 1e-10) iter = 1000;
                break;
            }
            lambda *= 5.0;
        }
        if (!improved && lambda > 1e8) break;
    }
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(d)) return -1;
    double sumsq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double zz = 0.0, zp = 0.0, zpp = 0.0;
        eval_catenary(s[i], a, b, d, zz, zp, zpp);
        double r = zz - z[i];
        sumsq += r * r;
    }
    out_params[0] = a; out_params[1] = b; out_params[2] = d;
    *out_rms = std::sqrt(sumsq / double(n));
    return 0;
}

NK_REFINE_API int nk_refine_version() { return 1; }

// ---------------------------------------------------------------------------
// Lattice tower kernels: deterministic PCA-guided RANSAC + TLS extraction of
// straight 3-D members, and batched point-to-segment distances.
// ---------------------------------------------------------------------------
namespace {

struct LineScore {
    int32_t count = 0;      // inliers in the contiguous run through the seed
    double lo = 0.0, hi = 0.0;
};

// Score the line (o, d): aligned linear points within tol, keeping only the
// contiguous run (gaps <= max_gap) that passes through t = 0.
LineScore score_line(const double* pts, const double* dirs, const uint8_t* use,
                     const std::vector<int32_t>& alive, const double* o,
                     const double* d, double tol, double cos_align,
                     double max_gap, std::vector<double>& t_buf,
                     std::vector<int32_t>* members) {
    t_buf.clear();
    std::vector<std::pair<double, int32_t>> hits;
    const double tol2 = tol * tol;
    const int64_t total = int64_t(alive.size());
    #pragma omp parallel num_threads(nk_team()) if(total >= 20000 && !omp_in_parallel())
    {
        std::vector<std::pair<double, int32_t>> mine;
        #pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < total; ++k) {
            const int32_t i = alive[size_t(k)];
            if (!use[i]) continue;
            const double* p = pts + int64_t(i) * 3;
            double rx = p[0] - o[0], ry = p[1] - o[1], rz = p[2] - o[2];
            double t = rx * d[0] + ry * d[1] + rz * d[2];
            double r2 = rx * rx + ry * ry + rz * rz - t * t;
            if (r2 > tol2) continue;
            const double* v = dirs + int64_t(i) * 3;
            if (std::fabs(v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) < cos_align) continue;
            mine.emplace_back(t, i);
        }
        #pragma omp critical
        hits.insert(hits.end(), mine.begin(), mine.end());
    }
    LineScore out;
    if (hits.size() < 2) return out;
    std::sort(hits.begin(), hits.end());
    // Run containing the hit nearest to the seed.
    size_t seed = 0;
    double best = std::fabs(hits[0].first);
    for (size_t k = 1; k < hits.size(); ++k)
        if (std::fabs(hits[k].first) < best) { best = std::fabs(hits[k].first); seed = k; }
    size_t a = seed, b = seed;
    while (a > 0 && hits[a].first - hits[a - 1].first <= max_gap) --a;
    while (b + 1 < hits.size() && hits[b + 1].first - hits[b].first <= max_gap) ++b;
    out.count = static_cast<int32_t>(b - a + 1);
    out.lo = hits[a].first;
    out.hi = hits[b].first;
    if (members) {
        members->clear();
        for (size_t k = a; k <= b; ++k) members->push_back(hits[k].second);
    }
    return out;
}

bool refit_members(const double* pts, const std::vector<int32_t>& members,
                   double* o, double* d) {
    if (members.size() < 2) return false;
    std::vector<double> local(members.size() * 3);
    std::vector<uint8_t> mask(members.size(), 1);
    for (size_t k = 0; k < members.size(); ++k)
        std::memcpy(&local[k * 3], pts + int64_t(members[k]) * 3, 3 * sizeof(double));
    return tls_line(local.data(), mask.data(), int64_t(members.size()), o, d);
}

}  // namespace

// pts/dirs: n x 3. use: points allowed to support a member. seeds: hypothesis
// point indices. out_seg: max_seg x 10 (p0, p1, rms, inliers, purity, length).
// out_label: segment id per point or -1. Returns the number of segments.
NK_REFINE_API int nk_extract_segments(const double* pts, const double* dirs,
                                      const uint8_t* use, int64_t n,
                                      const int32_t* seeds, int32_t n_seeds,
                                      double tol, double cos_align, double max_gap,
                                      double min_length, int32_t min_inliers,
                                      double min_purity, int32_t max_seg,
                                      double* out_seg, int32_t* out_label) {
    if (!pts || !dirs || !use || !seeds || !out_seg || !out_label || n <= 0 ||
        n > std::numeric_limits<int32_t>::max() || n_seeds < 0 || tol <= 0.0)
        return -1;
    std::vector<uint8_t> free_pt(use, use + n);
    // Only linear voxels can ever enter score_line. Keep original IDs and
    // order, and still use the full cloud for the purity test below.
    std::vector<int32_t> all;
    for (int64_t i = 0; i < n; ++i) {
        if (use[i]) all.push_back(int32_t(i));
        out_label[i] = -1;
    }
    std::vector<LineScore> first(static_cast<size_t>(n_seeds));
    #pragma omp parallel num_threads(nk_team())
    {
        std::vector<double> t_buf;
        #pragma omp for schedule(dynamic, 8)
        for (int32_t h = 0; h < n_seeds; ++h) {
            int32_t s = seeds[h];
            if (s < 0 || s >= n || !use[s]) continue;
            first[size_t(h)] = score_line(pts, dirs, free_pt.data(), all, pts + int64_t(s) * 3,
                                          dirs + int64_t(s) * 3, tol, cos_align, max_gap,
                                          t_buf, nullptr);
        }
    }
    // Lazy greedy: cached scores only decrease as points are consumed.
    std::vector<std::pair<int32_t, int32_t>> heap;  // (score, -hypothesis)
    for (int32_t h = 0; h < n_seeds; ++h)
        if (first[size_t(h)].count >= min_inliers) heap.emplace_back(first[size_t(h)].count, -h);
    std::make_heap(heap.begin(), heap.end());
    std::vector<double> t_buf;
    std::vector<int32_t> members;
    int32_t found = 0;
    while (!heap.empty() && found < max_seg) {
        std::pop_heap(heap.begin(), heap.end());
        int32_t h = -heap.back().second;
        heap.pop_back();
        int32_t s = seeds[h];
        if (!free_pt[size_t(s)]) continue;
        double o[3], d[3];
        for (int c = 0; c < 3; ++c) { o[c] = pts[int64_t(s) * 3 + c]; d[c] = dirs[int64_t(s) * 3 + c]; }
        LineScore sc = score_line(pts, dirs, free_pt.data(), all, o, d, tol, cos_align,
                                  max_gap, t_buf, &members);
        if (sc.count < min_inliers) continue;
        if (!heap.empty() && sc.count < heap.front().first) {
            heap.emplace_back(sc.count, -h);
            std::push_heap(heap.begin(), heap.end());
            continue;
        }
        // Total Least Squares refinement; keep it only when support does not drop.
        for (int pass = 0; pass < 2; ++pass) {
            double no[3], nd[3];
            if (!refit_members(pts, members, no, nd)) break;
            std::vector<int32_t> next;
            LineScore ns = score_line(pts, dirs, free_pt.data(), all, no, nd, tol,
                                      cos_align, max_gap, t_buf, &next);
            if (ns.count < sc.count) break;
            sc = ns;
            members.swap(next);
            for (int c = 0; c < 3; ++c) { o[c] = no[c]; d[c] = nd[c]; }
        }
        double length = sc.hi - sc.lo;
        if (length < min_length) continue;
        // Purity: a member is thin. A line cut through foliage has many returns
        // just outside the tolerance.
        int64_t core = 0, shell = 0;
        const double t2 = tol * tol, s2 = 9.0 * tol * tol;
        #pragma omp parallel for schedule(static) reduction(+:core,shell) if(n >= 20000) num_threads(nk_team())
        for (int64_t i = 0; i < n; ++i) {
            const double* p = pts + i * 3;
            double rx = p[0] - o[0], ry = p[1] - o[1], rz = p[2] - o[2];
            double t = rx * d[0] + ry * d[1] + rz * d[2];
            if (t < sc.lo || t > sc.hi) continue;
            double r2 = rx * rx + ry * ry + rz * rz - t * t;
            if (r2 <= t2) ++core;
            if (r2 <= s2) ++shell;
        }
        double purity = shell ? double(core) / double(shell) : 0.0;
        if (purity < min_purity) continue;
        double sum2 = 0.0;
        for (int32_t i : members) {
            const double* p = pts + int64_t(i) * 3;
            double rx = p[0] - o[0], ry = p[1] - o[1], rz = p[2] - o[2];
            double t = rx * d[0] + ry * d[1] + rz * d[2];
            sum2 += std::max(0.0, rx * rx + ry * ry + rz * rz - t * t);
            out_label[i] = found;
        }
        // Consume every free point of this member, aligned or not.
        #pragma omp parallel for schedule(static) if(n >= 20000) num_threads(nk_team())
        for (int64_t i = 0; i < n; ++i) {
            if (!free_pt[size_t(i)]) continue;
            const double* p = pts + i * 3;
            double rx = p[0] - o[0], ry = p[1] - o[1], rz = p[2] - o[2];
            double t = rx * d[0] + ry * d[1] + rz * d[2];
            if (t < sc.lo || t > sc.hi) continue;
            if (rx * rx + ry * ry + rz * rz - t * t <= t2) free_pt[size_t(i)] = 0;
        }
        double* row = out_seg + int64_t(found) * 10;
        for (int c = 0; c < 3; ++c) {
            row[c] = o[c] + d[c] * sc.lo;
            row[3 + c] = o[c] + d[c] * sc.hi;
        }
        row[6] = std::sqrt(sum2 / double(members.size()));
        row[7] = double(members.size());
        row[8] = purity;
        row[9] = length;
        ++found;
    }
    return found;
}

// Nearest and second-nearest finite 3-D segment for every point.
NK_REFINE_API int nk_point_segments(const double* pts, int64_t n,
                                    const double* seg, int32_t ns,
                                    int32_t* out_index, double* out_dist,
                                    double* out_second) {
    if (!pts || !seg || !out_index || !out_dist || !out_second || n < 0 || ns <= 0) return -1;
    #pragma omp parallel for schedule(static) if(n >= 2048) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) {
        const double* p = pts + i * 3;
        double best = std::numeric_limits<double>::infinity(), second = best;
        int32_t index = -1;
        for (int32_t s = 0; s < ns; ++s) {
            const double* a = seg + int64_t(s) * 6;
            double dx = a[3] - a[0], dy = a[4] - a[1], dz = a[5] - a[2];
            double rx = p[0] - a[0], ry = p[1] - a[1], rz = p[2] - a[2];
            double den = dx * dx + dy * dy + dz * dz;
            double t = den > 1e-18 ? clampd((rx * dx + ry * dy + rz * dz) / den, 0.0, 1.0) : 0.0;
            double ex = rx - t * dx, ey = ry - t * dy, ez = rz - t * dz;
            double r2 = ex * ex + ey * ey + ez * ez;
            if (r2 < best) { second = best; best = r2; index = s; }
            else if (r2 < second) second = r2;
        }
        out_index[i] = index;
        out_dist[i] = std::sqrt(best);
        out_second[i] = std::sqrt(second);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Below Surface: local TIN height under each ambiguous candidate. The caller
// supplies the neighbour indices; each row is independent.
namespace {

struct TinPoint { double x, y, z; };
struct TinTri { int a, b, c; };

inline double tin_orient(const TinPoint& a, const TinPoint& b, const TinPoint& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// d inside the circumcircle of the counter-clockwise triangle abc.
inline bool tin_in_circle(const TinPoint& a, const TinPoint& b, const TinPoint& c, const TinPoint& d) {
    const double ax = a.x - d.x, ay = a.y - d.y, bx = b.x - d.x, by = b.y - d.y;
    const double cx = c.x - d.x, cy = c.y - d.y;
    return (ax * ax + ay * ay) * (bx * cy - cx * by)
         - (bx * bx + by * by) * (ax * cy - cx * ay)
         + (cx * cx + cy * cy) * (ax * by - bx * ay) > 0.0;
}

// Bowyer-Watson; p[0..n) are the data, three enclosing vertices are appended.
void tin_delaunay(std::vector<TinPoint>& p, std::vector<TinTri>& tris,
                  std::vector<std::pair<int, int>>& edges, std::vector<TinTri>& keep) {
    const int n = int(p.size());
    double reach = 1.0;
    for (const auto& q : p) reach = std::max(reach, std::max(std::fabs(q.x), std::fabs(q.y)));
    reach *= 1.0e4;
    p.push_back({-reach, -reach, 0.0});
    p.push_back({ reach, -reach, 0.0});
    p.push_back({ 0.0,    reach, 0.0});
    tris.assign(1, {n, n + 1, n + 2});
    for (int i = 0; i < n; ++i) {
        edges.clear(); keep.clear();
        for (const auto& t : tris) {
            if (tin_in_circle(p[t.a], p[t.b], p[t.c], p[i])) {
                edges.push_back({t.a, t.b}); edges.push_back({t.b, t.c}); edges.push_back({t.c, t.a});
            } else keep.push_back(t);
        }
        // Cavity boundary: directed edges whose reverse is not also removed.
        for (size_t e = 0; e < edges.size(); ++e) {
            bool shared = false;
            for (size_t f = 0; f < edges.size() && !shared; ++f)
                shared = edges[f].first == edges[e].second && edges[f].second == edges[e].first;
            if (!shared) keep.push_back({edges[e].first, edges[e].second, i});
        }
        tris.swap(keep);
    }
}

// Least-squares plane z = a x + b y + c (minimum norm when points are collinear).
void tin_plane(const std::vector<TinPoint>& p, double& cx, double& cy, double coef[3]) {
    const double n = double(p.size());
    cx = cy = 0.0; double cz = 0.0;
    for (const auto& q : p) { cx += q.x; cy += q.y; cz += q.z; }
    cx /= n; cy /= n; cz /= n;
    double sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
    for (const auto& q : p) {
        const double x = q.x - cx, y = q.y - cy, z = q.z - cz;
        sxx += x * x; sxy += x * y; syy += y * y; sxz += x * z; syz += y * z;
    }
    const double det = sxx * syy - sxy * sxy, trace = sxx + syy;
    double a = 0.0, b = 0.0;
    if (det > 1e-12 * trace * trace) {
        a = (sxz * syy - syz * sxy) / det;
        b = (syz * sxx - sxz * sxy) / det;
    } else if (trace > 0.0) {
        double vx = sxx >= syy ? sxx : sxy, vy = sxx >= syy ? sxy : syy;
        const double len = std::sqrt(vx * vx + vy * vy);
        if (len > 0.0) {
            vx /= len; vy /= len;
            const double s = (vx * sxz + vy * syz) / trace;
            a = vx * s; b = vy * s;
        }
    }
    coef[0] = a; coef[1] = b; coef[2] = cz;
}

}  // namespace

NK_REFINE_API int nk_local_tin(int64_t n, const double* q, const int64_t* self_index,
                               const int64_t* ref_nb, int32_t k_ref, const double* ref, int64_t n_ref,
                               const int64_t* ctx_nb, int32_t k_ctx, const double* ctx,
                               const int64_t* ctx_index, int64_t n_ctx,
                               const double* z_ref, const double* threshold, double band_scale,
                               double max_edge, double* out) {
    if (!q || !self_index || !ref_nb || !ref || !ctx_nb || !ctx || !ctx_index || !z_ref || !threshold || !out) return -1;
    const double steep = std::cos(72.0 * kPi / 180.0);
    #pragma omp parallel num_threads(nk_team()) if(n >= 8192)
    {
        std::vector<TinPoint> rpts, pts, uniq;
        std::vector<TinTri> tris, keep;
        std::vector<std::pair<int, int>> edges;
        std::vector<std::pair<std::pair<long long, long long>, int>> order;
        #pragma omp for schedule(dynamic, 64)
        for (int64_t row = 0; row < n; ++row) {
            out[row] = std::numeric_limits<double>::quiet_NaN();
            if (!std::isfinite(z_ref[row])) continue;
            const double qx = q[row * 3], qy = q[row * 3 + 1];
            rpts.clear();
            for (int k = 0; k < k_ref; ++k) {
                const int64_t j = ref_nb[row * k_ref + k];
                if (j >= 0 && j < n_ref) rpts.push_back({ref[j * 3] - qx, ref[j * 3 + 1] - qy, ref[j * 3 + 2]});
            }
            if (rpts.size() < 3) continue;
            double cx, cy, coef[3];
            tin_plane(rpts, cx, cy, coef);
            const double band = std::max(band_scale * std::max(threshold[row], 0.05), 0.35);
            pts = rpts;
            for (int k = 0; k < k_ctx; ++k) {
                const int64_t j = ctx_nb[row * k_ctx + k];
                if (j < 0 || j >= n_ctx || ctx_index[j] == self_index[row]) continue;
                const TinPoint c{ctx[j * 3] - qx, ctx[j * 3 + 1] - qy, ctx[j * 3 + 2]};
                if (std::fabs(c.z - (coef[0] * (c.x - cx) + coef[1] * (c.y - cy) + coef[2])) <= band) pts.push_back(c);
            }
            if (pts.size() > 3) {  // one point per plan position, first occurrence kept
                order.clear();
                for (int i = 0; i < int(pts.size()); ++i)
                    order.push_back({{std::llround((pts[i].x + qx) * 1e9), std::llround((pts[i].y + qy) * 1e9)}, i});
                std::sort(order.begin(), order.end());
                std::vector<int> first;
                for (size_t i = 0; i < order.size(); ++i)
                    if (i == 0 || order[i].first != order[i - 1].first) first.push_back(order[i].second);
                if (first.size() >= 3) {
                    std::sort(first.begin(), first.end());
                    uniq.clear();
                    for (int i : first) uniq.push_back(pts[i]);
                    pts.swap(uniq);
                }
            }
            const int count = int(pts.size());
            if (count < 4) continue;
            tin_delaunay(pts, tris, edges, keep);
            const TinPoint origin{0.0, 0.0, 0.0};
            for (const auto& t : tris) {
                if (t.a >= count || t.b >= count || t.c >= count) continue;
                const TinPoint &a = pts[t.a], &b = pts[t.b], &c = pts[t.c];
                const double area = tin_orient(a, b, c);
                if (std::fabs(area) < 1e-12) continue;
                const double w0 = tin_orient(origin, b, c) / area, w1 = tin_orient(a, origin, c) / area;
                const double w2 = 1.0 - w0 - w1;
                if (std::min(w0, std::min(w1, w2)) < -1e-7) continue;
                const double e0 = std::hypot(a.x - b.x, a.y - b.y), e1 = std::hypot(b.x - c.x, b.y - c.y);
                const double e2 = std::hypot(c.x - a.x, c.y - a.y);
                const double longest = std::max(e0, std::max(e1, e2));
                if (longest > max_edge * 1.15 + 1e-9) break;
                const double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
                const double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
                const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len < 1e-12 || std::fabs(nz / len) < steep) break;
                const double span = std::max(a.z, std::max(b.z, c.z)) - std::min(a.z, std::min(b.z, c.z));
                if (span > std::max(2.0, 2.5 * longest)) break;
                out[row] = w0 * a.z + w1 * b.z + w2 * c.z;
                break;
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Pole column screening: for each seed, the number of height slices where its
// own 3x3 cells hold points and the ring 3-4 cells out holds no more.
// table/count: sorted (cell * 128 + slice) keys and their point counts.
NK_REFINE_API int nk_standing_clear(const int64_t* table, const int64_t* count, int64_t n_table,
                                    const int64_t* home, int64_t n_seeds, int32_t levels,
                                    int32_t* out_clear) {
    if (!table || !count || !home || !out_clear || levels <= 0 || levels > 512) return -1;
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nk_team())
    for (int64_t s = 0; s < n_seeds; ++s) {
        int64_t core[512] = {0}, around[512] = {0};
        for (int dx = -4; dx <= 4; ++dx) {
            for (int dy = -4; dy <= 4; ++dy) {
                const int away = std::max(std::abs(dx), std::abs(dy));
                if (away == 2) continue;  // leave a band for wide shafts
                const int64_t cell = (int64_t(uint64_t(home[s * 2] + dx) << 32)) + (home[s * 2 + 1] + dy);
                const int64_t first = cell * (levels > 128 ? 512 : 128);
                int64_t* into = away < 2 ? core : around;
                for (const int64_t* it = std::lower_bound(table, table + n_table, first);
                     it != table + n_table && *it < first + levels; ++it)
                    into[*it - first] += count[it - table];
            }
        }
        int32_t clear = 0;
        for (int l = 0; l < levels; ++l) clear += (core[l] >= 2 && around[l] <= core[l]) ? 1 : 0;
        out_clear[s] = clear;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// General helpers: parallel strip sort, sorted-cell range search, union-find.
namespace {
struct StripItem { int64_t strip; double y; int64_t index; };
inline bool strip_less(const StripItem& a, const StripItem& b) {
    if (a.strip != b.strip) return a.strip < b.strip;
    if (a.y != b.y) return a.y < b.y;
    return a.index < b.index;   // the same ties as a stable sort
}
inline int32_t root_of(std::vector<int32_t>& parent, int32_t i) {
    while (parent[size_t(i)] != i) {
        parent[size_t(i)] = parent[size_t(parent[size_t(i)])];
        i = parent[size_t(i)];
    }
    return i;
}
}  // namespace

// order = stable sort of (strip, y).
NK_REFINE_API int nk_strip_order(const int64_t* strip, const double* y, int64_t n, int64_t* out) {
    if (!strip || !y || !out || n < 0) return -1;
    std::vector<StripItem> items(static_cast<size_t>(n)), spare(static_cast<size_t>(n));
    #pragma omp parallel for schedule(static) if(n >= 50000) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) items[size_t(i)] = {strip[i], y[i], i};
    int parts = 1;
    while (parts * 2 <= nk_team() && n / (parts * 2) >= 20000) parts *= 2;
    std::vector<int64_t> edge(size_t(parts) + 1);
    for (int p = 0; p <= parts; ++p) edge[size_t(p)] = n * p / parts;
    #pragma omp parallel for schedule(static, 1) if(parts > 1) num_threads(nk_team())
    for (int p = 0; p < parts; ++p)
        std::sort(items.begin() + edge[size_t(p)], items.begin() + edge[size_t(p) + 1], strip_less);
    for (int width = 1; width < parts; width *= 2) {
        #pragma omp parallel for schedule(static, 1) num_threads(nk_team())
        for (int p = 0; p < parts; p += 2 * width)
            std::merge(items.begin() + edge[size_t(p)], items.begin() + edge[size_t(p + width)],
                       items.begin() + edge[size_t(p + width)], items.begin() + edge[size_t(p + 2 * width)],
                       spare.begin() + edge[size_t(p)], strip_less);
        items.swap(spare);
    }
    #pragma omp parallel for schedule(static) if(n >= 50000) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) out[i] = items[size_t(i)].index;
    return 0;
}

// hit[i] = 1 when any sorted key lies in [query[i]+offset-1, query[i]+offset+1].
NK_REFINE_API int nk_cells_near(const int64_t* sorted_keys, int64_t n_keys, const int64_t* query,
                                int64_t n, const int64_t* offsets, int32_t n_offsets, uint8_t* out) {
    if (!sorted_keys || !query || !offsets || !out || n < 0 || n_keys < 0) return -1;
    #pragma omp parallel for schedule(static, 4096) if(n >= 8192) num_threads(nk_team())
    for (int64_t i = 0; i < n; ++i) {
        uint8_t found = 0;
        for (int32_t k = 0; k < n_offsets && !found; ++k) {
            const int64_t low = query[i] + offsets[k] - 1;
            const int64_t* it = std::lower_bound(sorted_keys, sorted_keys + n_keys, low);
            found = (it != sorted_keys + n_keys && *it <= low + 2) ? 1 : 0;
        }
        out[i] = found;
    }
    return 0;
}

// Merge the pairs (a, b) into labels, where each label is the smallest member.
NK_REFINE_API int nk_merge_pairs(int64_t* labels, int64_t n, const int64_t* a, const int64_t* b, int64_t m) {
    if (!labels || !a || !b || n < 0 || n > std::numeric_limits<int32_t>::max()) return -1;
    std::vector<int32_t> parent(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) parent[size_t(i)] = int32_t(labels[i]);
    for (int64_t k = 0; k < m; ++k) {
        int32_t x = root_of(parent, int32_t(a[k])), y = root_of(parent, int32_t(b[k]));
        if (x == y) continue;
        if (x < y) parent[size_t(y)] = x; else parent[size_t(x)] = y;
    }
    for (int64_t i = 0; i < n; ++i) labels[i] = root_of(parent, int32_t(i));
    return 0;
}


// Same bilinear interpolation, half-to-even cell rounding and residual
// bounds as the Python/Numba SGF recovery pass. One writer per point.
namespace {
inline double sample_grid(const double* a, double x, double y, int w, int h) {
    int i = int(std::floor(x)), j = int(std::floor(y));
    const double u = x-i, v = y-j;
    const int left = std::max(0,std::min(i,w-1)), right = std::max(0,std::min(i+1,w-1));
    const double* lo = a + int64_t(std::max(0,std::min(j,h-1)))*w;
    const double* hi = a + int64_t(std::max(0,std::min(j+1,h-1)))*w;
    return (lo[left]*(1-u)+lo[right]*u)*(1-v)+(hi[left]*(1-u)+hi[right]*u)*v;
}
}
NK_REFINE_API void nk_sgf_recover(const double* xyz, int64_t n, double x0, double y0,
    double inv, const double* surf, const double* resid, const double* tol,
    double bound, const double* support, const uint8_t* island, int h, int w,
    uint8_t* ground, double high, double low, int workers) {
    #pragma omp parallel for schedule(static) num_threads(workers) if(n >= 16000)
    for (int64_t i=0;i<n;++i) {
        if (ground[i]) continue;
        const double x=(xyz[3*i]-x0)*inv-.5, y=(xyz[3*i+1]-y0)*inv-.5;
        const double r=xyz[3*i+2]-sample_grid(surf,x,y,w,h);
        if (r>high || r < -low) continue;
        const int cx=std::max(0,std::min(int(std::nearbyint(x)),w-1));
        const int cy=std::max(0,std::min(int(std::nearbyint(y)),h-1));
        const int64_t cell=int64_t(cy)*w+cx;
        if (island[cell] || support[cell]<3.) continue;
        const double shift=std::max(-bound,std::min(bound,sample_grid(resid,x,y,w,h)));
        if (std::abs(r-shift)<=sample_grid(tol,x,y,w,h)) ground[i]=1;
    }
}
