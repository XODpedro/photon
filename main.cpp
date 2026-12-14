// photon — a physically based path tracer in a single C++17 file.
//
// Features
//   * Unidirectional Monte Carlo path tracing with Russian roulette
//   * Next-event estimation: explicit area-light sampling with shadow rays
//   * Materials: Lambertian, metal (with roughness), dielectric (Fresnel/Schlick), emissive
//   * Primitives: spheres and triangles (axis-aligned quads built from two triangles)
//   * Bounding Volume Hierarchy built with the Surface Area Heuristic (SAH)
//   * Thin-lens camera with depth of field
//   * Multithreaded tile renderer (std::thread + atomic work queue)
//   * ACES filmic tone mapping + gamma, writes binary PPM
//
// Build:  g++ -std=c++17 -O3 -march=native -pthread main.cpp -o photon
// Run:    ./photon [width] [samples_per_pixel] [output.ppm]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ----------------------------------------------------------------------------
// Math
// ----------------------------------------------------------------------------
struct Vec3 {
    double x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) { return v / length(v); }
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2 * dot(v, n)); }
inline double maxc(const Vec3& v) { return std::max(v.x, std::max(v.y, v.z)); }

struct Ray {
    Vec3 o, d, inv;
    Ray(const Vec3& o_, const Vec3& d_) : o(o_), d(d_), inv(1.0 / d_.x, 1.0 / d_.y, 1.0 / d_.z) {}
    Vec3 at(double t) const { return o + d * t; }
};

// Fast per-thread PRNG (xoshiro-like via splitmix seeding through std::mt19937_64 is slower)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1e-4;

// Cosine-weighted hemisphere sample around normal n (pdf = cos/pi)
Vec3 cosineSample(const Vec3& n, Rng& rng) {
    double r1 = 2 * kPi * rng.uniform(), r2 = rng.uniform(), r2s = std::sqrt(r2);
    Vec3 w = n, u = normalize(cross(std::fabs(w.x) > 0.1 ? Vec3(0, 1, 0) : Vec3(1, 0, 0), w)), v = cross(w, u);
    return normalize(u * (std::cos(r1) * r2s) + v * (std::sin(r1) * r2s) + w * std::sqrt(1 - r2));
}
Vec3 randomInUnitSphere(Rng& rng) {
    for (;;) {
        Vec3 p(2 * rng.uniform() - 1, 2 * rng.uniform() - 1, 2 * rng.uniform() - 1);
        if (dot(p, p) < 1) return p;
    }
}

// ----------------------------------------------------------------------------
// Materials
// ----------------------------------------------------------------------------
enum class MatType { Diffuse, Metal, Glass, Light };
struct Material {
    MatType type;
    Vec3 albedo;          // reflectance / tint
    Vec3 emission;        // for lights
    double roughness = 0; // for metal
    double ior = 1.5;     // for glass
};

// ----------------------------------------------------------------------------
// Geometry
// ----------------------------------------------------------------------------
struct Hit {
    double t;
    Vec3 p, n;
    bool frontFace;
    int material;
};

struct AABB {
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    void expand(const AABB& b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
    void expand(const Vec3& p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    Vec3 centroid() const { return (lo + hi) * 0.5; }
    double area() const {
        Vec3 e = hi - lo;
        if (e.x < 0) return 0;
        return 2 * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
    bool hit(const Ray& r, double tmin, double tmax) const {
        for (int a = 0; a < 3; ++a) {
            double t0 = (lo[a] - r.o[a]) * r.inv[a], t1 = (hi[a] - r.o[a]) * r.inv[a];
            if (t0 > t1) std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            if (tmax <= tmin) return false;
        }
        return true;
    }
};

struct Primitive {
    enum Kind { Sphere, Triangle } kind;
    Vec3 a, b, c;  // sphere: a = center, b.x = radius; triangle: vertices
    int material;

    AABB bounds() const {
        AABB box;
        if (kind == Sphere) {
            Vec3 r(b.x, b.x, b.x);
            box.lo = a - r; box.hi = a + r;
        } else {
            box.expand(a); box.expand(b); box.expand(c);
            box.lo = box.lo - Vec3(kEps, kEps, kEps); box.hi = box.hi + Vec3(kEps, kEps, kEps);
        }
        return box;
    }

    bool intersect(const Ray& r, double tmin, double tmax, Hit& h) const {
        if (kind == Sphere) {
            Vec3 oc = r.o - a;
            double bb = dot(oc, r.d), cc = dot(oc, oc) - b.x * b.x, disc = bb * bb - cc;
            if (disc < 0) return false;
            double s = std::sqrt(disc), t = -bb - s;
            if (t < tmin || t > tmax) { t = -bb + s; if (t < tmin || t > tmax) return false; }
            h.t = t; h.p = r.at(t);
            Vec3 outward = (h.p - a) / b.x;
            h.frontFace = dot(r.d, outward) < 0;
            h.n = h.frontFace ? outward : -outward;
            h.material = material;
            return true;
        }
        // Möller–Trumbore
        Vec3 e1 = b - a, e2 = c - a, pv = cross(r.d, e2);
        double det = dot(e1, pv);
        if (std::fabs(det) < 1e-12) return false;
        double inv = 1.0 / det;
        Vec3 tv = r.o - a;
        double u = dot(tv, pv) * inv;
        if (u < 0 || u > 1) return false;
        Vec3 qv = cross(tv, e1);
        double v = dot(r.d, qv) * inv;
        if (v < 0 || u + v > 1) return false;
        double t = dot(e2, qv) * inv;
        if (t < tmin || t > tmax) return false;
        h.t = t; h.p = r.at(t);
        Vec3 outward = normalize(cross(e1, e2));
        h.frontFace = dot(r.d, outward) < 0;
        h.n = h.frontFace ? outward : -outward;
        h.material = material;
        return true;
    }
};

// ----------------------------------------------------------------------------
// BVH (SAH, binned) — flattened into an array for cache-friendly traversal
// ----------------------------------------------------------------------------
class BVH {
  public:
    struct Node {
        AABB box;
        int left = -1, right = -1;  // children (interior)
        int start = 0, count = 0;   // primitive range (leaf)
    };

    explicit BVH(std::vector<Primitive>& prims) : prims_(prims) {
        idx_.resize(prims.size());
        for (size_t i = 0; i < idx_.size(); ++i) idx_[i] = (int)i;
        nodes_.reserve(prims.size() * 2);
        build(0, (int)prims.size());
        std::vector<Primitive> ordered;
        ordered.reserve(prims.size());
        for (int i : idx_) ordered.push_back(prims[i]);
        prims = ordered;
    }

    bool intersect(const Ray& r, double tmin, double tmax, Hit& best) const {
        int stack[64], sp = 0;
        stack[sp++] = 0;
        bool any = false;
        while (sp) {
            const Node& n = nodes_[stack[--sp]];
            if (!n.box.hit(r, tmin, tmax)) continue;
            if (n.count) {
                for (int i = n.start; i < n.start + n.count; ++i) {
                    Hit h;
                    if (prims_[i].intersect(r, tmin, tmax, h)) { tmax = h.t; best = h; any = true; }
                }
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
        return any;
    }

    size_t nodeCount() const { return nodes_.size(); }

  private:
    std::vector<Primitive>& prims_;
    std::vector<int> idx_;
    std::vector<Node> nodes_;

    int build(int start, int end) {
        int id = (int)nodes_.size();
        nodes_.push_back({});
        AABB box, cbox;
        for (int i = start; i < end; ++i) {
            AABB b = prims_[idx_[i]].bounds();
            box.expand(b);
            cbox.expand(b.centroid());
        }
        nodes_[id].box = box;
        int n = end - start;
        if (n <= 2) { nodes_[id].start = start; nodes_[id].count = n; return id; }

        // Binned SAH over the 3 axes
        constexpr int B = 12;
        double bestCost = 1e30;
        int bestAxis = -1, bestSplit = -1;
        for (int axis = 0; axis < 3; ++axis) {
            double lo = cbox.lo[axis], ext = cbox.hi[axis] - lo;
            if (ext < 1e-12) continue;
            AABB bins[B];
            int counts[B] = {0};
            for (int i = start; i < end; ++i) {
                AABB b = prims_[idx_[i]].bounds();
                int k = std::min(B - 1, (int)(B * (b.centroid()[axis] - lo) / ext));
                counts[k]++;
                bins[k].expand(b);
            }
            for (int s = 1; s < B; ++s) {
                AABB L, R; int nl = 0, nr = 0;
                for (int k = 0; k < s; ++k) if (counts[k]) { L.expand(bins[k]); nl += counts[k]; }
                for (int k = s; k < B; ++k) if (counts[k]) { R.expand(bins[k]); nr += counts[k]; }
                if (!nl || !nr) continue;
                double cost = 0.125 + (L.area() * nl + R.area() * nr) / box.area();
                if (cost < bestCost) { bestCost = cost; bestAxis = axis; bestSplit = s; }
            }
        }
        if (bestAxis < 0 || bestCost >= n) { nodes_[id].start = start; nodes_[id].count = n; return id; }

        double lo = cbox.lo[bestAxis], ext = cbox.hi[bestAxis] - lo;
        int* mid = std::partition(&idx_[start], &idx_[0] + end, [&](int i) {
            int k = std::min(B - 1, (int)(B * (prims_[i].bounds().centroid()[bestAxis] - lo) / ext));
            return k < bestSplit;
        });
        int m = (int)(mid - &idx_[0]);
        int l = build(start, m);
        int r = build(m, end);
        nodes_[id].left = l;
        nodes_[id].right = r;
        return id;
    }
};

// ----------------------------------------------------------------------------
// Scene
// ----------------------------------------------------------------------------
struct Scene {
    std::vector<Material> materials;
    std::vector<Primitive> prims;
    std::unique_ptr<BVH> bvh;
    Vec3 skyTop{0.0, 0.0, 0.0}, skyBottom{0.0, 0.0, 0.0};
    struct QuadLight { Vec3 p, u, v, n; double area; int material; };
    std::vector<QuadLight> lights;

    int addMaterial(const Material& m) { materials.push_back(m); return (int)materials.size() - 1; }
    void sphere(const Vec3& c, double r, int m) { prims.push_back({Primitive::Sphere, c, {r, 0, 0}, {}, m}); }
    void tri(const Vec3& a, const Vec3& b, const Vec3& c, int m) { prims.push_back({Primitive::Triangle, a, b, c, m}); }
    void quad(const Vec3& p, const Vec3& u, const Vec3& v, int m) { tri(p, p + u, p + u + v, m); tri(p, p + u + v, p + v, m); }
    void quadLight(const Vec3& p, const Vec3& u, const Vec3& v, int m) {
        quad(p, u, v, m);
        Vec3 c = cross(u, v);
        lights.push_back({p, u, v, normalize(c), length(c), m});
    }
    void build() { bvh = std::make_unique<BVH>(prims); }

    Vec3 sky(const Vec3& d) const {
        double t = 0.5 * (d.y + 1);
        return skyBottom * (1 - t) + skyTop * t;
    }
};

// A Cornell-box-style room with a glass sphere, a brushed-metal sphere,
// a tall diffuse block and a field of small coloured spheres.
Scene buildScene() {
    Scene s;
    int white = s.addMaterial({MatType::Diffuse, {0.73, 0.73, 0.73}, {}});
    int red   = s.addMaterial({MatType::Diffuse, {0.65, 0.05, 0.05}, {}});
    int green = s.addMaterial({MatType::Diffuse, {0.12, 0.45, 0.15}, {}});
    int light = s.addMaterial({MatType::Light, {}, {17, 15, 12}});
    int glass = s.addMaterial({MatType::Glass, {1, 1, 1}, {}, 0, 1.5});
    int gold  = s.addMaterial({MatType::Metal, {0.95, 0.72, 0.35}, {}, 0.08});
    int chrome= s.addMaterial({MatType::Metal, {0.9, 0.9, 0.92}, {}, 0.0});

    const double L = 555;
    s.quad({L, 0, 0}, {0, L, 0}, {0, 0, L}, green);   // right wall
    s.quad({0, 0, 0}, {0, 0, L}, {0, L, 0}, red);     // left wall
    s.quad({0, 0, 0}, {L, 0, 0}, {0, 0, L}, white);   // floor
    s.quad({0, L, 0}, {0, 0, L}, {L, 0, 0}, white);   // ceiling
    s.quad({0, 0, L}, {0, L, 0}, {L, 0, 0}, white);   // back wall
    s.quadLight({213, L - 1, 227}, {0, 0, 105}, {130, 0, 0}, light);

    // Tall box (rotated) built from quads
    auto box = [&](Vec3 base, double w, double h, double d, double angleDeg, int m) {
        double a = angleDeg * kPi / 180, c = std::cos(a), sn = std::sin(a);
        auto rot = [&](Vec3 p) { return Vec3(c * p.x + sn * p.z, p.y, -sn * p.x + c * p.z) + base; };
        Vec3 P[8] = {rot({0, 0, 0}), rot({w, 0, 0}), rot({w, 0, d}), rot({0, 0, d}),
                     rot({0, h, 0}), rot({w, h, 0}), rot({w, h, d}), rot({0, h, d})};
        int F[6][4] = {{0, 1, 2, 3}, {4, 7, 6, 5}, {0, 4, 5, 1}, {1, 5, 6, 2}, {2, 6, 7, 3}, {3, 7, 4, 0}};
        for (auto& f : F) { s.tri(P[f[0]], P[f[1]], P[f[2]], m); s.tri(P[f[0]], P[f[2]], P[f[3]], m); }
    };
    box({265, 0, 295}, 165, 330, 165, 15, white);

    s.sphere({190, 90, 190}, 90, glass);
    s.sphere({400, 400, 200}, 60, gold);  // floating gold sphere
    s.sphere({120, 40, 420}, 40, chrome);

    // Field of small spheres with random materials (deterministic seed)
    Rng rng(42);
    for (int i = 0; i < 40; ++i) {
        Vec3 c(60 + rng.uniform() * 435, 12, 40 + rng.uniform() * 150);
        Vec3 col(0.2 + 0.8 * rng.uniform(), 0.2 + 0.8 * rng.uniform(), 0.2 + 0.8 * rng.uniform());
        double pick = rng.uniform();
        int m = pick < 0.6 ? s.addMaterial({MatType::Diffuse, col, {}})
              : pick < 0.85 ? s.addMaterial({MatType::Metal, col, {}, 0.2 * rng.uniform()})
                            : glass;
        s.sphere(c, 12, m);
    }
    s.build();
    return s;
}

// ----------------------------------------------------------------------------
// Camera (thin lens)
// ----------------------------------------------------------------------------
struct Camera {
    Vec3 origin, lowerLeft, horiz, vert, u, v, w;
    double lensRadius;
    Camera(Vec3 from, Vec3 at, Vec3 up, double vfovDeg, double aspect, double aperture, double focusDist) {
        double h = std::tan(vfovDeg * kPi / 360);
        double vh = 2 * h, vw = aspect * vh;
        w = normalize(from - at); u = normalize(cross(up, w)); v = cross(w, u);
        origin = from;
        horiz = u * (vw * focusDist); vert = v * (vh * focusDist);
        lowerLeft = origin - horiz / 2 - vert / 2 - w * focusDist;
        lensRadius = aperture / 2;
    }
    Ray ray(double s, double t, Rng& rng) const {
        Vec3 rd;
        do { rd = Vec3(2 * rng.uniform() - 1, 2 * rng.uniform() - 1, 0); } while (dot(rd, rd) >= 1);
        rd = rd * lensRadius;
        Vec3 off = u * rd.x + v * rd.y;
        return Ray(origin + off, normalize(lowerLeft + horiz * s + vert * t - origin - off));
    }
};

// ----------------------------------------------------------------------------
// Integrator
// ----------------------------------------------------------------------------
double schlick(double cosine, double ior) {
    double r0 = (1 - ior) / (1 + ior);
    r0 *= r0;
    return r0 + (1 - r0) * std::pow(1 - cosine, 5);
}

// Direct lighting at a diffuse point: pick a light, sample a point on it uniformly by area,
// and convert the area pdf to solid angle (cos_l / r^2). Lambertian BRDF = albedo / pi.
Vec3 sampleDirect(const Scene& scene, const Hit& h, const Vec3& albedo, Rng& rng) {
    if (scene.lights.empty()) return {0, 0, 0};
    int li = std::min((int)scene.lights.size() - 1, (int)(rng.uniform() * scene.lights.size()));
    const auto& L = scene.lights[li];
    Vec3 q = L.p + L.u * rng.uniform() + L.v * rng.uniform();
    Vec3 toL = q - h.p;
    double dist2 = dot(toL, toL), dist = std::sqrt(dist2);
    Vec3 wi = toL / dist;
    double cosS = dot(h.n, wi), cosL = std::fabs(dot(L.n, wi));
    if (cosS <= 0 || cosL <= 0) return {0, 0, 0};
    Hit sh;
    Ray shadow(h.p + h.n * kEps, wi);
    if (scene.bvh->intersect(shadow, kEps, dist - 1e-2, sh)) return {0, 0, 0};
    double weight = cosS * cosL * L.area * scene.lights.size() / (dist2 * kPi);
    return scene.materials[L.material].emission * albedo * weight;
}

Vec3 trace(const Scene& scene, Ray ray, Rng& rng, int maxDepth = 12) {
    Vec3 radiance(0, 0, 0), throughput(1, 1, 1);
    bool countEmission = true;  // false right after a diffuse bounce (light already sampled by NEE)
    for (int depth = 0; depth < maxDepth; ++depth) {
        Hit h;
        if (!scene.bvh->intersect(ray, kEps, 1e30, h)) { radiance += throughput * scene.sky(ray.d); break; }
        const Material& m = scene.materials[h.material];

        if (m.type == MatType::Light) {
            if (countEmission) radiance += throughput * m.emission;  // two-sided area light
            break;
        }

        Vec3 dir;
        if (m.type == MatType::Diffuse) {
            radiance += throughput * sampleDirect(scene, h, m.albedo, rng);
            dir = cosineSample(h.n, rng);  // cosine pdf cancels the BRDF cos term
            throughput = throughput * m.albedo;
            countEmission = false;
        } else if (m.type == MatType::Metal) {
            dir = normalize(reflect(ray.d, h.n) + randomInUnitSphere(rng) * m.roughness);
            if (dot(dir, h.n) <= 0) break;
            throughput = throughput * m.albedo;
            countEmission = true;
        } else {  // Glass
            double eta = h.frontFace ? 1.0 / m.ior : m.ior;
            double cosT = std::min(dot(-ray.d, h.n), 1.0), sinT = std::sqrt(1 - cosT * cosT);
            if (eta * sinT > 1 || rng.uniform() < schlick(cosT, eta)) {
                dir = reflect(ray.d, h.n);
            } else {
                Vec3 perp = (ray.d + h.n * cosT) * eta;
                Vec3 par = h.n * -std::sqrt(std::fabs(1 - dot(perp, perp)));
                dir = normalize(perp + par);
            }
            throughput = throughput * m.albedo;
            countEmission = true;
        }

        // Russian roulette after a few bounces keeps the estimator unbiased
        if (depth > 3) {
            double p = std::min(0.95, maxc(throughput));
            if (rng.uniform() > p) break;
            throughput = throughput / p;
        }
        ray = Ray(h.p + dir * kEps, dir);
    }
    return radiance;
}

// ACES filmic approximation (Narkowicz 2015)
Vec3 aces(Vec3 x) {
    auto f = [](double v) { return std::clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0); };
    return {f(x.x), f(x.y), f(x.z)};
}

int main(int argc, char** argv) {
    int width = argc > 1 ? std::stoi(argv[1]) : 600;
    int spp = argc > 2 ? std::stoi(argv[2]) : 64;
    std::string out = argc > 3 ? argv[3] : "render.ppm";
    int height = width;  // square, like the classic Cornell box

    auto t0 = std::chrono::steady_clock::now();
    Scene scene = buildScene();
    Camera cam({278, 278, -800}, {278, 278, 0}, {0, 1, 0}, 40, double(width) / height, 6.0, 900);

    std::vector<Vec3> fb(width * height);
    constexpr int T = 16;  // tile size
    int tilesX = (width + T - 1) / T, tilesY = (height + T - 1) / T, tiles = tilesX * tilesY;
    std::atomic<int> nextTile{0}, done{0};

    auto worker = [&](int id) {
        for (int tile; (tile = nextTile.fetch_add(1)) < tiles;) {
            int tx = (tile % tilesX) * T, ty = (tile / tilesX) * T;
            Rng rng(uint64_t(tile) * 7919 + id);
            for (int y = ty; y < std::min(ty + T, height); ++y)
                for (int x = tx; x < std::min(tx + T, width); ++x) {
                    Vec3 c(0, 0, 0);
                    for (int s = 0; s < spp; ++s) {
                        double u = (x + rng.uniform()) / width, v = (y + rng.uniform()) / height;
                        Vec3 l = trace(scene, cam.ray(1 - u, v, rng), rng);
                        if (l.x == l.x && l.y == l.y && l.z == l.z) c += vmin(l, Vec3(12, 12, 12)); // NaN + firefly guard
                    }
                    fb[(height - 1 - y) * width + x] = c / spp;
                }
            int d = ++done;
            if (id == 0) std::fprintf(stderr, "\r%5.1f%%", 100.0 * d / tiles);
        }
    };
    unsigned nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nThreads; ++i) pool.emplace_back(worker, (int)i);
    for (auto& t : pool) t.join();

    FILE* f = std::fopen(out.c_str(), "wb");
    std::fprintf(f, "P6\n%d %d\n255\n", width, height);
    for (const Vec3& c : fb) {
        Vec3 m = aces(c * 0.6);
        unsigned char px[3] = {(unsigned char)(255 * std::pow(m.x, 1 / 2.2)), (unsigned char)(255 * std::pow(m.y, 1 / 2.2)),
                               (unsigned char)(255 * std::pow(m.z, 1 / 2.2))};
        std::fwrite(px, 1, 3, f);
    }
    std::fclose(f);

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "\rRendered %dx%d @ %d spp, %zu primitives, %zu BVH nodes, %u threads in %.1fs -> %s\n", width,
                 height, spp, scene.prims.size(), scene.bvh->nodeCount(), nThreads, secs, out.c_str());
    return 0;
}
