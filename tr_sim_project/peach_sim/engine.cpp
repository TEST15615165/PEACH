// Peach (momo-01) 3D fixed-step character physics simulator.
// Coordinate system: +X right, +Y forward, +Z up.
//
// Loads the compact PCM1 collision map produced by export_map.py and simulates
// a capsule character with acceleration, gravity, jump / double jump, dash,
// slide, SHU transformation (infinite dash), 8-direction camera-relative
// movement and triangle-mesh collision.
//
// Build:  python setup.py build_ext --inplace
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static constexpr float PI = 3.14159265358979323846f;
static constexpr float BIG = 1e30f;

// ---------------------------------------------------------------------------
// math
// ---------------------------------------------------------------------------
struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float X, float Y, float Z) : x(X), y(Y), z(Z) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};

static inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
static inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-9f ? v * (1.0f / l) : Vec3(0, 0, 0);
}
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static Vec3 closest_point_triangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        float v = d1 / (d1 - d3);
        return a + ab * v;
    }
    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        float w = d2 / (d2 - d6);
        return a + ac * w;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom, w = vc * denom;
    return a + ab * v + ac * w;
}

static float closest_seg_seg(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2,
                             Vec3& c1, Vec3& c2) {
    Vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    const float EPS = 1e-8f;
    float s, t;
    if (a <= EPS && e <= EPS) { c1 = p1; c2 = p2; return length(c1 - c2); }
    if (a <= EPS) { s = 0; t = clampf(f / e, 0, 1); }
    else {
        float c = dot(d1, r);
        if (e <= EPS) { t = 0; s = clampf(-c / a, 0, 1); }
        else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom != 0) ? clampf((b * f - c * e) / denom, 0, 1) : 0;
            t = (b * s + f) / e;
            if (t < 0) { t = 0; s = clampf(-c / a, 0, 1); }
            else if (t > 1) { t = 1; s = clampf((b - c) / a, 0, 1); }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
    return length(c1 - c2);
}

// ---------------------------------------------------------------------------
// map
// ---------------------------------------------------------------------------
struct Triangle {
    Vec3 a, b, c;
    Vec3 n;
    int flag = 0;
};

struct Checkpoint {
    Vec3 pos;
    float ground_z = 0;
};

struct BvhNode {
    Vec3 lo, hi;
    int left = -1, right = -1;
    int start = 0, count = 0;
    bool leaf() const { return left < 0 && right < 0; }
};

struct RayHit {
    bool hit = false;
    float t = BIG;
    int tri = -1;
};

// ---------------------------------------------------------------------------
// tunable configuration
// ---------------------------------------------------------------------------
struct Config {
    float gravity = 11000.0f;
    float max_fall_speed = 16000.0f;

    float radius = 90.0f;
    float height = 320.0f;
    float slide_height = 170.0f;

    float max_speed = 4200.0f;
    float ground_accel = 26000.0f;
    float air_accel = 9000.0f;
    float ground_friction = 11.0f;
    float air_drag = 0.35f;
    float turn_rate = 18.0f;  // rad/s

    float jump_speed = 3000.0f;
    float double_jump_speed = 2800.0f;
    int max_jumps = 2;

    float dash_speed = 9000.0f;
    float dash_duration = 0.18f;
    float dash_cooldown = 0.85f;

    // dash jump / dash jump 2 (jump during a dash, then a timed second jump)
    float dash_jump_speed = 3150.0f;
    float dash_jump_horizontal_mult = 1.00f;
    float dash_jump2_speed = 3000.0f;
    float dash_jump2_horizontal_mult = 1.10f;
    float dash_jump2_window = 0.55f;       // time after dash jump to chain jump 2
    float dash_jump_momentum_time = 0.55f; // keep dash momentum after jumping
    float dash_jump_air_drag = 0.10f;      // reduced air drag during momentum

    float slide_min_speed = 5600.0f;
    float slide_duration = 0.70f;
    float slide_friction = 2.2f;

    // dash gauge / SHU transformation
    float dash_gauge_max = 100.0f;
    float dash_gauge_cost = 25.0f;
    float dash_gauge_regen = 15.0f;       // per second, while not dashing
    float shu_gauge_max = 100.0f;
    float shu_charge_run = 9.0f;          // per second while running on ground
    float shu_charge_dash = 15.0f;        // per normal dash
    float shu_charge_land = 10.0f;        // per landing
    float shu_charge_slide = 10.0f;       // per slide start
    float shu_duration = 7.0f;            // seconds
    float shu_dash_cooldown = 0.05f;      // near-continuous dash while transformed
    float shu_speed_mult = 1.15f;
    float shu_accel_mult = 1.20f;
    float shu_dash_speed_mult = 1.05f;
    float shu_friction_mult = 0.35f;

    float step_height = 130.0f;
    float snap_distance = 220.0f;
    float max_slope_deg = 55.0f;

    float fixed_dt = 1.0f / 240.0f;
    float checkpoint_radius = 3000.0f;
    float finish_radius = 3200.0f;
};

// ---------------------------------------------------------------------------
// simulator
// ---------------------------------------------------------------------------
class PeachSim {
public:
    Config cfg;

    PeachSim(const std::string& map_path) { load(map_path); reset(); }

    void load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open map: " + path);
        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "PCM1", 4) != 0) {
            std::fclose(f);
            throw std::runtime_error("bad PCM1 magic: " + path);
        }
        uint32_t version = 0, n_tri = 0, n_cp = 0;
        read_u32(f, version);
        read_u32(f, n_tri);
        read_u32(f, n_cp);
        float bounds[6];
        read_f32(f, bounds, 6);
        bounds_min_ = Vec3(bounds[0], bounds[1], bounds[2]);
        bounds_max_ = Vec3(bounds[3], bounds[4], bounds[5]);
        float sp[3], fi[3];
        read_f32(f, sp, 3);
        read_f32(f, fi, 3);
        spawn_ = Vec3(sp[0], sp[1], sp[2]);
        finish_ = Vec3(fi[0], fi[1], fi[2]);
        read_f32(f, &spawn_yaw_, 1);
        read_f32(f, &finish_ground_, 1);

        checkpoints_.resize(n_cp);
        for (uint32_t i = 0; i < n_cp; ++i) {
            float p[3];
            read_f32(f, p, 3);
            checkpoints_[i].pos = Vec3(p[0], p[1], p[2]);
            read_f32(f, &checkpoints_[i].ground_z, 1);
        }
        tris_.resize(n_tri);
        for (uint32_t i = 0; i < n_tri; ++i) {
            int32_t flag;
            float v[12];
            if (std::fread(&flag, 4, 1, f) != 1) { std::fclose(f); throw std::runtime_error("truncated triangles"); }
            read_f32(f, v, 12);
            Triangle& t = tris_[i];
            t.flag = flag;
            t.a = Vec3(v[0], v[1], v[2]);
            t.b = Vec3(v[3], v[4], v[5]);
            t.c = Vec3(v[6], v[7], v[8]);
            t.n = Vec3(v[9], v[10], v[11]);
        }
        std::fclose(f);
        build_bvh();
    }

    void reset() {
        pos_ = spawn_;
        vel_ = Vec3(0, 0, 0);
        yaw_ = spawn_yaw_;
        on_ground_ = false;
        jumps_ = 0;
        dash_time_ = 0;
        dash_cd_ = 0;
        slide_time_ = 0;
        dash_gauge_ = cfg.dash_gauge_max;
        shu_gauge_ = 0;
        shu_time_ = 0;
        dash_jump_stage_ = 0;
        dash_jump_time_ = 0.0f;
        dash_jump_momentum_ = 0.0f;
        dash_jump_speed_ = 0.0f;
        air_time_ = 0;
        next_cp_ = checkpoints_.empty() ? 0 : 1;  // cp0 is the start line
        cp_count_ = checkpoints_.empty() ? 0 : 1;
        finished_ = false;
        race_time_ = 0;
        finish_time_ = -1;
        sim_time_ = 0;
    }

    void step(float move_x, float move_y, float cam_yaw, bool jump, bool dash, bool slide,
              bool shu, float dt) {
        if (dt <= 0) return;
        int steps = (int)std::ceil(dt / cfg.fixed_dt);
        if (steps < 1) steps = 1;
        if (steps > 2000) steps = 2000;
        float h = dt / (float)steps;
        bool first = true;
        for (int i = 0; i < steps; ++i) {
            substep(move_x, move_y, cam_yaw, first && jump, first && dash,
                    first && slide, first && shu, h);
            first = false;
        }
        update_triggers();
    }

    void step_fixed(float move_x, float move_y, float cam_yaw, bool jump, bool dash,
                    bool slide, bool shu) {
        step(move_x, move_y, cam_yaw, jump, dash, slide, shu, cfg.fixed_dt);
    }

    // -- state access -------------------------------------------------------
    Vec3 position() const { return pos_; }
    Vec3 velocity() const { return vel_; }
    float yaw() const { return yaw_; }
    bool on_ground() const { return on_ground_; }
    int jumps() const { return jumps_; }
    int next_checkpoint() const { return next_cp_; }
    int checkpoints_passed() const { return cp_count_; }
    bool finished() const { return finished_; }
    float race_time() const { return race_time_; }
    float finish_time() const { return finish_time_; }
    float dash_gauge() const { return dash_gauge_; }
    float shu_gauge() const { return shu_gauge_; }
    float shu_time() const { return shu_time_; }
    bool is_shu() const { return shu_time_ > 0.0f; }
    bool shu_ready() const { return shu_time_ <= 0.0f && shu_gauge_ >= cfg.shu_gauge_max; }
    int dash_jump_stage() const { return dash_jump_stage_; }
    float dash_jump_time() const { return dash_jump_time_; }
    bool dash_jump_ready() const {
        return dash_jump_stage_ == 1 && dash_jump_time_ <= cfg.dash_jump2_window
               && jumps_ < cfg.max_jumps;
    }

    const std::vector<Checkpoint>& checkpoints() const { return checkpoints_; }
    Vec3 spawn() const { return spawn_; }
    Vec3 finish() const { return finish_; }
    float spawn_yaw() const { return spawn_yaw_; }

    std::string anim_state() const {
        if (!on_ground_ && dash_jump_stage_ >= 2) return "dash_jump_2";
        if (!on_ground_ && dash_jump_stage_ == 1) return "dash_jump";
        if (shu_time_ > 0) return dash_time_ > 0 ? "shu_dash_loop" : "shu_loop";
        if (slide_time_ > 0 && on_ground_) return "slide_loop";
        if (dash_time_ > 0) return "dash_loop";
        if (!on_ground_) {
            if (vel_.z > 200.0f) return jumps_ >= 2 ? "jump_2nd" : "jump";
            return jumps_ >= 2 ? "jump_fw_loop" : "fall";
        }
        float sp = std::hypot(vel_.x, vel_.y);
        if (sp > 200.0f) return "run_loop1";
        return "idle";
    }

    void teleport(float x, float y, float z) {
        pos_ = Vec3(x, y, z);
        vel_ = Vec3(0, 0, 0);
        on_ground_ = false;
        jumps_ = 0;
        dash_time_ = slide_time_ = 0;
        shu_time_ = 0;
        dash_jump_stage_ = 0;
        dash_jump_time_ = 0.0f;
        dash_jump_momentum_ = 0.0f;
        dash_jump_speed_ = 0.0f;
        air_time_ = 0;
    }

    // restore an arbitrary recorded state (used by trace replay / calibration)
    void set_state(float x, float y, float z, float vx, float vy, float vz, float yaw,
                   bool on_ground = false, int jumps = 0, float dash_cd = 0.0f,
                   float dash_time = 0.0f, float slide_time = 0.0f,
                   float dash_gauge = -1.0f, float shu_gauge = -1.0f,
                   float shu_time = 0.0f, int dash_jump_stage = 0,
                   float dash_jump_time = 0.0f, float dash_jump_momentum = 0.0f,
                   float dash_jump_speed = 0.0f) {
        pos_ = Vec3(x, y, z);
        vel_ = Vec3(vx, vy, vz);
        yaw_ = yaw;
        on_ground_ = on_ground;
        jumps_ = jumps;
        dash_cd_ = dash_cd;
        dash_time_ = dash_time;
        slide_time_ = slide_time;
        if (dash_gauge >= 0.0f) dash_gauge_ = clampf(dash_gauge, 0.0f, cfg.dash_gauge_max);
        if (shu_gauge >= 0.0f) shu_gauge_ = clampf(shu_gauge, 0.0f, cfg.shu_gauge_max);
        shu_time_ = std::max(0.0f, shu_time);
        dash_jump_stage_ = dash_jump_stage >= 0 ? std::min(dash_jump_stage, 2) : 0;
        dash_jump_time_ = std::max(0.0f, dash_jump_time);
        dash_jump_momentum_ = std::max(0.0f, dash_jump_momentum);
        dash_jump_speed_ = std::max(0.0f, dash_jump_speed);
        air_time_ = 0;
    }

    void teleport_to_checkpoint(int i) {
        if (i < 0 || i >= (int)checkpoints_.size()) throw std::out_of_range("checkpoint index");
        const Checkpoint& cp = checkpoints_[i];
        teleport(cp.pos.x, cp.pos.y, cp.ground_z + 2.0f);
        next_cp_ = std::min(i + 1, (int)checkpoints_.size());
        cp_count_ = std::max(cp_count_, i + 1);
    }

    // highest walkable surface at (x, y) not above from_z; returns NaN if none
    float ground_height(float x, float y, float from_z) const {
        float hit;
        if (ray_down(x, y, from_z, 40000.0f, &hit)) return hit;
        return std::numeric_limits<float>::quiet_NaN();
    }

    int triangle_count() const { return (int)tris_.size(); }
    std::vector<float> bounds() const { return {bounds_min_.x, bounds_min_.y, bounds_min_.z,
                                               bounds_max_.x, bounds_max_.y, bounds_max_.z}; }

    py::dict state() const {
        py::dict d;
        d["pos"] = py::make_tuple(pos_.x, pos_.y, pos_.z);
        d["vel"] = py::make_tuple(vel_.x, vel_.y, vel_.z);
        d["yaw"] = yaw_;
        d["on_ground"] = on_ground_;
        d["jumps"] = jumps_;
        d["dash_time"] = dash_time_;
        d["dash_cooldown"] = dash_cd_;
        d["slide_time"] = slide_time_;
        d["dash_gauge"] = dash_gauge_;
        d["dash_gauge_max"] = cfg.dash_gauge_max;
        d["shu_gauge"] = shu_gauge_;
        d["shu_gauge_max"] = cfg.shu_gauge_max;
        d["shu_active"] = shu_time_ > 0.0f;
        d["is_shu"] = shu_time_ > 0.0f;
        d["shu_time"] = shu_time_;
        d["shu_ready"] = shu_time_ <= 0.0f && shu_gauge_ >= cfg.shu_gauge_max;
        d["dash_jump_stage"] = dash_jump_stage_;
        d["dash_jump_time"] = dash_jump_time_;
        d["dash_jump_ready"] = dash_jump_ready();
        d["dash_jump_momentum"] = dash_jump_momentum_;
        d["dash_jump_speed"] = dash_jump_speed_;
        d["next_checkpoint"] = next_cp_;
        d["checkpoints_passed"] = cp_count_;
        d["num_checkpoints"] = (int)checkpoints_.size();
        d["finished"] = finished_;
        d["race_time"] = race_time_;
        d["finish_time"] = finish_time_;
        d["anim"] = anim_state();
        d["height"] = current_height();
        return d;
    }

private:
    std::vector<Triangle> tris_;
    std::vector<Checkpoint> checkpoints_;
    std::vector<int> tri_idx_;
    std::vector<BvhNode> nodes_;
    Vec3 bounds_min_, bounds_max_;
    Vec3 spawn_, finish_;
    float spawn_yaw_ = 0, finish_ground_ = 0;

    Vec3 pos_, vel_;
    float yaw_ = 0, race_time_ = 0, finish_time_ = -1, sim_time_ = 0;
    bool on_ground_ = false, finished_ = false;
    int jumps_ = 0, next_cp_ = 0, cp_count_ = 0;
    float dash_time_ = 0, dash_cd_ = 0, slide_time_ = 0;
    float dash_gauge_ = 100.0f, shu_gauge_ = 0.0f, shu_time_ = 0.0f, air_time_ = 0.0f;
    int dash_jump_stage_ = 0;
    float dash_jump_time_ = 0.0f, dash_jump_momentum_ = 0.0f, dash_jump_speed_ = 0.0f;
    Vec3 dash_dir_ = Vec3(1, 0, 0);

    float slope_cos() const { return std::cos(cfg.max_slope_deg * PI / 180.0f); }
    float current_height() const { return slide_time_ > 0 ? cfg.slide_height : cfg.height; }

    static void read_u32(FILE* f, uint32_t& v) {
        if (std::fread(&v, 4, 1, f) != 1) throw std::runtime_error("truncated map");
    }
    static void read_f32(FILE* f, float* v, int n) {
        if (std::fread(v, 4, (size_t)n, f) != (size_t)n) throw std::runtime_error("truncated map");
    }

    // ---- bvh --------------------------------------------------------------
    void build_bvh() {
        int n = (int)tris_.size();
        tri_idx_.resize(n);
        for (int i = 0; i < n; ++i) tri_idx_[i] = i;
        nodes_.clear();
        nodes_.reserve(std::max(1, n * 2));
        if (n == 0) return;
        build_node(0, n);
    }

    int build_node(int start, int count) {
        int ni = (int)nodes_.size();
        nodes_.push_back(BvhNode{});
        Vec3 lo(BIG, BIG, BIG), hi(-BIG, -BIG, -BIG);
        Vec3 clo(BIG, BIG, BIG), chi(-BIG, -BIG, -BIG);
        for (int i = start; i < start + count; ++i) {
            const Triangle& t = tris_[tri_idx_[i]];
            for (const Vec3& v : {t.a, t.b, t.c}) {
                lo.x = std::min(lo.x, v.x); lo.y = std::min(lo.y, v.y); lo.z = std::min(lo.z, v.z);
                hi.x = std::max(hi.x, v.x); hi.y = std::max(hi.y, v.y); hi.z = std::max(hi.z, v.z);
            }
            Vec3 c = (t.a + t.b + t.c) * (1.0f / 3.0f);
            clo.x = std::min(clo.x, c.x); clo.y = std::min(clo.y, c.y); clo.z = std::min(clo.z, c.z);
            chi.x = std::max(chi.x, c.x); chi.y = std::max(chi.y, c.y); chi.z = std::max(chi.z, c.z);
        }
        nodes_[ni].lo = lo;
        nodes_[ni].hi = hi;
        nodes_[ni].start = start;
        nodes_[ni].count = count;
        if (count <= 4) return ni;

        Vec3 ext = chi - clo;
        int axis = (ext.x > ext.y) ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
        auto centroid = [&](int ti) {
            const Triangle& t = tris_[ti];
            Vec3 c = (t.a + t.b + t.c) * (1.0f / 3.0f);
            return axis == 0 ? c.x : (axis == 1 ? c.y : c.z);
        };
        int mid = count / 2;
        std::nth_element(tri_idx_.begin() + start, tri_idx_.begin() + start + mid,
                         tri_idx_.begin() + start + count,
                         [&](int a, int b) { return centroid(a) < centroid(b); });
        int l = build_node(start, mid);
        int r = build_node(start + mid, count - mid);
        nodes_[ni].left = l;
        nodes_[ni].right = r;
        nodes_[ni].count = 0;
        return ni;
    }

    static bool overlap(const Vec3& lo, const Vec3& hi, const Vec3& qlo, const Vec3& qhi) {
        return !(qhi.x < lo.x || qlo.x > hi.x || qhi.y < lo.y || qlo.y > hi.y ||
                 qhi.z < lo.z || qlo.z > hi.z);
    }

    void query_box_rec(int ni, const Vec3& qlo, const Vec3& qhi, std::vector<int>& out) const {
        const BvhNode& nd = nodes_[ni];
        if (!overlap(nd.lo, nd.hi, qlo, qhi)) return;
        if (nd.leaf()) {
            for (int i = nd.start; i < nd.start + nd.count; ++i) {
                int ti = tri_idx_[i];
                const Triangle& t = tris_[ti];
                Vec3 lo = t.a, hi = t.a;
                for (const Vec3& v : {t.b, t.c}) {
                    lo.x = std::min(lo.x, v.x); lo.y = std::min(lo.y, v.y); lo.z = std::min(lo.z, v.z);
                    hi.x = std::max(hi.x, v.x); hi.y = std::max(hi.y, v.y); hi.z = std::max(hi.z, v.z);
                }
                if (overlap(lo, hi, qlo, qhi)) out.push_back(ti);
            }
        } else {
            query_box_rec(nd.left, qlo, qhi, out);
            query_box_rec(nd.right, qlo, qhi, out);
        }
    }

    void query_box(const Vec3& lo, const Vec3& hi, std::vector<int>& out) const {
        out.clear();
        if (!nodes_.empty()) query_box_rec(0, lo, hi, out);
    }

    // ---- ray --------------------------------------------------------------
    static bool ray_aabb(const Vec3& lo, const Vec3& hi, const Vec3& o, const Vec3& d,
                         float tmax, float& tmin) {
        float t0 = 0.0f, t1 = tmax;
        const float oa[3] = {o.x, o.y, o.z};
        const float da[3] = {d.x, d.y, d.z};
        const float la[3] = {lo.x, lo.y, lo.z};
        const float ha[3] = {hi.x, hi.y, hi.z};
        for (int i = 0; i < 3; ++i) {
            if (std::fabs(da[i]) < 1e-9f) {
                if (oa[i] < la[i] || oa[i] > ha[i]) return false;
            } else {
                float inv = 1.0f / da[i];
                float a = (la[i] - oa[i]) * inv;
                float b = (ha[i] - oa[i]) * inv;
                if (a > b) std::swap(a, b);
                t0 = std::max(t0, a);
                t1 = std::min(t1, b);
                if (t0 > t1) return false;
            }
        }
        tmin = t0;
        return true;
    }

    static bool ray_triangle(const Vec3& o, const Vec3& d, const Triangle& t, float& tout) {
        Vec3 e1 = t.b - t.a, e2 = t.c - t.a;
        Vec3 p = cross(d, e2);
        float det = dot(e1, p);
        if (std::fabs(det) < 1e-8f) return false;
        float inv = 1.0f / det;
        Vec3 tv = o - t.a;
        float u = dot(tv, p) * inv;
        if (u < -1e-4f || u > 1.0f + 1e-4f) return false;
        Vec3 q = cross(tv, e1);
        float v = dot(d, q) * inv;
        if (v < -1e-4f || u + v > 1.0f + 1e-4f) return false;
        float tt = dot(e2, q) * inv;
        if (tt <= 1e-4f) return false;
        tout = tt;
        return true;
    }

    void ray_rec(int ni, const Vec3& o, const Vec3& d, float tmax, RayHit& hit) const {
        const BvhNode& nd = nodes_[ni];
        float t0;
        if (!ray_aabb(nd.lo, nd.hi, o, d, tmax, t0) || t0 > hit.t) return;
        if (nd.leaf()) {
            for (int i = nd.start; i < nd.start + nd.count; ++i) {
                int ti = tri_idx_[i];
                const Triangle& tr = tris_[ti];
                // prefer surfaces that can support a character
                if (std::fabs(tr.n.z) < 0.25f) continue;
                float tt;
                if (ray_triangle(o, d, tr, tt) && tt < hit.t) {
                    hit.t = tt;
                    hit.tri = ti;
                    hit.hit = true;
                }
            }
        } else {
            ray_rec(nd.left, o, d, tmax, hit);
            ray_rec(nd.right, o, d, tmax, hit);
        }
    }

    bool ray_down(float x, float y, float from_z, float maxdist, float* hit_z) const {
        if (nodes_.empty()) return false;
        Vec3 o(x, y, from_z), d(0, 0, -1);
        RayHit hit;
        ray_rec(0, o, d, maxdist, hit);
        if (!hit.hit) return false;
        *hit_z = from_z - hit.t;
        return true;
    }

    // ---- collision --------------------------------------------------------
    static float seg_triangle(const Vec3& A, const Vec3& B, const Triangle& T,
                              Vec3& seg_pt, Vec3& tri_pt) {
        float best = BIG;
        auto upd = [&](const Vec3& s, const Vec3& q) {
            float d = length(s - q);
            if (d < best) { best = d; seg_pt = s; tri_pt = q; }
        };
        upd(A, closest_point_triangle(A, T.a, T.b, T.c));
        upd(B, closest_point_triangle(B, T.a, T.b, T.c));
        Vec3 s, q;
        closest_seg_seg(A, B, T.a, T.b, s, q); upd(s, q);
        closest_seg_seg(A, B, T.b, T.c, s, q); upd(s, q);
        closest_seg_seg(A, B, T.c, T.a, s, q); upd(s, q);

        Vec3 n = normalize(cross(T.b - T.a, T.c - T.a));
        float da = dot(A - T.a, n), db = dot(B - T.a, n);
        if (da * db < 0.0f) {
            float tt = da / (da - db);
            Vec3 P = A + (B - A) * tt;
            float s1 = dot(n, cross(T.b - T.a, P - T.a));
            float s2 = dot(n, cross(T.c - T.b, P - T.b));
            float s3 = dot(n, cross(T.a - T.c, P - T.c));
            if (s1 >= -1e-3f && s2 >= -1e-3f && s3 >= -1e-3f) upd(P, P);
        }
        return best;
    }

    void resolve_collisions() {
        static thread_local std::vector<int> cand;
        for (int iter = 0; iter < 4; ++iter) {
            float h = current_height();
            float r = cfg.radius;
            Vec3 A(pos_.x, pos_.y, pos_.z + r);
            Vec3 B(pos_.x, pos_.y, pos_.z + h - r);
            Vec3 lo(std::min(A.x, B.x) - r, std::min(A.y, B.y) - r, std::min(A.z, B.z) - r);
            Vec3 hi(std::max(A.x, B.x) + r, std::max(A.y, B.y) + r, std::max(A.z, B.z) + r);
            query_box(lo, hi, cand);
            bool pushed = false;
            for (int ti : cand) {
                const Triangle& T = tris_[ti];
                Vec3 seg_pt, tri_pt;
                float dist = seg_triangle(A, B, T, seg_pt, tri_pt);
                if (dist >= r - 1e-3f) continue;
                Vec3 dir;
                if (dist > 1e-4f) {
                    dir = (seg_pt - tri_pt) * (1.0f / dist);
                } else {
                    Vec3 center = (A + B) * 0.5f;
                    Vec3 n = normalize(cross(T.b - T.a, T.c - T.a));
                    if (dot(center - T.a, n) < 0) n = -n;
                    dir = n;
                }
                float pen = r - dist + 0.01f;
                pos_ += dir * pen;
                A += dir * pen;
                B += dir * pen;
                float vn = dot(vel_, dir);
                if (vn < 0) vel_ -= dir * vn;
                if (dir.z > slope_cos()) {
                    on_ground_ = true;
                    if (vel_.z < 0) vel_.z = 0;
                    jumps_ = 0;
                }
                pushed = true;
            }
            if (!pushed) break;
        }
    }

    void move_and_collide(float dt) {
        float sp = length(vel_);
        float max_step = std::max(18.0f, cfg.radius * 0.5f);
        int nsub = 1;
        if (sp * dt > max_step) nsub = (int)std::ceil(sp * dt / max_step);
        nsub = std::min(nsub, 16);
        float h = dt / (float)nsub;
        for (int i = 0; i < nsub; ++i) {
            pos_ += vel_ * h;
            on_ground_ = false;
            resolve_collisions();
        }
        ground_snap();
    }

    void ground_snap() {
        if (vel_.z > 0.0f) return;
        float from_z = pos_.z + cfg.step_height + 1.0f;
        float maxdist = cfg.step_height + cfg.snap_distance + 2.0f;
        float hit;
        if (!ray_down(pos_.x, pos_.y, from_z, maxdist, &hit)) return;
        float dz = hit - pos_.z;
        if (dz <= cfg.step_height && -dz <= cfg.snap_distance) {
            pos_.z = hit;
            if (vel_.z < 0) vel_.z = 0;
            on_ground_ = true;
            jumps_ = 0;
            dash_jump_stage_ = 0;
            dash_jump_time_ = 0.0f;
            dash_jump_momentum_ = 0.0f;
            dash_jump_speed_ = 0.0f;
        }
    }

    // ---- per fixed substep -------------------------------------------------
    void substep(float move_x, float move_y, float cam_yaw, bool jump_pressed,
                 bool dash_pressed, bool slide_pressed, bool shu_pressed, float dt) {
        sim_time_ += dt;
        race_time_ += dt;
        dash_cd_ = std::max(0.0f, dash_cd_ - dt);
        if (slide_time_ > 0) slide_time_ = std::max(0.0f, slide_time_ - dt);
        if (dash_time_ > 0) dash_time_ = std::max(0.0f, dash_time_ - dt);
        if (shu_time_ > 0) shu_time_ = std::max(0.0f, shu_time_ - dt);
        if (dash_jump_stage_ > 0) dash_jump_time_ += dt;
        if (dash_jump_momentum_ > 0) dash_jump_momentum_ = std::max(0.0f, dash_jump_momentum_ - dt);

        // Dash gauge regenerates only when not dashing and not transformed.
        if (dash_time_ <= 0.0f && shu_time_ <= 0.0f) {
            dash_gauge_ = std::min(cfg.dash_gauge_max, dash_gauge_ + cfg.dash_gauge_regen * dt);
        }

        bool was_on_ground = on_ground_;

        // camera-relative wish direction in the XY plane.
        // cam_yaw = 0 looks along +Y; +X is strafe-right.
        float cy = std::cos(cam_yaw), sy = std::sin(cam_yaw);
        Vec3 forward(sy, cy, 0);
        Vec3 right(cy, -sy, 0);
        Vec3 wish = forward * move_y + right * move_x;
        float wl = length(wish);
        if (wl > 1e-4f) wish = wish * (1.0f / wl);
        bool has_input = wl > 0.05f;

        // SHU transformation: requires a full gauge; grants infinite dash.
        if (shu_pressed && shu_time_ <= 0.0f && shu_gauge_ >= cfg.shu_gauge_max) {
            shu_time_ = cfg.shu_duration;
            shu_gauge_ = 0.0f;
            dash_cd_ = 0.0f;
            slide_time_ = 0.0f;
        }
        bool shu_active = shu_time_ > 0.0f;
        auto add_shu = [&](float amount) {
            if (shu_time_ <= 0.0f) {
                shu_gauge_ = std::min(cfg.shu_gauge_max, shu_gauge_ + amount);
            }
        };

        // jump / double jump
        if (jump_pressed && slide_time_ > 0) slide_time_ = 0;
        if (jump_pressed && (on_ground_ || jumps_ < cfg.max_jumps)) {
            if (on_ground_) {
                vel_.z = cfg.jump_speed;
                jumps_ = 1;
            } else {
                vel_.z = cfg.double_jump_speed;
                jumps_ = std::max(jumps_ + 1, 2);
            }
            on_ground_ = false;
            dash_time_ = 0;
        }

        // dash: normal dash consumes gauge; SHU dash is free and near-instant.
        if (dash_pressed && dash_cd_ <= 0.0f &&
            (shu_active || dash_gauge_ >= cfg.dash_gauge_cost)) {
            dash_dir_ = has_input ? wish : Vec3(std::cos(yaw_), std::sin(yaw_), 0);
            dash_time_ = cfg.dash_duration;
            dash_cd_ = shu_active ? cfg.shu_dash_cooldown : cfg.dash_cooldown;
            if (!shu_active) {
                dash_gauge_ = std::max(0.0f, dash_gauge_ - cfg.dash_gauge_cost);
                add_shu(cfg.shu_charge_dash);
            }
            slide_time_ = 0;
        }

        // slide: unchanged simple low-posture glide; also helps charge SHU.
        if (slide_pressed && on_ground_ && slide_time_ <= 0.0f && dash_time_ <= 0.0f) {
            Vec3 hdir(std::cos(yaw_), std::sin(yaw_), 0);
            if (has_input) hdir = wish;
            float sp = std::hypot(vel_.x, vel_.y);
            if (sp < cfg.slide_min_speed) {
                vel_.x = hdir.x * cfg.slide_min_speed;
                vel_.y = hdir.y * cfg.slide_min_speed;
            }
            slide_time_ = cfg.slide_duration;
            add_shu(cfg.shu_charge_slide);
        }

        // horizontal acceleration / friction
        if (dash_time_ > 0.0f) {
            float ds = cfg.dash_speed * (shu_active ? cfg.shu_dash_speed_mult : 1.0f);
            vel_.x = dash_dir_.x * ds;
            vel_.y = dash_dir_.y * ds;
        } else if (slide_time_ > 0.0f) {
            float decay = std::exp(-cfg.slide_friction * dt);
            vel_.x *= decay;
            vel_.y *= decay;
        } else {
            Vec3 vh(vel_.x, vel_.y, 0);
            float speed_cap = cfg.max_speed * (shu_active ? cfg.shu_speed_mult : 1.0f);
            if (has_input) {
                float accel = on_ground_ ? cfg.ground_accel : cfg.air_accel;
                if (shu_active) accel *= cfg.shu_accel_mult;
                vh += wish * (accel * dt);
                float sp = length(vh);
                if (sp > speed_cap) vh = vh * (speed_cap / sp);
            } else if (on_ground_) {
                float fr = cfg.ground_friction * (shu_active ? cfg.shu_friction_mult : 1.0f);
                float decay = std::exp(-fr * dt);
                vh.x *= decay;
                vh.y *= decay;
            } else {
                float decay = std::exp(-cfg.air_drag * dt);
                vh.x *= decay;
                vh.y *= decay;
            }
            if (on_ground_ && !has_input && std::hypot(vh.x, vh.y) < 80.0f) {
                vh.x = 0;
                vh.y = 0;
            }
            vel_.x = vh.x;
            vel_.y = vh.y;
        }

        // facing rotation toward the movement direction
        if (has_input) {
            float target = std::atan2(wish.y, wish.x);
            float diff = target - yaw_;
            while (diff > PI) diff -= 2.0f * PI;
            while (diff < -PI) diff += 2.0f * PI;
            float max_turn = cfg.turn_rate * dt;
            yaw_ += clampf(diff, -max_turn, max_turn);
        }

        // gravity
        vel_.z -= cfg.gravity * dt;
        if (vel_.z < -cfg.max_fall_speed) vel_.z = -cfg.max_fall_speed;

        move_and_collide(dt);

        if (on_ground_) {
            if (!was_on_ground && air_time_ > 0.15f) add_shu(cfg.shu_charge_land);
            air_time_ = 0.0f;
        } else {
            air_time_ += dt;
        }

        // Running on the ground charges SHU proportionally to actual speed.
        if (shu_time_ <= 0.0f && on_ground_ && has_input) {
            float sp = std::hypot(vel_.x, vel_.y);
            if (sp > 200.0f) {
                float ratio = clampf(sp / std::max(1.0f, cfg.max_speed), 0.0f, 1.0f);
                add_shu(cfg.shu_charge_run * ratio * dt);
            }
        }
    }

    void update_triggers() {
        int n = (int)checkpoints_.size();
        if (!finished_ && next_cp_ < n) {
            const Checkpoint& cp = checkpoints_[next_cp_];
            float dx = pos_.x - cp.pos.x, dy = pos_.y - cp.pos.y;
            if (dx * dx + dy * dy <= cfg.checkpoint_radius * cfg.checkpoint_radius) {
                if (pos_.z >= cp.ground_z - 900.0f && pos_.z <= cp.ground_z + 7500.0f) {
                    ++next_cp_;
                    cp_count_ = std::max(cp_count_, next_cp_);
                }
            }
        }
        if (!finished_ && next_cp_ >= n) {
            float dx = pos_.x - finish_.x, dy = pos_.y - finish_.y;
            if (dx * dx + dy * dy <= cfg.finish_radius * cfg.finish_radius) {
                if (pos_.z >= finish_ground_ - 900.0f && pos_.z <= finish_ground_ + 6000.0f) {
                    finished_ = true;
                    finish_time_ = race_time_;
                }
            }
        }
    }
};

PYBIND11_MODULE(peach_physics, m) {
    m.doc() = "Peach (momo-01) 3D fixed-step character physics simulator";

    py::class_<Vec3>(m, "Vec3")
        .def(py::init<float, float, float>(), py::arg("x") = 0.0f, py::arg("y") = 0.0f,
             py::arg("z") = 0.0f)
        .def_readwrite("x", &Vec3::x)
        .def_readwrite("y", &Vec3::y)
        .def_readwrite("z", &Vec3::z)
        .def("as_tuple", [](const Vec3& v) { return py::make_tuple(v.x, v.y, v.z); })
        .def("__repr__", [](const Vec3& v) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "Vec3(%.3f, %.3f, %.3f)", v.x, v.y, v.z);
            return std::string(buf);
        });

    py::class_<Config>(m, "Config")
        .def(py::init<>())
        .def_readwrite("gravity", &Config::gravity)
        .def_readwrite("max_fall_speed", &Config::max_fall_speed)
        .def_readwrite("radius", &Config::radius)
        .def_readwrite("height", &Config::height)
        .def_readwrite("slide_height", &Config::slide_height)
        .def_readwrite("max_speed", &Config::max_speed)
        .def_readwrite("ground_accel", &Config::ground_accel)
        .def_readwrite("air_accel", &Config::air_accel)
        .def_readwrite("ground_friction", &Config::ground_friction)
        .def_readwrite("air_drag", &Config::air_drag)
        .def_readwrite("turn_rate", &Config::turn_rate)
        .def_readwrite("jump_speed", &Config::jump_speed)
        .def_readwrite("double_jump_speed", &Config::double_jump_speed)
        .def_readwrite("max_jumps", &Config::max_jumps)
        .def_readwrite("dash_speed", &Config::dash_speed)
        .def_readwrite("dash_duration", &Config::dash_duration)
        .def_readwrite("dash_cooldown", &Config::dash_cooldown)
        .def_readwrite("slide_min_speed", &Config::slide_min_speed)
        .def_readwrite("slide_duration", &Config::slide_duration)
        .def_readwrite("slide_friction", &Config::slide_friction)
        .def_readwrite("dash_gauge_max", &Config::dash_gauge_max)
        .def_readwrite("dash_gauge_cost", &Config::dash_gauge_cost)
        .def_readwrite("dash_gauge_regen", &Config::dash_gauge_regen)
        .def_readwrite("shu_gauge_max", &Config::shu_gauge_max)
        .def_readwrite("shu_charge_run", &Config::shu_charge_run)
        .def_readwrite("shu_charge_dash", &Config::shu_charge_dash)
        .def_readwrite("shu_charge_land", &Config::shu_charge_land)
        .def_readwrite("shu_charge_slide", &Config::shu_charge_slide)
        .def_readwrite("shu_duration", &Config::shu_duration)
        .def_readwrite("shu_dash_cooldown", &Config::shu_dash_cooldown)
        .def_readwrite("shu_speed_mult", &Config::shu_speed_mult)
        .def_readwrite("shu_accel_mult", &Config::shu_accel_mult)
        .def_readwrite("shu_dash_speed_mult", &Config::shu_dash_speed_mult)
        .def_readwrite("shu_friction_mult", &Config::shu_friction_mult)
        .def_readwrite("step_height", &Config::step_height)
        .def_readwrite("snap_distance", &Config::snap_distance)
        .def_readwrite("max_slope_deg", &Config::max_slope_deg)
        .def_readwrite("fixed_dt", &Config::fixed_dt)
        .def_readwrite("checkpoint_radius", &Config::checkpoint_radius)
        .def_readwrite("finish_radius", &Config::finish_radius);

    py::class_<PeachSim>(m, "PeachSim")
        .def(py::init<const std::string&>(), py::arg("map_bin"))
        .def("reset", &PeachSim::reset)
        .def("step", &PeachSim::step,
             py::arg("move_x") = 0.0f, py::arg("move_y") = 0.0f, py::arg("cam_yaw") = 0.0f,
             py::arg("jump") = false, py::arg("dash") = false, py::arg("slide") = false,
             py::arg("shu") = false, py::arg("dt") = 1.0f / 60.0f)
        .def("step_fixed", &PeachSim::step_fixed,
             py::arg("move_x") = 0.0f, py::arg("move_y") = 0.0f, py::arg("cam_yaw") = 0.0f,
             py::arg("jump") = false, py::arg("dash") = false, py::arg("slide") = false,
             py::arg("shu") = false)
        .def("teleport", &PeachSim::teleport)
        .def("set_state", &PeachSim::set_state,
             py::arg("x"), py::arg("y"), py::arg("z"),
             py::arg("vx") = 0.0f, py::arg("vy") = 0.0f, py::arg("vz") = 0.0f,
             py::arg("yaw") = 0.0f, py::arg("on_ground") = false,
             py::arg("jumps") = 0, py::arg("dash_cd") = 0.0f,
             py::arg("dash_time") = 0.0f, py::arg("slide_time") = 0.0f,
             py::arg("dash_gauge") = -1.0f, py::arg("shu_gauge") = -1.0f,
             py::arg("shu_time") = 0.0f)
        .def("teleport_to_checkpoint", &PeachSim::teleport_to_checkpoint)
        .def("ground_height", &PeachSim::ground_height, py::arg("x"), py::arg("y"),
             py::arg("from_z") = 40000.0f)
        .def("state", &PeachSim::state)
        .def_readwrite("config", &PeachSim::cfg)
        .def_property_readonly("position", &PeachSim::position)
        .def_property_readonly("velocity", &PeachSim::velocity)
        .def_property_readonly("yaw", &PeachSim::yaw)
        .def_property_readonly("on_ground", &PeachSim::on_ground)
        .def_property_readonly("jumps", &PeachSim::jumps)
        .def_property_readonly("anim", &PeachSim::anim_state)
        .def_property_readonly("next_checkpoint", &PeachSim::next_checkpoint)
        .def_property_readonly("checkpoints_passed", &PeachSim::checkpoints_passed)
        .def_property_readonly("finished", &PeachSim::finished)
        .def_property_readonly("race_time", &PeachSim::race_time)
        .def_property_readonly("finish_time", &PeachSim::finish_time)
        .def_property_readonly("dash_gauge", &PeachSim::dash_gauge)
        .def_property_readonly("shu_gauge", &PeachSim::shu_gauge)
        .def_property_readonly("shu_time", &PeachSim::shu_time)
        .def_property_readonly("is_shu", &PeachSim::is_shu)
        .def_property_readonly("shu_ready", &PeachSim::shu_ready)
        .def_property_readonly("spawn", &PeachSim::spawn)
        .def_property_readonly("finish", &PeachSim::finish)
        .def_property_readonly("spawn_yaw", &PeachSim::spawn_yaw)
        .def_property_readonly("triangle_count", &PeachSim::triangle_count)
        .def_property_readonly("bounds", &PeachSim::bounds)
        .def_property_readonly("checkpoints", [](const PeachSim& s) {
            std::vector<std::array<float, 4>> out;
            for (const auto& c : s.checkpoints()) out.push_back({c.pos.x, c.pos.y, c.pos.z, c.ground_z});
            return out;
        });
}
