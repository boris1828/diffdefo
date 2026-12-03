#pragma once

// --ply-run: a garment tracked on a real body. A take folder (under EDO_DATA_DIR_DEFAULT) holds <garment>.ply (rest quad mesh),
// <garment>.pc2 (tracked positions, 30 fps, already in diffpd's Y-up frame, same vertex order) and one diffpd_skinned_body
// .json (the body, 60 fps). PC2 frame k = body frame 2k. Plan: plans/REAL_GARMENT_FIT_PLAN.md.

#include "app/world_setup.h"
#include "cloth/build.h"
#include "solver/tape.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef EDO_DATA_DIR_DEFAULT
#define EDO_DATA_DIR_DEFAULT "edo_data"
#endif

// A POINTCACHE2 file: one N x 3 matrix per sample.
struct Pc2
{
    Real                 start = 0.0, rate = 0.0;
    std::vector<PointsX> frames;
};

inline Pc2 read_pc2(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(path + ": cannot open");
    char sig[12];
    int32_t version, n_points, n_samples;
    float start, rate;
    f.read(sig, 12).read((char*)&version, 4).read((char*)&n_points, 4).read((char*)&start, 4).read((char*)&rate, 4).read((char*)&n_samples, 4);
    if (!f || std::memcmp(sig, "POINTCACHE2\0", 12) != 0 || version != 1) throw std::runtime_error(path + ": not a POINTCACHE2 version 1 file");
    if (n_points <= 0 || n_samples <= 0 || !(rate > 0.0f)) throw std::runtime_error(path + ": bad header");
    Pc2 pc;
    pc.start = start;
    pc.rate  = rate;
    std::vector<float> buf((size_t)n_points * 3);
    for (int s = 0; s < n_samples; ++s)
    {
        if (!f.read((char*)buf.data(), (std::streamsize)(buf.size() * 4))) throw std::runtime_error(path + ": file shorter than the header says");
        pc.frames.push_back(Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>>(buf.data(), n_points, 3).cast<Real>());
    }
    if (f.peek() != EOF) throw std::runtime_error(path + ": extra bytes after the samples");
    return pc;
}

// Start velocity at frame k: the slope of a least-squares line through frames k-w .. k+w (w = 1: the central difference),
// v = sum_j j (x_{k+j} - x_{k-j}) / (2 sum_j j^2) * rate. The caller keeps w <= k <= n - 1 - w.
inline PointsX window_velocity(const Pc2& pc, int k, int w)
{
    ASSERT(w >= 1 && k - w >= 0 && k + w < (int)pc.frames.size(), "window_velocity: frame " << k << " +- " << w << " is outside the cache");
    PointsX num = PointsX::Zero(pc.frames[k].rows(), 3);
    Real den = 0.0;
    for (int j = 1; j <= w; ++j) { num += j * (pc.frames[k + j] - pc.frames[k - j]); den += 2.0 * j * j; }
    return num * (pc.rate / den);
}

// Surface distance from every vertex to the nearest hole vertex (a vertex on an edge of only one quad), on the rest mesh: Dijkstra over
// the quad edges plus both quad diagonals. Port of distance_to_holes() in edoardo/edge_weights.py (the weights of viewer.blend).
inline std::vector<Real> distance_to_holes(const QuadMesh& m)
{
    std::map<std::pair<Index, Index>, int> faces_of_edge;
    std::vector<std::vector<Index>> nbrs(m.verts.size());
    for (const auto& q : m.quads)
        for (int k = 0; k < 4; ++k)
        {
            const Index a = q[k], b = q[(k + 1) % 4], c = q[(k + 2) % 4];
            ++faces_of_edge[{ std::min(a, b), std::max(a, b) }];
            nbrs[a].push_back(b); nbrs[b].push_back(a); nbrs[a].push_back(c); // c: the diagonal (added from both ends over the loop)
        }
    std::vector<Real> dist(m.verts.size(), std::numeric_limits<Real>::infinity());
    using Item = std::pair<Real, Index>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    for (const auto& [e, n] : faces_of_edge)
        if (n == 1) for (Index v : { e.first, e.second }) if (dist[v] > 0.0) { dist[v] = 0.0; heap.push({ 0.0, v }); }
    while (!heap.empty())
    {
        const auto [d, u] = heap.top();
        heap.pop();
        if (d > dist[u]) continue;
        for (Index v : nbrs[u])
            if (const Real nd = d + (m.verts[u] - m.verts[v]).norm(); nd < dist[v]) { dist[v] = nd; heap.push({ nd, v }); }
    }
    return dist;
}

// w = w_min + (1 - w_min) smoothstep(d / d0): w_min on a hole, 1 from d0 inward (falloff() in edge_weights.py).
inline RealVecX hole_weights(const std::vector<Real>& dist, Real d0, Real w_min)
{
    RealVecX w(dist.size());
    for (size_t i = 0; i < dist.size(); ++i)
    {
        const Real t = std::clamp(dist[i] / d0, 0.0, 1.0);
        w(i) = w_min + (1.0 - w_min) * t * t * (3.0 - 2.0 * t);
    }
    return w;
}

enum class PlyLoss { Plain, HoleWeighted }; // saved as an int: append only

// Per spring kind: median tracked / PLY length, frames 12-42 of 175_take2, springs >= 5-10 cm from a hole (plan section 3.5).
inline const Stiffness kPlyRestScale = { 0.965, 0.960, 0.945 };

struct PlyRunConfig
{
    std::string take;              // folder name in EDO_DATA_DIR_DEFAULT
    std::string garment;           // file stem: <garment>.ply + <garment>.pc2
    int  start_frame = 12;         // PC2 frame the run starts at (body frame 2 * start_frame)
    int  n_frames    = 30;         // PC2 frames to simulate (1 frame = 1/30 s)
    int  vel_window  = 2;          // start velocity: line fit over start_frame +- vel_window
    int  substeps    = 1;          // sim steps per 1/60 s body frame
    int  n_iters     = 300;        // forward iteration cap per step
    Real tol         = 1e-6;       // early stop (est_rel); 0 = always n_iters
    int  anderson_m  = 0;
    Stiffness k      = { 10.0, 0.5, 0.3 }; // the guess of configs/tshirt_male.conf (a coarser Tri mesh: only a start)
    Real mu          = 0.3;
    Real thickness   = 0.002;      // Gap contact model (plan section 3.4)
    Real margin      = 0.0;        // Gap: detection also takes particles this far outside the shell (ContactOptions::margin)
    Real m_tot       = 0.16;       // kg, spread by vertex area
    bool push_out    = true;       // project vertices inside the contact shell out before the run
    bool scale_rest  = false;      // rest lengths times kPlyRestScale (the PLY is larger than the tracked garment)
    PlyLoss loss     = PlyLoss::Plain;
    Real hole_d0     = 0.1;        // HoleWeighted: full weight from this surface distance to a hole on (m; viewer.blend uses 0.1)
    Real hole_w_min  = 0.05;       // HoleWeighted: weight of a hole vertex

    // First and last valid start frame for a cache of n_pc2 frames and a body of n_body frames.
    int max_start(int n_pc2, int n_body) const { return std::min(n_pc2 - 1 - vel_window - n_frames, (n_body - 1) / 2 - n_frames); }
};

// Every saved field, by its key in the .plyrun file (one "key value" line each).
template <class F> void ply_run_fields(PlyRunConfig& c, F&& f)
{
    f("take", c.take); f("garment", c.garment); f("start_frame", c.start_frame); f("n_frames", c.n_frames); f("vel_window", c.vel_window);
    f("substeps", c.substeps); f("n_iters", c.n_iters); f("tol", c.tol); f("anderson_m", c.anderson_m);
    f("k_stretch", c.k.stretch); f("k_shear", c.k.shear); f("k_bend", c.k.bend);
    f("mu", c.mu); f("thickness", c.thickness); f("margin", c.margin); f("m_tot", c.m_tot); f("push_out", c.push_out); f("scale_rest", c.scale_rest);
    int loss = (int)c.loss; f("loss", loss); c.loss = (PlyLoss)std::clamp(loss, 0, 1);
    f("hole_d0", c.hole_d0); f("hole_w_min", c.hole_w_min);
}

inline bool save_ply_run(const std::filesystem::path& p, PlyRunConfig c)
{
    std::ofstream o(p);
    o.precision(17);
    ply_run_fields(c, [&](const char* key, const auto& v) { o << key << ' ' << v << '\n'; });
    return bool(o);
}

// Missing keys keep their current value, unknown keys are ignored.
inline bool load_ply_run(const std::filesystem::path& p, PlyRunConfig& c)
{
    std::ifstream in(p);
    if (!in) return false;
    std::map<std::string, std::string> kv;
    for (std::string line; std::getline(in, line);)
    {
        std::istringstream ls(line);
        std::string key, value;
        if (ls >> key) { std::getline(ls >> std::ws, value); kv[key] = value; }
    }
    ply_run_fields(c, [&](const char* key, auto& v) { if (auto it = kv.find(key); it != kv.end()) std::istringstream(it->second) >> v; });
    return true;
}

inline std::vector<std::string> list_ply_takes()
{
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(EDO_DATA_DIR_DEFAULT, ec))
        if (e.is_directory()) out.push_back(e.path().filename().string());
    std::sort(out.begin(), out.end());
    return out;
}

// Garments of a take: the stems that have both a .ply and a .pc2.
inline std::vector<std::string> list_ply_garments(const std::string& take)
{
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(EDO_DATA_DIR_DEFAULT) / take, ec))
        if (e.path().extension() == ".ply" && fs::exists(fs::path(e.path()).replace_extension(".pc2"))) out.push_back(e.path().stem().string());
    std::sort(out.begin(), out.end());
    return out;
}

// Everything loaded for one take + garment: the rest mesh, the tracked frames and the body.
struct PlyData
{
    std::string key;     // take/garment it was loaded for
    std::string error;   // non-empty: nothing below is usable
    QuadMesh    rest;
    std::vector<Real> hole_dist; // distance_to_holes(rest)
    Pc2         pc2;
    std::string body_file;
    WorldSetup  world;   // the body only (no manual colliders)
    int         body_frames = 0;
};

// Loads `c`'s take + garment into `d` unless `d` already holds it. Errors go to d.error (shown in the panel).
inline void load_ply_data(const PlyRunConfig& c, PlyData& d)
{
    namespace fs = std::filesystem;
    const std::string key = c.take + "/" + c.garment;
    if (d.key == key) return;
    d = PlyData{};
    d.key = key;
    try
    {
        const fs::path dir = fs::absolute(fs::path(EDO_DATA_DIR_DEFAULT) / c.take);
        if (c.garment.empty()) throw std::runtime_error("no <garment>.ply + .pc2 pair in " + dir.string());
        d.rest = read_ply_quads((dir / (c.garment + ".ply")).string());
        d.hole_dist = distance_to_holes(d.rest);
        d.pc2  = read_pc2((dir / (c.garment + ".pc2")).string());
        if (d.pc2.frames[0].rows() != (Index)d.rest.verts.size())
            throw std::runtime_error("the .pc2 has " + std::to_string(d.pc2.frames[0].rows()) + " points, the .ply " + std::to_string(d.rest.verts.size()));
        if (std::abs(d.pc2.rate - 30.0) > 1e-6) throw std::runtime_error("the .pc2 is at " + std::to_string(d.pc2.rate) + " fps, expected 30");
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (e.path().extension() == ".json") { d.body_file = e.path().string(); break; }
        if (d.body_file.empty()) throw std::runtime_error("no body .json in " + dir.string());
        WorldSpec spec;
        spec.colliders.clear();
        spec.animation_file = d.body_file; // absolute: animation_path() keeps it
        spec.waist_attach_enabled = false;
        d.world = prepare_world(spec);
        if (d.world.collision.skinned_meshes.empty()) throw std::runtime_error(d.body_file + ": no skinned body loaded (see the console)");
        d.body_frames = d.world.collision.skinned_meshes[0].n_frames;
    }
    catch (const std::exception& e) { d.error = e.what(); }
}

// The AppConfig a --ply-run run uses: the solver and contact settings of `c`, everything else at the defaults.
inline AppConfig ply_run_app_config(const PlyRunConfig& c)
{
    AppConfig cfg;
    cfg.run_mode = RunMode::ForwardOnly;
    cfg.solver.FPS = (int)kColliderAnimFPS;
    cfg.solver.frame_substeps = c.substeps;
    cfg.solver.n_iters = c.n_iters;
    cfg.solver.anderson_m = c.anderson_m;
    cfg.solver.damping_enabled = false;
    cfg.world.colliders.clear();
    cfg.world.waist_attach_enabled = false;
    cfg.world.contact.model = ContactModel::Gap;
    cfg.world.contact.thickness = c.thickness;
    cfg.world.contact.margin = c.margin;
    cfg.world.contact.friction = c.mu;
    cfg.export_anim = false;
    return cfg;
}

// Headless API (no viewer): what --ply-run and an optimizer share. PC2 frame k of a run is sim step
// (k - first frame) * ply_steps_per_frame(c) and body frame 2k, so a run from frame k passes first_step = ply_first_step(c, k).
inline int ply_steps_per_frame(const PlyRunConfig& c) { return 2 * c.substeps; }
inline int ply_first_step(const PlyRunConfig& c, int frame) { return frame * ply_steps_per_frame(c); }

// The cloth at PC2 frame `frame`: PLY rest lengths (scaled if c.scale_rest), stiffness k, the PC2 positions of that frame, start velocity v0 (N x 3).
inline Object ply_cloth_at(const PlyRunConfig& c, const PlyData& d, int frame, const Stiffness& k, const PointsX& v0)
{
    Object obj = quad_cloth(d.rest, k, c.m_tot, c.scale_rest ? kPlyRestScale : Stiffness::uniform(1.0));
    ASSERT(v0.rows() == obj.num_particles(), "ply_cloth_at: " << v0.rows() << " start velocities for " << obj.num_particles() << " particles");
    Eigen::Map<PointsX>(obj.x.data(), obj.num_particles(), 3) = d.pc2.frames[frame];
    Eigen::Map<PointsX>(obj.v.data(), obj.num_particles(), 3) = v0;
    obj.prev_x = obj.x;
    return obj;
}

// The cloth a --ply-run run starts from: c.start_frame, c.k, the window velocity.
inline Object ply_run_cloth(const PlyRunConfig& c, const PlyData& d)
{
    return ply_cloth_at(c, d, c.start_frame, c.k, window_velocity(d.pc2, c.start_frame, c.vel_window));
}

// PC2 frames first_frame .. first_frame + n_frames as a target tape: one entry per sim step; a step on a PC2 frame holds it, every
// other step an empty (0-row) matrix that the viewer skips and Loss never reads (Loss sample_every = ply_steps_per_frame(c)).
inline Tape ply_target_tape(const PlyRunConfig& c, const PlyData& d, int first_frame, int n_frames)
{
    Tape t;
    const int spf = ply_steps_per_frame(c);
    for (int s = 0; s <= n_frames * spf; ++s) t.positions.push_back(s % spf == 0 ? d.pc2.frames[first_frame + s / spf] : PointsX());
    return t;
}

// The loss weights c.loss asks for: empty = Plain (pass nullptr to Loss), else one hole weight per particle.
inline RealVecX ply_loss_weights(const PlyRunConfig& c, const PlyData& d)
{
    return c.loss == PlyLoss::Plain ? RealVecX() : hole_weights(d.hole_dist, c.hole_d0, c.hole_w_min);
}
