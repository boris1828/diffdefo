// Fit theta = (k_stretch, k_shear, k_bend, mu) of a PLY garment to its tracked PC2 frames on the skinned body (plans/REAL_GARMENT_FIT_PLAN.md).
// The scene (take, garment, window, solver, contact, loss) is a .plyrun saved by `diffpd --ply-run`; the optimizer settings are a row below.
// Windowed (teacher-forced) like chunk_stiffness_opt.cpp: chunk j starts at PC2 frame start + j * chunk_frames from the PC2 positions
// with its own start velocity v0_j (initial: window_velocity), runs chunk_frames frames and is compared with the PC2 frames only.
// L = sum_j L_j; one joint L-BFGS over (theta, every v0_j), theta in kThetaScale * u (u = log k, mu linear).
// usage: ply_stiffness_opt <file.plyrun> <row> [evaluations=row budget | fd | conv [cap]]
// conv: forward convergence (iterations, est_rel, rho per step) of the first PC2 frame of chunk 0 at tol 1e-11, then exit.
// fd: central-difference check of the gradient (theta and v0) along one random direction, on the first 2 chunks, then exit.
// shortcut: the chunks run one after the other (anderson_m and stage_timer are process globals); parallel chunks need one process each.

#include "app/ply_run.h"
#include "driver/settle.h" // project_out_of_colliders
#include "optim/lbfgs.h"
#include "optim/param_map.h"
#include "solver/impulse/backward.h"
#include "solver/impulse/forward.h"
#include "solver/loss.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>

namespace
{
constexpr int  kTheta = 4;
const char*    kNames[kTheta] = { "k_stretch", "k_shear", "k_bend", "mu" };
const ParamMap kMap{ { true, true, true, false } };
// The joint L-BFGS works on w = kThetaScale * u for theta. shortcut: the value chunk_stiffness_opt measured on its synthetic shirt;
// re-measure here (|g_theta| vs |g_v| in the log) if theta lags behind v or overshoots.
constexpr Real kThetaScale = 20.0;

// One optimization: chunk length in PC2 frames (must divide the .plyrun's n_frames), which theta move, budget and solver settings.
struct Row
{
    const char* name;
    int  chunk_frames;
    std::array<bool, kTheta> optimized;
    int  budget = 300; // loss + gradient evaluations after the first (command line overrides)
    int  cap    = 1000; // forward and adjoint iteration cap per step
    Real tol    = 1e-8; // early stop of every forward and adjoint step
};
const Row ROWS[] = {
    { "1", 5,  { 1, 1, 1, 1 } }, // chunks of 1/6 s (= chunk 30 at 3 substeps of chunk_stiffness_opt rows 34-45)
    { "2", 15, { 1, 1, 1, 1 } }, // chunks of 0.5 s
    { "3", 5,  { 1, 0, 1, 1 } }, // row 1 with k_shear fixed at the .plyrun value
};

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

struct Scene
{
    PlyRunConfig c;
    PlyData      d;
    AppConfig    app;
    Tape         target;      // sparse: the PC2 frames of the window
    RealVecX     weights;     // empty = Plain loss
    Real         dt = 0.0;
    int          spf = 0;     // sim steps per PC2 frame
    int          chunk_frames = 0, n_chunks = 0;
    int          cap = 1000;
    bool         log_steps = false; // print every forward step as it ends (iterations, residual, time)
    Real         tol = 1e-8;

    int chunk_frame(int j) const { return c.start_frame + j * chunk_frames; }
};

using ChunkVelocities = std::vector<RealVecX>;
struct ChunkRun { Object obj; Tape tape; };

// Chunk j at theta from the PC2 positions of its first frame with start velocity v0.
ChunkRun simulate(Scene& s, const RealVecX& th, int j, const RealVecX& v0, int steps = -1) // steps < 0: the whole chunk
{
    CollisionWorld& world = s.d.world.collision;
    world.contact.friction = th[3];
    const int frame = s.chunk_frame(j);
    ChunkRun r;
    r.obj = ply_cloth_at(s.c, s.d, frame, Stiffness{ th[0], th[1], th[2] }, Eigen::Map<const PointsX>(v0.data(), v0.size() / 3, 3));
    if (s.c.push_out) // the PC2 has vertices inside the contact shell; x0 is not optimized, so this does not touch the gradient
    {
        world.stamp_skinned_body(0, 1, 2 * frame);
        int moved = 0;
        project_out_of_colliders(world, r.obj, moved);
        r.obj.prev_x = r.obj.x;
    }
    construct_pd_lhs(r.obj, s.dt);
    auto t_step = std::chrono::steady_clock::now();
    const StepCallback on_step = !s.log_steps ? StepCallback() : [&](int step, int n) { // the step's residual is already on the tape
        const StepResidual& q = r.tape.forward_residual.back();
        std::printf("[step] chunk %d step %d/%d: iters %d  rel %.2e  est_rel %.2e  rho %.5f  vmax %.2e m/s  %.1f s\n", j, step + 1, n, q.iters, q.rel,
                    q.est_rel, q.rho, q.vmax, seconds_since(t_step));
        t_step = std::chrono::steady_clock::now();
        return true;
    };
    pd_contact(r.obj, world, s.dt, s.app.solver.gravity, s.cap, steps < 0 ? s.chunk_frames * s.spf : steps, s.c.substeps, r.tape, "ply_opt",
               /*export_obj=*/false, /*verbose=*/false, on_step, -1.0, /*frozen=*/false, ply_first_step(s.c, frame), s.tol);
    return r;
}

struct Evaluation
{
    Real loss = 0.0;
    RealVecX grad = RealVecX::Zero(kTheta); // dL/dtheta
    ChunkVelocities grad_v;                 // dL/dv0 per chunk
    double fwd_s = 0.0, bwd_s = 0.0;
    long fwd_it = 0, adj_it = 0, n_steps = 0;
    int fwd_max = 0, adj_max = 0, capped = 0;
};

Evaluation evaluate(Scene& s, const RealVecX& th, const ChunkVelocities& v0)
{
    Evaluation e;
    for (int j = 0; j < s.n_chunks; ++j)
    {
        auto t0 = std::chrono::steady_clock::now();
        ChunkRun guess = simulate(s, th, j, v0[j]);
        const double fwd_s = seconds_since(t0);
        long fwd_it = 0, adj_it = 0;
        int fwd_max = 0, adj_max = 0, fwd_capped = 0, adj_capped = 0;
        Real est_sum = 0.0, rho_max = 0.0;
        for (const StepResidual& r : guess.tape.forward_residual)
        {
            fwd_it += r.iters; fwd_max = std::max(fwd_max, r.iters); fwd_capped += r.iters >= s.cap;
            est_sum += r.est_rel; if (std::isfinite(r.rho)) rho_max = std::max(rho_max, r.rho);
        }
        const Loss loss(guess.tape, s.target, s.spf, j * s.chunk_frames * s.spf, s.weights.size() ? &s.weights : nullptr);
        t0 = std::chrono::steady_clock::now();
        const BackwardGradContact g = backward_pd_contact(guess.obj, s.d.world.collision, guess.tape, loss, s.app.solver.gravity, s.cap, s.dt,
                                                          nullptr, false, s.tol);
        const double bwd_s = seconds_since(t0);
        for (int n : g.adjoint_iters) { adj_it += n; adj_max = std::max(adj_max, n); adj_capped += n >= s.cap; }
        const int steps = (int)guess.tape.forward_residual.size();
        std::printf("[chunk %d] fwd %.1fs (iters %.0f mean / %d max, %d of %d steps capped, final est_rel %.1e mean, rho %.4f max)  bwd %.1fs (iters %.0f / %d, %d capped)  L_j %.4e\n", j, fwd_s,
                    double(fwd_it) / steps, fwd_max, fwd_capped, steps, est_sum / steps, rho_max, bwd_s, double(adj_it) / steps, adj_max, adj_capped, loss.total);
        e.fwd_s += fwd_s; e.bwd_s += bwd_s; e.fwd_it += fwd_it; e.adj_it += adj_it; e.n_steps += steps;
        e.fwd_max = std::max(e.fwd_max, fwd_max); e.adj_max = std::max(e.adj_max, adj_max); e.capped += fwd_capped + adj_capped;
        e.loss += loss.total;
        e.grad += RealVecX((RealVecX(kTheta) << g.dphi_dk.stretch, g.dphi_dk.shear, g.dphi_dk.bend, g.dphi_dmu).finished());
        e.grad_v.push_back(g.dphi_dv);
    }
    return e;
}

// d2L/dv0^2 of a particle that moves freely (x at loss frame f = x0 + t_f v0, t_f = f / 30 s): 2 sum_f t_f^2 / dofs. The hole weights
// change it per particle but not on average (the weighted loss divides by sum w), so this is the scale of the first L-BFGS step.
Real free_curvature(const Scene& s)
{
    Real sum = 0.0;
    for (int f = 1; f <= s.chunk_frames; ++f) sum += std::pow(f * s.spf * s.dt, 2);
    return 2.0 * sum / Real(3 * s.d.rest.verts.size());
}

// The loss in mm: each loss frame is the mean squared coordinate error (= RMS distance^2 / 3); frame 0 of a chunk is the start (~0).
Real rms_mm(const Scene& s, Real loss) { return 1000.0 * std::sqrt(3.0 * loss / (s.n_chunks * s.chunk_frames)); }

Real grad_norm_u(const RealVecX& th, const Evaluation& e, const std::array<bool, kTheta>& on)
{
    const RealVecX gu = kMap.grad_u(th, e.grad);
    Real n = 0.0;
    for (int i = 0; i < kTheta; ++i) if (on[i]) n += gu[i] * gu[i];
    return std::sqrt(n);
}

void report(std::ofstream& log, const Scene& s, int it, int evals, const RealVecX& th, const Evaluation& e, Real gnorm, Real gnorm_v)
{
    log << it << ',' << evals << ',' << e.loss << ',' << rms_mm(s, e.loss);
    for (int i = 0; i < kTheta; ++i) log << ',' << th[i];
    log << ',' << gnorm << ',' << gnorm_v << ',' << e.fwd_s << ',' << e.bwd_s << ',' << Real(e.fwd_it) / std::max(e.n_steps, 1L) << ',' << e.fwd_max
        << ',' << Real(e.adj_it) / std::max(e.n_steps, 1L) << ',' << e.adj_max << ',' << e.capped << '\n';
    log.flush();
    std::printf("[ply-opt] it %3d ev %3d  L %.4e (~%.2f mm)  theta (%.5g, %.5g, %.5g, %.4g)  |g_u| %.2e |g_v| %.2e  fwd %.0fs bwd %.0fs  iters fwd %.0f/%d adj %.0f/%d (mean/max) capped %d\n",
                it, evals, e.loss, rms_mm(s, e.loss), th[0], th[1], th[2], th[3], gnorm, gnorm_v, e.fwd_s, e.bwd_s,
                Real(e.fwd_it) / std::max(e.n_steps, 1L), e.fwd_max, Real(e.adj_it) / std::max(e.n_steps, 1L), e.adj_max, e.capped);
    std::fflush(stdout);
}
} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 4096); // runs log to a file: line-buffered, so the log shows each line at once
    ASSERT(argc >= 3, "usage: ply_stiffness_opt <file.plyrun> <row> [evaluations | fd]");
    const std::string row_arg = argv[2];
    const Row* row = nullptr;
    for (const Row& r : ROWS) if (row_arg == r.name) row = &r;
    ASSERT(row, "unknown row " << row_arg);
    const bool fd_check = argc > 3 && std::string(argv[3]) == "fd";
    const bool conv     = argc > 3 && std::string(argv[3]) == "conv"; // forward convergence of chunk 0's first PC2 frame: conv [cap=5000]
    const int  budget   = argc > 3 && !fd_check && !conv ? std::stoi(argv[3]) : row->budget;

    Scene s;
    ASSERT(load_ply_run(argv[1], s.c), "cannot read " << argv[1]);
    load_ply_data(s.c, s.d);
    ASSERT(s.d.error.empty(), s.d.error);
    ASSERT(s.c.start_frame >= s.c.vel_window && s.c.start_frame <= s.c.max_start((int)s.d.pc2.frames.size(), s.d.body_frames),
           "the .plyrun window does not fit the take (start frame " << s.c.start_frame << ")");
    ASSERT(s.c.n_frames % row->chunk_frames == 0, "chunks of " << row->chunk_frames << " frames do not tile the " << s.c.n_frames << "-frame window");
    s.app = ply_run_app_config(s.c);
    s.d.world.collision.contact = s.app.world.contact;
    anderson_m = s.c.anderson_m;
    s.dt           = 1.0 / (kColliderAnimFPS * s.c.substeps);
    s.spf          = ply_steps_per_frame(s.c);
    s.chunk_frames = row->chunk_frames;
    s.n_chunks     = fd_check ? std::min(2, s.c.n_frames / s.chunk_frames) : s.c.n_frames / s.chunk_frames;
    s.cap          = conv ? (argc > 4 ? std::stoi(argv[4]) : 5000) : row->cap;
    s.tol          = fd_check || conv ? 1e-11 : row->tol; // FD needs a converged forward
    s.log_steps    = fd_check || conv;                    // their steps are slow: show each one as it ends
    s.target       = ply_target_tape(s.c, s.d, s.c.start_frame, s.c.n_frames);
    s.weights      = ply_loss_weights(s.c, s.d);

    RealVecX th(kTheta);
    th << s.c.k.stretch, s.c.k.shear, s.c.k.bend, s.c.mu;
    ChunkVelocities v0;
    for (int j = 0; j < s.n_chunks; ++j)
    {
        const PointsX v = window_velocity(s.d.pc2, s.chunk_frame(j), s.c.vel_window);
        v0.push_back(Eigen::Map<const RealVecX>(v.data(), v.size()));
    }
    const Real lambda = free_curvature(s);
    std::printf("[ply-opt] %s, row %s: %s/%s frames %d..%d, %d chunks of %d frames (%d steps), %s loss, theta0 (%.5g, %.5g, %.5g, %.4g), lambda %.4e\n",
                argv[1], row->name, s.c.take.c_str(), s.c.garment.c_str(), s.c.start_frame, s.c.start_frame + s.c.n_frames, s.n_chunks,
                s.chunk_frames, s.chunk_frames * s.spf, s.weights.size() ? "hole weighted" : "plain", th[0], th[1], th[2], th[3], lambda);

    if (conv) // one PC2 frame of chunk 0 at theta0: iterations, residual and contraction of every step
    {
        const auto t0 = std::chrono::steady_clock::now();
        const ChunkRun r = simulate(s, th, 0, v0[0], s.spf); // s.log_steps: one line per step as it ends
        long iters = 0;
        for (const StepResidual& q : r.tape.forward_residual) iters += q.iters;
        const double secs = seconds_since(t0);
        std::printf("[conv] %d steps, cap %d, %.1f s (%.1f ms per iteration)\n", s.spf, s.cap, secs, 1000.0 * secs / std::max(1L, iters));
        return 0;
    }
    if (fd_check)
    {
        std::mt19937_64 rng(7);
        std::normal_distribution<Real> n01;
        RealVecX du(kTheta);
        for (int i = 0; i < kTheta; ++i) du[i] = row->optimized[i] ? n01(rng) : 0.0;
        ChunkVelocities dv = v0;
        for (RealVecX& x : dv) for (Index i = 0; i < x.size(); ++i) x[i] = n01(rng);
        const Evaluation e0 = evaluate(s, th, v0);
        Real analytic = kMap.grad_u(th, e0.grad).dot(du); // along u for theta and v0 directly
        for (size_t j = 0; j < v0.size(); ++j) analytic += e0.grad_v[j].dot(dv[j]);
        for (Real eps : { 1e-4, 1e-5, 1e-6, 1e-7 })
        {
            Real l[2];
            for (int sg = 0; sg < 2; ++sg)
            {
                const Real h = sg ? -eps : eps;
                ChunkVelocities v = v0;
                for (size_t j = 0; j < v.size(); ++j) v[j] += h * dv[j];
                l[sg] = evaluate(s, kMap.to_theta(kMap.to_u(th) + h * du), v).loss;
            }
            const Real fd = (l[0] - l[1]) / (2 * eps);
            std::printf("[fd] eps %.0e  fd %+.10e  analytic %+.10e  rel_err %.2e  (L %.4e)\n", eps, fd, analytic, std::abs(fd - analytic) / std::abs(analytic), e0.loss);
        }
        return 0;
    }

    const std::string dir = std::string(OPT_RESULTS_DIR) + "/ply_opt";
    std::filesystem::create_directories(dir);
    const std::string path = dir + "/" + std::filesystem::path(argv[1]).stem().string() + "_row" + row->name + ".csv";
    std::ofstream log(path);
    log << std::setprecision(17) << "# " << argv[1] << "  row " << row->name << "  take " << s.c.take << "/" << s.c.garment << "  frames " << s.c.start_frame
        << ".." << s.c.start_frame + s.c.n_frames << "  chunk_frames " << s.chunk_frames << "  substeps " << s.c.substeps << "  tol " << s.tol << "  cap " << s.cap
        << "  loss " << (s.weights.size() ? "hole_weighted" : "plain") << "\n";
    for (int i = 0; i < kTheta; ++i) log << "# " << kNames[i] << (row->optimized[i] ? "" : " (fixed)") << "  initial " << th[i] << "\n";
    log << "iter,evals,loss,rms_mm,k_stretch,k_shear,k_bend,mu,grad_norm_u,grad_norm_v,fwd_s,bwd_s,fwd_iters_mean,fwd_iters_max,adj_iters_mean,adj_iters_max,steps_capped\n";
    std::printf("[ply-opt] log %s\n", path.c_str());

    const int n = (int)flatten(v0).size();
    auto unpack = [&](const RealVecX& z, RealVecX& t, ChunkVelocities& v) {
        RealVecX u = kMap.to_u(th);
        for (int i = 0; i < kTheta; ++i) if (row->optimized[i]) u[i] = z[i] / kThetaScale;
        t = kMap.to_theta(u);
        v = unflatten(z.tail(n), v0);
    };
    auto grad = [&](const Evaluation& ev, const RealVecX& at) {
        RealVecX g(kTheta + n);
        const RealVecX gu = kMap.grad_u(at, ev.grad);
        for (int i = 0; i < kTheta; ++i) g[i] = row->optimized[i] ? gu[i] / kThetaScale : 0.0;
        g.tail(n) = flatten(ev.grad_v);
        return g;
    };

    Lbfgs lbfgs{ 1.0 / lambda };
    Evaluation e = evaluate(s, th, v0);
    for (int it = 0;; ++it)
    {
        report(log, s, it, lbfgs.evaluations, th, e, grad_norm_u(th, e, row->optimized), flatten(e.grad_v).norm());
        if (lbfgs.stalled) { std::printf("[ply-opt] line search failed from steepest descent at it %d, stopping\n", it); break; }
        if (lbfgs.evaluations >= budget) { std::printf("[ply-opt] budget of %d evaluations used\n", budget); break; }
        RealVecX x(kTheta + n);
        x.head(kTheta) = kThetaScale * kMap.to_u(th);
        x.tail(n) = flatten(v0);
        RealVecX trial_th = th;
        e = lbfgs.step(x, e, grad(e, th),
                       [&](const RealVecX& z) { ChunkVelocities v; unpack(z, trial_th, v); return evaluate(s, trial_th, v); },
                       [&](const Evaluation& t) { return grad(t, trial_th); });
        if (lbfgs.failed) std::printf("[ply-opt] no Armijo step in %d halvings, memory reset\n", lbfgs.max_halvings);
        unpack(x, th, v0);
    }
    std::printf("[ply-opt] final theta (%.6g, %.6g, %.6g, %.5g), L %.6e (~%.2f mm)\n", th[0], th[1], th[2], th[3], e.loss, rms_mm(s, e.loss));
    return 0;
}
