// Windowed (teacher-forced) recovery of theta = (stretch k, bend k, mu) on a real scene.
// The target is one run at the config's target theta. The loss is L = sum_j L_j: chunk j runs kChunkSteps steps of the guess,
// starting from the TARGET's (x, v) at step j * kChunkSteps, and is compared with the target over those steps. The gradient is
// the sum of the per-chunk backward passes. One plan row (EXPERIMENTS below) = one optimization.
// Rows 14-15 fix theta at the target and optimize each chunk's START VELOCITY instead (dphi/dv0 of the same backward pass).
// usage: chunk_stiffness_opt <config.conf> <row 1..47|15a|15b|17b> [evaluations=row budget | fd] [probe]
// fd: central-difference check of the gradient (theta and v0) along one random direction at the row's start, then exit.
// shortcut: the chunks run one after the other (diffpd.cpp has file-scope globals); parallel chunks need one process each.
#define main diffpd_main
#include "diffpd.cpp"
#undef main

#include <array>
#include <deque>

namespace
{
using Theta = std::array<Real, 3>; // stretch k, bend k, mu
const char* kNames[3] = { "k_stretch", "k_bend", "mu" };

int kChunkSteps = 12; // set from the row (Experiment::chunk)
Real kTol = 1e-8; // early stop of every forward and adjoint step (fd mode: 1e-11, FD needs a converged forward)
int kForwardCap = 3000, kAdjointCap = 3000; // iteration caps of the forward / adjoint step, set from the row (Experiment::cap)
constexpr Real kStopRelErr = 1e-3;
// Adam: k in log space (a step is a relative change), mu in linear space (it may start at 0); 0.015 ~ 5% of mu = 0.3
constexpr Theta kLr        = { 0.05, 0.05, 0.015 };
constexpr Real  kLrDecay   = 0.98, kBeta1 = 0.9, kBeta2 = 0.99;
constexpr Real  kLrVel     = 0.05;  // m/s per Adam step, per velocity coordinate
constexpr Real  kStopVel   = 1e-3;  // velocity rows: stop when the RMS error after one frame (free particles) is below 1 mm/s
constexpr int   kLbfgsMemory = 10;
constexpr Real  kArmijo      = 1e-4; // sufficient-decrease constant of the L-BFGS backtracking line search

// Optimizer of the chunk start velocities. Adam: per coordinate, lr kLrVel, decay kLrDecay (row 15).
// GD: v -= g / lambda, lambda = the loss curvature of a FREE particle's velocity (free_curvature), no decay: one exact step for
// unconstrained motion, stable for every other direction (elasticity and contact only lower the curvature).
// LBFGS: memory kLbfgsMemory, initial inverse Hessian 1/lambda, backtracking (alpha 1, halve, Armijo kArmijo). With theta optimized
// too (joint): every outer iteration runs L-BFGS steps on v until kInnerVelEvals evaluations are used, then one Adam step on theta
// at the new v (memory kept across outer iterations). None: v stays at its initial value.
enum class VelOpt { Adam, GD, LBFGS, None, Joint, VarPro }; // Joint: one L-BFGS over (theta, v), no Adam
// VarPro (variable projection): theta moves on F(theta) = min_v L(theta, v) with a 3D L-BFGS; every theta it evaluates first refits v
// (warm start, L-BFGS until a step gains < kInnerRelTol or kInnerMaxEvals), and dF/dtheta = dL/dtheta at that v (v optimal: dL/dv = 0).
constexpr int  kInnerMaxEvals = 10;
constexpr Real kInnerRelTol   = 1e-5;
// Joint L-BFGS works on w = kThetaScale * u for theta: the loss curvature in u is ~1e-3 vs lambda ~2.6e-6 in v, so this puts both near lambda.
// shortcut: one scale for all three theta, measured on row 17's start; upgrade to a per-theta diagonal scale if one theta lags.
constexpr Real kThetaScale = 20.0;
constexpr int kInnerVelEvals = 3;

// Chunk start velocity. Target = the target's v (theta rows). Zero = v = 0. Frame = from positions one frame (substeps steps) apart,
// what observed data gives; a one-STEP difference would be exact (x+ = x- + h v+), so it would test nothing.
enum class VelInit { Target, Zero, Frame };

// Penalty 1/2 beta sum_j ||v0_j - r_j||^2 on the chunk start velocities (beta in units of the free-particle curvature lambda).
// Frame: r_j = the frame-difference estimate (fixed). Continuity: r_j = the guess velocity at the end of chunk j-1 (chunk 0 has none);
// its gradient also reaches chunk j-1 through v_end = (x_T - x_{T-1}) / h, as a loss on the last two positions (exact: x+ = x- + h v+).
enum class VelPrior { None, Frame, Continuity };

// One row of the plan: horizon, which theta are optimized (the others stay at the target), initial guess = mult * target.
struct Experiment
{
    int steps; std::array<bool, 3> optimized; Theta mult;
    VelInit vel = VelInit::Target; VelOpt vel_opt = VelOpt::Adam;
    const char* name = nullptr; // command-line name; null = its 1-based index
    int budget = 100;           // loss + gradient evaluations after the first (command line overrides)
    Real noise = 0.0;           // target position noise sigma (m, per coordinate), seed fixed; velocities stay clean (they score the fit)
    bool rigid = false;         // true: one offset per frame for the whole cloth (registration error); false: per particle (scanner noise)
    bool centered = false;      // loss blind to a whole-cloth shift per frame: the mean error of each loss frame is removed
    Real beta = 0.0;            // velocity penalty weight, in units of lambda (free_curvature)
    VelPrior prior = VelPrior::None;
    int chunk = 12;             // steps per chunk
    int cap = 3000;             // forward and adjoint iteration cap per step
    Real tol = 1e-8;            // early-stop tolerance of every forward and adjoint step
};
const Experiment EXPERIMENTS[] = {
    {  60, { 1, 0, 0 }, { 0.5, 1, 1 } },   //  1 k_s x0.5
    {  60, { 1, 0, 0 }, { 2,   1, 1 } },   //  2 k_s x2
    {  60, { 1, 0, 0 }, { 5,   1, 1 } },   //  3 k_s x5 (= 40 at the target 8)
    {  60, { 0, 1, 0 }, { 1, 0.5, 1 } },   //  4 k_b x0.5
    {  60, { 0, 1, 0 }, { 1, 2,   1 } },   //  5 k_b x2
    {  60, { 0, 1, 0 }, { 1, 10,  1 } },   //  6 k_b x10
    {  60, { 0, 0, 1 }, { 1, 1, 0.5 } },   //  7 mu x0.5
    {  60, { 0, 0, 1 }, { 1, 1, 2   } },   //  8 mu x2
    {  60, { 0, 0, 1 }, { 1, 1, 0.1 } },   //  9 mu x0.1
    {  60, { 1, 1, 1 }, { 2,   0.5, 2 } }, // 10 joint
    {  60, { 1, 1, 1 }, { 1.25, 0.1, 0 } }, // 11 joint, the old guess (10, 0.002, mu off) at the target (8, 0.02, 0.3)
    { 180, { 1, 1, 1 }, { 2,    0.5, 2 } }, // 12 = row 10 at 1 s
    { 180, { 1, 1, 1 }, { 1.25, 0.1, 0 } }, // 13 = row 11 at 1 s
    {  60, { 0, 0, 0 }, { 1, 1, 1 }, VelInit::Zero  }, // 14 theta = target, start velocities from 0
    {  60, { 0, 0, 0 }, { 1, 1, 1 }, VelInit::Frame }, // 15 theta = target, start velocities from one-frame differences, Adam
    {  60, { 0, 0, 0 }, { 1, 1, 1 }, VelInit::Frame, VelOpt::LBFGS, "15a" }, // 15a = 15 with L-BFGS
    {  60, { 0, 0, 0 }, { 1, 1, 1 }, VelInit::Frame, VelOpt::GD,    "15b" }, // 15b = 15 with plain GD, fixed step 1/lambda
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::None,  "16" },      // 16 = row 10 from frame-difference v, v NOT fitted
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "17", 400 }, // 17 = row 16 with v fitted (joint), 100 outer iterations
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "17b", 800 }, // 17b = row 17 with twice the budget
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "18", 400, 1e-3 },       // 18 = row 17, 1 mm white noise per particle
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "19", 400, 3e-3 },       // 19 = row 17, 3 mm white noise per particle
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "20", 400, 3e-3, true }, // 20 = row 17, 3 mm rigid offset per frame
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "21", 400, 0.0,  false, true }, // 21 = row 17 with the centered loss
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::LBFGS, "22", 400, 3e-3, true,  true }, // 22 = row 20 with the centered loss
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "23", 400 }, // 23 = row 17 with one joint L-BFGS over (theta, v)
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "24", 400, 3e-3 },       // 24 = row 19 with the joint L-BFGS
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "25", 400, 3e-3, true,  true }, // 25 = row 22 with the joint L-BFGS
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "26", 250, 3e-3, false, false, 0.1, VelPrior::Continuity }, // 26-28 = row 24 + continuity penalty
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "27", 250, 3e-3, false, false, 1.0, VelPrior::Continuity },
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "28", 250, 3e-3, false, false, 10., VelPrior::Continuity },
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "29", 400, 0.0,  false, false, 1.0, VelPrior::Continuity }, // 29 = row 23 + continuity penalty (no noise)
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "30", 250, 3e-3, false, false, 1.0, VelPrior::Frame },      // 30 = row 27 pulling toward the noisy frame difference
    // 31-35: the plain joint L-BFGS of rows 23/24 (no penalty) on longer horizons / longer chunks, cap 1000
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "31", 300, 0.0,  false, false, 0.0, VelPrior::None, 12, 1000 }, // 180 steps, no noise
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "32", 300, 3e-3, false, false, 0.0, VelPrior::None, 12, 1000 }, // 180 steps, 3 mm
    {  60, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "33", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 1000 }, // chunk 30 (24 does not tile 60 or 180), 3 mm
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "34", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 1000 }, // 180 steps + chunk 30, 3 mm
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "35", 300, 1e-3, false, false, 0.0, VelPrior::None, 12, 1000 }, // 180 steps, 1 mm
    // 36-40: chunk 30 at 180 steps; 38/39 start at the true theta (same noisy data as 34/37) to measure the noise floor
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "36", 300, 0.0,  false, false, 0.0, VelPrior::None, 30, 1000 }, // no noise
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "37", 300, 1e-3, false, false, 0.0, VelPrior::None, 30, 1000 }, // 1 mm
    { 180, { 1, 1, 1 }, { 1, 1,   1 }, VelInit::Frame, VelOpt::Joint, "38", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 1000 }, // 3 mm, from the truth
    { 180, { 1, 1, 1 }, { 1, 1,   1 }, VelInit::Frame, VelOpt::Joint, "39", 300, 1e-3, false, false, 0.0, VelPrior::None, 30, 1000 }, // 1 mm, from the truth
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "40", 300, 3e-3, false, false, 0.0, VelPrior::None, 60, 1000 }, // 3 mm, chunk 60
    // 41-45: rows 36/34/38 with a tighter solver (a jagged loss at the 1e-8 level stalled the line search), and 360 steps
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "41", 300, 0.0,  false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 }, // no noise
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "42", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 }, // 3 mm
    { 180, { 1, 1, 1 }, { 1, 1,   1 }, VelInit::Frame, VelOpt::Joint, "43", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 }, // 3 mm, from the truth
    { 360, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::Joint, "44", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 }, // 3 mm, 2 s
    { 360, { 1, 1, 1 }, { 1, 1,   1 }, VelInit::Frame, VelOpt::Joint, "45", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 }, // 3 mm, 2 s, from the truth
    // 46: row 42 without friction (run with a config whose contact_friction is 0): does the line search still stall?
    { 180, { 1, 1, 0 }, { 2, 0.5, 1 }, VelInit::Frame, VelOpt::Joint, "46", 300, 3e-3, false, false, 0.0, VelPrior::None, 30, 3000, 1e-10 },
    // 47: row 42 (at tol 1e-8, cap 1000, like row 34) with variable projection (theta on min_v L) instead of the joint L-BFGS
    { 180, { 1, 1, 1 }, { 2, 0.5, 2 }, VelInit::Frame, VelOpt::VarPro, "47", 400, 3e-3, false, false, 0.0, VelPrior::None, 30, 1000, 1e-8 },
};

std::string row_name(int index) { return EXPERIMENTS[index].name ? EXPERIMENTS[index].name : std::to_string(index + 1); }

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

struct Scene
{
    AppConfig  cfg;
    WorldSetup world;
    Theta      target{};
    Tape       target_tape;
    Real       dt = 0.0;
    bool       centered = false; // Experiment::centered
    Real       beta = 0.0;       // absolute penalty weight (Experiment::beta * lambda); 0 = off
    VelPrior   prior = VelPrior::None;
    std::vector<RealVecX> v_ref; // VelPrior::Frame references
};

Stiffness stiffness_of(const AppConfig& cfg, const Theta& th)
{
    Stiffness k = cfg.target_k();
    k.stretch = th[0];
    k.bend    = th[1];
    return k;
}

// `steps` steps at theta from the settled pose (start = null) or from start's x at step `first` with start velocity v0.
SimRunResult simulate(Scene& s, const Theta& th, int first, int steps, const Tape* start, const RealVecX* v0 = nullptr)
{
    s.world.collision.contact.friction = th[2];
    SimRunResult r;
    r.obj = build_run_cloth(s.cfg, stiffness_of(s.cfg, th));
    construct_pd_lhs(r.obj, s.dt);
    attach_waist(r.obj, s.world, s.cfg.start_frame());
    if (start)
    {
        r.obj.x = Eigen::Map<const RealVecX>(start->positions[first].data(),  r.obj.num_dofs());
        r.obj.v = *v0;
    }
    pd_contact(r.obj, s.world.collision, s.dt, s.cfg.solver.gravity, kForwardCap, steps, s.cfg.solver.frame_substeps, r.tape, "chunk_opt",
               /*export_obj=*/false, /*verbose=*/false, nullptr, -1.0, /*frozen=*/false, s.cfg.first_step() + first, kTol);
    return r;
}

// Settle with the target theta (as the app does), then simulate the target over the experiment's horizon.
Scene load_scene(const std::string& path, int steps)
{
    Scene s;
    ASSERT(load_config(path, s.cfg), "cannot load config " << path);
    s.cfg.run_mode = RunMode::GuessTargetBackward; // the settle uses target_k()
    s.cfg.solver.contact_method = ContactMethod::Impulse;
    ASSERT(steps % kChunkSteps == 0 && kChunkSteps % s.cfg.solver.frame_substeps == 0, "chunks must tile the horizon and the loss frames");
    settle_all(s.cfg, /*headless=*/true);
    settle_pose(s.cfg, /*headless=*/true);
    s.world  = prepare_world(s.cfg);
    s.dt     = 1.0 / (s.cfg.solver.FPS * s.cfg.solver.frame_substeps);
    s.target = { s.cfg.target_k().stretch, s.cfg.target_k().bend, s.cfg.world.contact.friction };
    s.target_tape = simulate(s, s.target, 0, steps, nullptr).tape;
    return s;
}

using ChunkVelocities = std::vector<RealVecX>; // one start velocity per chunk

int n_chunks(const Scene& s) { return ((int)s.target_tape.positions.size() - 1) / kChunkSteps; }

RealVecX tape_vec(const PointsX& p) { return Eigen::Map<const RealVecX>(p.data(), p.size()); }

ChunkVelocities initial_velocities(const Scene& s, VelInit init)
{
    const int S = s.cfg.solver.frame_substeps;
    const auto& X = s.target_tape.positions;
    ChunkVelocities v;
    for (int j = 0; j < n_chunks(s); ++j)
    {
        const int f = j * kChunkSteps;
        if (init == VelInit::Target)    v.push_back(tape_vec(s.target_tape.velocities[f]));
        else if (init == VelInit::Zero) v.push_back(RealVecX::Zero(X[f].size()));
        else if (f >= S)                v.push_back((tape_vec(X[f]) - tape_vec(X[f - S])) / (S * s.dt)); // backward frame difference
        else                            v.push_back((tape_vec(X[f + S]) - tape_vec(X[f])) / (S * s.dt)); // chunk 0: forward
    }
    return v;
}

// RMS of a velocity difference over all chunks, split into particles in contact at the chunk's first step and the others.
struct VelocityError { Real free = 0.0, contact = 0.0; };

struct VelocityErrorSum
{
    Real sf = 0, sc = 0;
    long nf = 0, nc = 0;

    void add(const RealVecX& d, const Contacts& contacts)
    {
        std::vector<bool> in_contact(d.size() / 3, false);
        for (const Contact& c : contacts) in_contact[c.particle] = true;
        for (size_t i = 0; i < in_contact.size(); ++i)
        {
            const Real e2 = d.segment<3>(3 * i).squaredNorm();
            if (in_contact[i]) { sc += e2; ++nc; } else { sf += e2; ++nf; }
        }
    }
    VelocityError rms() const { return { std::sqrt(sf / std::max(nf, 1L)), std::sqrt(sc / std::max(nc, 1L)) }; }
};

// The start velocity error itself (includes the parts the implicit step filters out).
VelocityError velocity_error(const Scene& s, const ChunkVelocities& v0)
{
    VelocityErrorSum sum;
    for (size_t j = 0; j < v0.size(); ++j)
    {
        const int f = (int)j * kChunkSteps;
        sum.add(v0[j] - tape_vec(s.target_tape.velocities[f]), s.target_tape.contacts[f]);
    }
    return sum.rms();
}

// frame_err: guess vs target velocity one frame (substeps steps) into each chunk: the part of the v0 error the motion keeps.
struct Evaluation { Real loss = 0.0, penalty = 0.0; Theta grad{}; ChunkVelocities grad_v; VelocityError frame_err; double fwd_s = 0.0, bwd_s = 0.0;
                    long fwd_it = 0, adj_it = 0, n_steps = 0; int fwd_max = 0, adj_max = 0, capped = 0; }; // solver iterations per step; capped = steps that hit kForwardCap / kAdjointCap

// The windowed loss, dL/dtheta and dL/dv0 per chunk: every chunk restarts from the target's x with start velocity v0[j].
Evaluation evaluate(Scene& s, const Theta& th, const ChunkVelocities& v0)
{
    Evaluation e;
    VelocityErrorSum frame_sum;
    std::vector<RealVecX> continuity_grad;
    const int S = s.cfg.solver.frame_substeps;
    for (int j = 0; j < n_chunks(s); ++j)
    {
        const int first = j * kChunkSteps;
        auto t0 = std::chrono::steady_clock::now();
        SimRunResult guess = simulate(s, th, first, kChunkSteps, &s.target_tape, &v0[j]);
        e.fwd_s += seconds_since(t0);
        for (const StepResidual& r : guess.tape.forward_residual)
        {
            e.fwd_it += r.iters; e.fwd_max = std::max(e.fwd_max, r.iters); e.capped += r.iters >= kForwardCap; ++e.n_steps;
        }
        frame_sum.add(tape_vec(guess.tape.velocities[S]) - tape_vec(s.target_tape.velocities[first + S]), s.target_tape.contacts[first]);
        Loss loss(guess.tape, s.target_tape, s.cfg.solver.frame_substeps, first);
        if (s.centered) // L = sum ||d_i - mean d||^2 / dofs; its gradient is the plain one minus its per-frame mean, and diff = g dofs / 2
        {
            loss.total = 0.0;
            for (RealVecX& g : loss.dloss_dx)
            {
                Eigen::Map<PointsX> G(g.data(), g.size() / 3, 3);
                G.rowwise() -= G.colwise().mean();
                loss.total += g.squaredNorm() * Real(g.size()) / 4.0;
            }
        }
        if (s.beta > 0.0 && s.prior == VelPrior::Continuity && j + 1 < n_chunks(s))
        {
            const int T = kChunkSteps;
            const RealVecX c = v0[j + 1] - (tape_vec(guess.tape.positions[T]) - tape_vec(guess.tape.positions[T - 1])) / s.dt;
            e.penalty += 0.5 * s.beta * c.squaredNorm();
            loss.dloss_dx[T]     -= (s.beta / s.dt) * c; // dP/dv_end = -beta c, v_end = (x_T - x_{T-1}) / h
            loss.dloss_dx[T - 1] += (s.beta / s.dt) * c;
            continuity_grad.push_back(s.beta * c);       // dP/dv0[j+1], added after the loop
        }
        t0 = std::chrono::steady_clock::now();
        s.world.collision.contact.friction = th[2];
        const BackwardGradContact g = backward_pd_contact(guess.obj, s.world.collision, guess.tape, loss, s.cfg.solver.gravity, kAdjointCap, s.dt,
                                                          nullptr, false, kTol);
        e.bwd_s += seconds_since(t0);
        for (int n : g.adjoint_iters) { e.adj_it += n; e.adj_max = std::max(e.adj_max, n); e.capped += n >= kAdjointCap; }
        e.loss += loss.total;
        e.grad[0] += g.dphi_dk.stretch;
        e.grad[1] += g.dphi_dk.bend;
        e.grad[2] += g.dphi_dmu;
        e.grad_v.push_back(g.dphi_dv);
    }
    for (size_t j = 0; j < continuity_grad.size(); ++j) e.grad_v[j + 1] += continuity_grad[j];
    if (s.beta > 0.0 && s.prior == VelPrior::Frame)
        for (size_t j = 0; j < v0.size(); ++j)
        {
            const RealVecX c = v0[j] - s.v_ref[j];
            e.penalty += 0.5 * s.beta * c.squaredNorm();
            e.grad_v[j] += s.beta * c;
        }
    e.loss += e.penalty; // e.loss is what the optimizer minimizes; data loss = loss - penalty
    e.frame_err = frame_sum.rms();
    return e;
}

// d2L/dv0^2 for a particle that moves freely (x at loss frame f = x0 + f S h v0): 2 sum_f (f S h)^2 / dofs, the Loss normalisation.
Real free_curvature(const Scene& s)
{
    const int S = s.cfg.solver.frame_substeps;
    Real sum = 0.0;
    for (int f = 1; f * S <= kChunkSteps; ++f) sum += std::pow(f * S * s.dt, 2);
    return 2.0 * sum / Real(s.target_tape.positions[0].size());
}

// Adam on u = (log k_s, log k_b, mu); only the optimized coordinates move.
struct Optimizer
{
    std::array<bool, 3> optimized;
    Theta m{}, v{};
    int   t = 0;

    static Theta to_u(const Theta& th)  { return { std::log(th[0]), std::log(th[1]), th[2] }; }
    static Theta to_th(const Theta& u)  { return { std::exp(u[0]), std::exp(u[1]), std::max<Real>(0.0, u[2]) }; } // mu >= 0
    static Theta grad_u(const Theta& th, const Theta& g) { return { g[0] * th[0], g[1] * th[1], g[2] }; }

    Theta step(const Theta& th, const Theta& g)
    {
        ++t;
        Theta u = to_u(th);
        const Theta gu = grad_u(th, g);
        for (int i = 0; i < 3; ++i)
        {
            if (!optimized[i]) continue;
            m[i] = kBeta1 * m[i] + (1 - kBeta1) * gu[i];
            v[i] = kBeta2 * v[i] + (1 - kBeta2) * gu[i] * gu[i];
            const Real lr = kLr[i] * std::pow(kLrDecay, t - 1);
            u[i] -= lr * (m[i] / (1 - std::pow(kBeta1, t))) / (std::sqrt(v[i] / (1 - std::pow(kBeta2, t))) + 1e-30);
        }
        return to_th(u);
    }
};

// Adam on every chunk start velocity coordinate (m/s, linear). A coordinate with zero gradient (normal of a pressing contact) stays put.
struct VelocityOptimizer
{
    ChunkVelocities m, v;
    int t = 0;

    void step(ChunkVelocities& vel, const ChunkVelocities& g)
    {
        if (m.empty()) for (const auto& x : vel) { m.push_back(RealVecX::Zero(x.size())); v.push_back(RealVecX::Zero(x.size())); }
        ++t;
        const Real lr = kLrVel * std::pow(kLrDecay, t - 1), c1 = 1 - std::pow(kBeta1, t), c2 = 1 - std::pow(kBeta2, t);
        for (size_t j = 0; j < vel.size(); ++j)
        {
            m[j] = kBeta1 * m[j] + (1 - kBeta1) * g[j];
            v[j] = kBeta2 * v[j].array() + (1 - kBeta2) * g[j].array().square();
            vel[j].array() -= lr * (m[j].array() / c1) / ((v[j].array() / c2).sqrt() + 1e-30);
        }
    }
};

RealVecX flatten(const ChunkVelocities& v)
{
    long n = 0;
    for (const auto& x : v) n += x.size();
    RealVecX out(n);
    n = 0;
    for (const auto& x : v) { out.segment(n, x.size()) = x; n += x.size(); }
    return out;
}

ChunkVelocities unflatten(const RealVecX& flat, const ChunkVelocities& shape)
{
    ChunkVelocities out;
    long n = 0;
    for (const auto& x : shape) { out.push_back(flat.segment(n, x.size())); n += x.size(); }
    return out;
}

// L-BFGS on all chunk start velocities at once (the chunks are independent, so their curvature pairs do not mix).
// step() moves v0 along the two-loop direction with a backtracking line search and returns the evaluation at the new v0.
struct Lbfgs
{
    Real inv_lambda;
    std::deque<RealVecX> S, Y;
    int evaluations = 0;
    bool stalled = false; // a step failed with an empty memory: retrying would repeat the same steepest-descent step

    RealVecX direction(const RealVecX& g) const
    {
        RealVecX q = g;
        std::vector<Real> a(S.size());
        for (int i = (int)S.size() - 1; i >= 0; --i) { a[i] = S[i].dot(q) / Y[i].dot(S[i]); q -= a[i] * Y[i]; }
        const Real gamma = S.empty() ? inv_lambda : S.back().dot(Y.back()) / Y.back().squaredNorm();
        RealVecX r = gamma * q;
        for (size_t i = 0; i < S.size(); ++i) r += S[i] * (a[i] - Y[i].dot(r) / Y[i].dot(S[i]));
        return -r;
    }

    // One step from x (loss e, gradient g); eval(x) evaluates a point, grad(evaluation) gives its gradient in x's coordinates.
    template <class Eval, class Grad>
    Evaluation step(RealVecX& x, const Evaluation& e, const RealVecX& g, Eval&& eval, Grad&& grad)
    {
        const RealVecX d = direction(g);
        const Real slope = g.dot(d);
        Evaluation trial;
        Real alpha = 1.0;
        bool ok = false;
        for (int k = 0; k < 10 && !ok; ++k)
        {
            if (k > 0) alpha *= 0.5;
            trial = eval(RealVecX(x + alpha * d));
            ++evaluations;
            ok = trial.loss <= e.loss + kArmijo * alpha * slope;
        }
        if (!ok) // no sufficient decrease in 10 halvings: stay at x and restart from the scaled steepest descent
        {
            std::printf("[lbfgs] no Armijo step in 10 halvings, memory reset\n");
            stalled = S.empty();
            S.clear(); Y.clear();
            return e;
        }
        const RealVecX s = alpha * d, y = grad(trial) - g;
        if (s.dot(y) > 1e-12 * s.norm() * y.norm()) // keep only curvature pairs that keep the inverse Hessian positive
        {
            S.push_back(s); Y.push_back(y);
            if ((int)S.size() > kLbfgsMemory) { S.pop_front(); Y.pop_front(); }
        }
        x += s;
        return trial;
    }
};

Theta rel_errors(const Theta& th, const Theta& target) { Theta e; for (int i = 0; i < 3; ++i) e[i] = (th[i] - target[i]) / target[i]; return e; }

Real max_abs_optimized(const Theta& e, const std::array<bool, 3>& on) { Real m = 0.0; for (int i = 0; i < 3; ++i) if (on[i]) m = std::max(m, std::abs(e[i])); return m; }

Real grad_norm_u(const Theta& th, const Evaluation& e, const std::array<bool, 3>& on)
{
    const Theta gu = Optimizer::grad_u(th, e.grad);
    Real n = 0.0;
    for (int i = 0; i < 3; ++i) if (on[i]) n += gu[i] * gu[i];
    return std::sqrt(n);
}

std::ofstream open_log(const std::string& row, const Scene& s, const Experiment& ex, const Theta& th0)
{
    const std::string dir = std::string(OPT_RESULTS_DIR) + "/chunk_opt";
    std::filesystem::create_directories(dir);
    const std::string path = dir + "/row" + row + ".csv";
    std::ofstream log(path);
    log << std::setprecision(17)
        << "# row " << row << "  steps " << ex.steps << "  chunk_steps " << kChunkSteps << "  substeps " << s.cfg.solver.frame_substeps << "  tol " << kTol << "\n";
    for (int i = 0; i < 3; ++i)
        log << "# " << kNames[i] << (ex.optimized[i] ? "" : " (fixed)") << "  target " << s.target[i] << "  initial " << th0[i] << "\n";
    log << "iter,evals,loss,k_stretch,k_bend,mu,err_stretch,err_bend,err_mu,grad_norm_u,rms_v0_free,rms_v0_contact,rms_vframe_free,rms_vframe_contact,fwd_s,bwd_s,penalty,fwd_iters_mean,fwd_iters_max,adj_iters_mean,adj_iters_max,steps_capped\n";
    std::printf("[opt] log %s\n", path.c_str());
    return log;
}

void report(std::ofstream& log, int it, int evals, const Theta& th, const Theta& err, const Evaluation& e, Real gnorm, const VelocityError& ve)
{
    log << it << ',' << evals << ',' << e.loss;
    for (Real x : th)  log << ',' << x;
    for (Real x : err) log << ',' << x;
    log << ',' << gnorm << ',' << ve.free << ',' << ve.contact << ',' << e.frame_err.free << ',' << e.frame_err.contact << ',' << e.fwd_s << ',' << e.bwd_s << ',' << e.penalty
        << ',' << Real(e.fwd_it) / std::max(e.n_steps, 1L) << ',' << e.fwd_max << ',' << Real(e.adj_it) / std::max(e.n_steps, 1L) << ',' << e.adj_max << ',' << e.capped << '\n';
    log.flush();
    std::printf("[opt] it %3d ev %3d  L %.4e (P %.2e)  theta (%.5g, %.5g, %.4g)  rel err (%+.2e, %+.2e, %+.2e)  |g_u| %.2e  dv0 %.2e/%.2e  dv@frame %.2e/%.2e (free/contact)  fwd %.0fs bwd %.0fs  iters fwd %.0f/%d adj %.0f/%d (mean/max) capped %d\n",
                it, evals, e.loss, e.penalty, th[0], th[1], th[2], err[0], err[1], err[2], gnorm, ve.free, ve.contact, e.frame_err.free, e.frame_err.contact, e.fwd_s, e.bwd_s,
                Real(e.fwd_it) / std::max(e.n_steps, 1L), e.fwd_max, Real(e.adj_it) / std::max(e.n_steps, 1L), e.adj_max, e.capped);
    std::fflush(stdout);
}
}

int main(int argc, char** argv)
{
    ASSERT(argc >= 3, "usage: chunk_stiffness_opt <config.conf> <row 1..47|15a|15b|17b> [evaluations=row budget | fd] [probe]");
    const std::string row = argv[2];
    int index = -1;
    for (int i = 0; i < (int)std::size(EXPERIMENTS); ++i) if (row_name(i) == row) index = i;
    ASSERT(index >= 0, "unknown row " << row);
    const Experiment& ex = EXPERIMENTS[index];
    const bool fd_check = argc > 3 && std::string(argv[3]) == "fd";
    kTol = fd_check ? 1e-11 : ex.tol;
    kChunkSteps = ex.chunk;
    kForwardCap = kAdjointCap = ex.cap;
    const int iters = argc > 3 && !fd_check ? std::stoi(argv[3]) : ex.budget; // budget of loss + gradient evaluations after the first
    const bool probe = argc > 4 && std::string(argv[4]) == "probe"; // after the run: slopes along the steepest-descent step where it stopped

    Scene s = load_scene(argv[1], fd_check ? 2 * kChunkSteps : ex.steps); // fd: two chunks, one continuity term, fewer contact-feature jumps to straddle
    s.centered = ex.centered;
    std::printf("[opt] row %s: %d steps = %d chunks of %d, target theta (%.5g, %.5g, %.4g)\n", row.c_str(), ex.steps, ex.steps / kChunkSteps, kChunkSteps,
                s.target[0], s.target[1], s.target[2]);
    std::printf("[opt] windowed loss at the target theta (must be 0): %.3e\n", evaluate(s, s.target, initial_velocities(s, VelInit::Target)).loss);
    if (ex.noise > 0.0)
    {
        std::mt19937_64 rng(1234);
        std::normal_distribution<Real> n01;
        for (PointsX& X : s.target_tape.positions) // every step: chunk starts, loss frames and frame-difference velocities all see it
        {
            const Vec3 shift(n01(rng), n01(rng), n01(rng));
            for (Index i = 0; i < X.rows(); ++i)
                for (int c = 0; c < 3; ++c) X(i, c) += ex.noise * (ex.rigid ? shift[c] : n01(rng));
        }
        std::printf("[opt] noise %.1f mm %s; loss at the target theta and true v (the noise floor): %.3e\n", ex.noise * 1e3,
                    ex.rigid ? "rigid per frame" : "per particle", evaluate(s, s.target, initial_velocities(s, VelInit::Target)).loss);
    }

    Theta th;
    for (int i = 0; i < 3; ++i) th[i] = ex.mult[i] * s.target[i];
    std::ofstream log = open_log(row, s, ex, th);
    Optimizer opt{ ex.optimized };
    const bool fit_v    = ex.vel != VelInit::Target && ex.vel_opt != VelOpt::None;
    const bool theta_on = ex.optimized != std::array<bool, 3>{};
    ChunkVelocities v0 = initial_velocities(s, ex.vel);
    VelocityOptimizer adam_v;
    const Real lambda = free_curvature(s);
    Lbfgs lbfgs{ 1.0 / lambda };
    s.beta = ex.beta * lambda;
    s.prior = ex.prior;
    s.v_ref = initial_velocities(s, VelInit::Frame); // after the noise: what the data gives
    if (s.beta > 0.0) std::printf("[opt] velocity penalty %s, beta %.3g lambda\n", ex.prior == VelPrior::Frame ? "toward the frame difference" : "continuity", ex.beta);
    if (fd_check)
    {
        std::mt19937_64 rng(7);
        std::normal_distribution<Real> n01;
        Theta dth;
        for (Real& x : dth) x = n01(rng);
        ChunkVelocities dv = v0;
        for (RealVecX& x : dv) for (Index i = 0; i < x.size(); ++i) x[i] = n01(rng);
        const Evaluation e0 = evaluate(s, th, v0);
        Real analytic = 0.0; // along u = (log k_s, log k_b, mu) for theta and v0 directly
        const Theta gu = Optimizer::grad_u(th, e0.grad);
        for (int i = 0; i < 3; ++i) analytic += gu[i] * dth[i];
        for (size_t j = 0; j < v0.size(); ++j) analytic += e0.grad_v[j].dot(dv[j]);
        for (Real eps : { 1e-4, 1e-5, 1e-6, 1e-7 })
        {
            Real l[2];
            for (int sg = 0; sg < 2; ++sg)
            {
                const Real h = sg ? -eps : eps;
                Theta u = Optimizer::to_u(th);
                for (int i = 0; i < 3; ++i) u[i] += h * dth[i];
                ChunkVelocities v = v0;
                for (size_t j = 0; j < v.size(); ++j) v[j] += h * dv[j];
                l[sg] = evaluate(s, Optimizer::to_th(u), v).loss;
            }
            const Real fd = (l[0] - l[1]) / (2 * eps);
            std::printf("[fd] eps %.0e  fd %+.10e  analytic %+.10e  rel_err %.2e  (penalty %.3e of L %.3e)\n", eps, fd, analytic,
                        std::abs(fd - analytic) / std::abs(analytic), e0.penalty, e0.loss);
        }
        return 0;
    }
    if (fit_v) std::printf("[opt] velocity optimizer %s, free-particle curvature lambda %.4e (GD step 1/lambda %.4e)\n",
                           ex.vel_opt == VelOpt::Adam ? "Adam" : ex.vel_opt == VelOpt::GD ? "GD" : ex.vel_opt == VelOpt::Joint ? "joint L-BFGS (theta + v)" : ex.vel_opt == VelOpt::VarPro ? "variable projection" : "L-BFGS", lambda, 1.0 / lambda);

    Evaluation e = evaluate(s, th, v0);
    int evals = 0; // evaluations after the first
    Lbfgs lth{ 1.0 / lambda }; // VarPro: theta on w = kThetaScale * u, as in the joint L-BFGS
    auto fit_velocities = [&](const Theta& t, ChunkVelocities& v, Evaluation ev) {
        Lbfgs lv{ 1.0 / lambda };
        RealVecX x = flatten(v);
        while (lv.evaluations < kInnerMaxEvals)
        {
            const Real before = ev.loss;
            ev = lv.step(x, ev, flatten(ev.grad_v), [&](const RealVecX& z) { return evaluate(s, t, unflatten(z, v)); },
                         [](const Evaluation& r) { return flatten(r.grad_v); });
            if (lv.stalled || before - ev.loss < kInnerRelTol * before) break;
        }
        v = unflatten(x, v);
        evals += lv.evaluations;
        return ev;
    };
    if (ex.vel_opt == VelOpt::VarPro) e = fit_velocities(th, v0, e);
    for (int it = 0;; ++it)
    {
        const Theta err = rel_errors(th, s.target);
        report(log, it, evals, th, err, e, grad_norm_u(th, e, ex.optimized), velocity_error(s, v0));
        // theta rows stop on theta alone (v keeps an unobservable per-step jitter); velocity-only rows on the error one frame in
        const bool from_truth = ex.mult == Theta{ 1, 1, 1 }; // noise-floor rows run the whole budget
        const bool done = theta_on ? !from_truth && max_abs_optimized(err, ex.optimized) < kStopRelErr : (!fit_v || e.frame_err.free < kStopVel);
        if (done) { std::printf("[opt] RECOVERED at it %d\n", it); return 0; }
        if (lbfgs.stalled || lth.stalled) { std::printf("[opt] line search failed from steepest descent at it %d, stopping\n", it); break; }
        if (evals >= iters) break;
        if (fit_v && ex.vel_opt == VelOpt::LBFGS)
        {
            const int before = lbfgs.evaluations;
            RealVecX x = flatten(v0);
            do e = lbfgs.step(x, e, flatten(e.grad_v), [&](const RealVecX& z) { return evaluate(s, th, unflatten(z, v0)); },
                              [](const Evaluation& t) { return flatten(t.grad_v); });
            while (theta_on && lbfgs.evaluations - before < kInnerVelEvals);
            v0 = unflatten(x, v0);
            evals += lbfgs.evaluations - before;
            if (!theta_on) continue;
        }
        if (ex.vel_opt == VelOpt::VarPro)
        {
            auto theta_of = [&](const RealVecX& z) {
                Theta u = Optimizer::to_u(th);
                for (int i = 0; i < 3; ++i) if (ex.optimized[i]) u[i] = z[i] / kThetaScale;
                return Optimizer::to_th(u);
            };
            auto grad_w = [&](const Evaluation& r, const Theta& at) {
                const Theta gu = Optimizer::grad_u(at, r.grad);
                RealVecX g(3);
                for (int i = 0; i < 3; ++i) g[i] = ex.optimized[i] ? gu[i] / kThetaScale : 0.0;
                return g;
            };
            RealVecX x(3);
            const Theta u = Optimizer::to_u(th);
            for (int i = 0; i < 3; ++i) x[i] = kThetaScale * u[i];
            const RealVecX x_old = x;
            Theta trial_th = th;
            ChunkVelocities trial_v;
            const int before = lth.evaluations;
            e = lth.step(x, e, grad_w(e, th),
                         [&](const RealVecX& z) { trial_th = theta_of(z); trial_v = v0; return fit_velocities(trial_th, trial_v, evaluate(s, trial_th, trial_v)); },
                         [&](const Evaluation& r) { return grad_w(r, trial_th); });
            evals += lth.evaluations - before;
            if (x != x_old) { th = theta_of(x); v0 = trial_v; } // accepted: the last trial is the accepted one
            continue;
        }
        if (ex.vel_opt == VelOpt::Joint)
        {
            const int n = (int)flatten(v0).size();
            auto unpack = [&](const RealVecX& z, Theta& t, ChunkVelocities& v) {
                Theta u{};
                for (int i = 0; i < 3; ++i) u[i] = ex.optimized[i] ? z[i] / kThetaScale : Optimizer::to_u(th)[i];
                t = Optimizer::to_th(u);
                v = unflatten(z.tail(n), v0);
            };
            auto grad = [&](const Evaluation& t, const Theta& at) {
                RealVecX g(3 + n);
                const Theta gu = Optimizer::grad_u(at, t.grad);
                for (int i = 0; i < 3; ++i) g[i] = ex.optimized[i] ? gu[i] / kThetaScale : 0.0;
                g.tail(n) = flatten(t.grad_v);
                return g;
            };
            RealVecX x(3 + n);
            const Theta u = Optimizer::to_u(th);
            for (int i = 0; i < 3; ++i) x[i] = kThetaScale * u[i];
            x.tail(n) = flatten(v0);
            Theta trial_th = th;
            const int before = lbfgs.evaluations;
            e = lbfgs.step(x, e, grad(e, th),
                           [&](const RealVecX& z) { ChunkVelocities v; unpack(z, trial_th, v); return evaluate(s, trial_th, v); },
                           [&](const Evaluation& t) { return grad(t, trial_th); });
            unpack(x, th, v0);
            evals += lbfgs.evaluations - before;
            continue;
        }
        th = opt.step(th, e.grad);
        if (fit_v && ex.vel_opt == VelOpt::Adam) adam_v.step(v0, e.grad_v);
        if (fit_v && ex.vel_opt == VelOpt::GD) for (size_t j = 0; j < v0.size(); ++j) v0[j] -= e.grad_v[j] / lambda;
        e = evaluate(s, th, v0);
        ++evals;
    }
    if (probe) // the L-BFGS step from an empty memory is x - alpha g / lambda (theta in kThetaScale * u): is it a descent direction here?
    {
        const Evaluation e0 = evaluate(s, th, v0);
        const Theta gu = Optimizer::grad_u(th, e0.grad);
        Theta dth{};
        Real analytic = 0.0;
        for (int i = 0; i < 3; ++i) if (ex.optimized[i]) { dth[i] = -gu[i] / (kThetaScale * kThetaScale); analytic += gu[i] * dth[i]; }
        const Real theta_part = analytic;
        ChunkVelocities dv = e0.grad_v;
        for (size_t j = 0; j < dv.size(); ++j) { dv[j] = -dv[j]; analytic += e0.grad_v[j].dot(dv[j]); }
        auto loss_at = [&](Real t) {
            Theta u = Optimizer::to_u(th);
            for (int i = 0; i < 3; ++i) u[i] += t * dth[i];
            ChunkVelocities v = v0;
            for (size_t j = 0; j < v.size(); ++j) v[j] += t * dv[j];
            return evaluate(s, Optimizer::to_th(u), v).loss;
        };
        std::printf("[probe] L %.10e  analytic slope %+.6e  (theta part %+.3e)\n", e0.loss, analytic, theta_part);
        for (Real a : { 1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6 })
        {
            const Real h = a / lambda, lp = loss_at(h), lm = loss_at(-h);
            std::printf("[probe] step %.0e/lambda  dL %+.4e  one-sided %+.6e  central %+.6e  analytic %+.6e\n", a, lp - e0.loss, (lp - e0.loss) / h,
                        (lp - lm) / (2 * h), analytic);
            std::fflush(stdout);
        }
    }
    std::printf("[opt] not recovered in %d evaluations\n", iters);
    return 1;
}
