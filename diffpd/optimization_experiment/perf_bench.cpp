// Speed of one forward + backward run of a config, per solver variant, and whether the variants give the same numbers.
// usage: perf_bench <config.conf> [steps = 24] [reps = 2] [tri_h = 0 (keep the config's)]
// The start pose is the full settle with the target k (as in the app). Target = the config's target k; guess = stretch x1.2,
// bend x0.8 (non-zero loss and gradients). Early stop at tol 1e-8, caps 3000 (chunk_stiffness_opt's values). The variants run
// alternating, rep after rep, so load from other processes hits all of them; the best rep is reported.
#define main diffpd_main
#include "diffpd.cpp"
#undef main

namespace
{
const Real kTol = 1e-8;
const int  kCap = 3000;

struct Variant { const char* name; int cpu_threads; GlobalSolve global_solve; };

struct Result
{
    double setup = 1e30, fwd = 1e30, bwd = 1e30;  // seconds, best of reps
    double fwd_iters = 0.0, adj_iters = 0.0;      // per step
    std::vector<StageShare> shares;              // forward stages, of the best forward rep
    RealVecX x; Real loss = 0.0; BackwardGradContact grad;
};

double seconds_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Real rel_diff(const RealVecX& a, const RealVecX& b) { return (a - b).cwiseAbs().maxCoeff() / std::max(b.cwiseAbs().maxCoeff(), 1e-300); }
Real rel_diff(Real a, Real b) { return std::abs(a - b) / std::max(std::abs(b), 1e-300); }
}

int main(int argc, char** argv)
{
    ASSERT(argc >= 2, "usage: perf_bench <config.conf> [steps = 24] [reps = 2] [tri_h = 0]");
    const int  steps = argc > 2 ? std::stoi(argv[2]) : 24;
    const int  reps  = argc > 3 ? std::stoi(argv[3]) : 2;
    const Real tri_h = argc > 4 ? std::stod(argv[4]) : 0.0;
    AppConfig cfg;
    ASSERT(load_config(argv[1], cfg), "cannot load config " << argv[1]);
    if (tri_h > 0.0) cfg.cloth.tri_h = tri_h;
    cfg.run_mode = RunMode::GuessTargetBackward; // settle with the target k
    cfg.solver.contact_method = ContactMethod::Impulse;

    const std::vector<Variant> variants = { { "serial", 1, GlobalSolve::ScalarAvx2 }, { "threads", 0, GlobalSolve::ScalarAvx2 } };

    settle_all(cfg, /*headless=*/true);
    settle_pose(cfg, /*headless=*/true);
    WorldSetup world = prepare_world(cfg);
    const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const Stiffness kt = cfg.target_k();
    Stiffness kg = kt; kg.stretch *= 1.2; kg.bend *= 0.8;

    auto forward = [&](const AppConfig& c, const Stiffness& k, Object& obj, Tape& tape)
    {
        pd_contact(obj, world.collision, dt, c.solver.gravity, kCap, steps, c.solver.frame_substeps, tape, "perf_bench",
                   /*export_obj=*/false, /*verbose=*/false, nullptr, -1.0, /*frozen=*/false, c.first_step(), kTol);
    };
    Tape target;
    {
        AppConfig c = cfg; c.solver.cpu_threads = variants[0].cpu_threads; c.solver.global_solve = variants[0].global_solve;
        Object obj = build_run_cloth(c, kt);
        construct_pd_lhs(obj, dt);
        attach_waist(obj, world, c.start_frame());
        forward(c, kt, obj, target);
    }
    std::printf("[bench] %s: %lld particles, %d steps, %d reps\n", argv[1], (long long)target.positions[0].rows(), steps, reps);

    std::vector<Result> res(variants.size());
    for (int rep = 0; rep < reps; ++rep)
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            AppConfig c = cfg; c.solver.cpu_threads = variants[vi].cpu_threads; c.solver.global_solve = variants[vi].global_solve;
            Result& r = res[vi];
            Object obj = build_run_cloth(c, kg);
            auto t0 = std::chrono::steady_clock::now();
            construct_pd_lhs(obj, dt);
            r.setup = std::min(r.setup, seconds_since(t0));
            attach_waist(obj, world, c.start_frame());

            Tape tape;
            stage_timer.reset(); stage_timer.enabled = true;
            t0 = std::chrono::steady_clock::now();
            forward(c, kg, obj, tape);
            const double fwd = seconds_since(t0);
            stage_timer.enabled = false;
            if (fwd < r.fwd) { r.fwd = fwd; r.shares = stage_timer.shares("loop", "viewer_callback"); }
            r.fwd_iters = 0.0;
            for (const StepResidual& s : tape.forward_residual) r.fwd_iters += s.iters;
            r.fwd_iters /= tape.forward_residual.size();

            const Loss loss(tape, target, c.solver.frame_substeps);
            t0 = std::chrono::steady_clock::now();
            r.grad = backward_pd_contact(obj, world.collision, tape, loss, c.solver.gravity, kCap, dt, nullptr, false, kTol);
            r.bwd = std::min(r.bwd, seconds_since(t0));
            r.adj_iters = 0.0;
            for (int i : r.grad.adjoint_iters) r.adj_iters += i;
            r.adj_iters /= r.grad.adjoint_iters.size();
            r.x = obj.x; r.loss = loss.total;
            std::printf("[rep %d] %-12s fwd %.2f s  bwd %.2f s\n", rep, variants[vi].name, fwd, seconds_since(t0));
            std::fflush(stdout);
        }

    const Result& s = res[0];
    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const Result& r = res[vi];
        const double fwd_it = r.fwd / (steps * r.fwd_iters), bwd_it = r.bwd / (steps * r.adj_iters);
        std::printf("\n%-12s setup %.3f s | fwd %.2f s, %.0f it/step, %.3f ms/it | bwd %.2f s, %.0f it/step, %.3f ms/it\n", variants[vi].name,
                    r.setup, r.fwd, r.fwd_iters, 1e3 * fwd_it, r.bwd, r.adj_iters, 1e3 * bwd_it);
        std::printf("             fwd stages:");
        for (const StageShare& sh : r.shares) std::printf(" %s %.0f%%", sh.name.c_str(), 100.0 * sh.fraction);
        std::printf("\n");
        if (vi == 0) continue;
        std::printf("             speedup vs %s: total %.2fx | per iteration fwd %.2fx, bwd %.2fx\n", variants[0].name,
                    (s.setup + s.fwd + s.bwd) / (r.setup + r.fwd + r.bwd),
                    (s.fwd / (steps * s.fwd_iters)) / fwd_it, (s.bwd / (steps * s.adj_iters)) / bwd_it);
        if (r.x == s.x && r.loss == s.loss && r.grad.dphi_dk.stretch == s.grad.dphi_dk.stretch && r.grad.dphi_dk.bend == s.grad.dphi_dk.bend
            && r.grad.dphi_dmu == s.grad.dphi_dmu)
            std::printf("             bitwise identical to %s\n", variants[0].name);
        else
            std::printf("             max rel diff vs %s: x %.2e  loss %.2e  dL/dk_s %.2e  dL/dk_b %.2e  dL/dmu %.2e\n", variants[0].name,
                        rel_diff(r.x, s.x), rel_diff(r.loss, s.loss), rel_diff(r.grad.dphi_dk.stretch, s.grad.dphi_dk.stretch),
                        rel_diff(r.grad.dphi_dk.bend, s.grad.dphi_dk.bend), rel_diff(r.grad.dphi_dmu, s.grad.dphi_dmu));
    }
    return 0;
}
