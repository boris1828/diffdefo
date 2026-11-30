#pragma once

// `diffpd --run <file.conf> [--settle]`: windowless forward run of a saved config, then timing stats. Always forward only (guess stiffness),
// whatever run_mode the file says. --settle first runs every settle phase (seams, cloth, pose) like the "Run all" button.

#include "app/config_io.h"
#include "driver/settle.h"
#include "solver/dispatch.h"

#include <chrono>
#include <cstdio>

inline int run_launcher(const std::string& path, bool settle)
{
    AppConfig cfg;
    ASSERT(load_config(path, cfg), "cannot load config " << path);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto since = [&](auto t0) { return std::chrono::duration<double>(now() - t0).count(); };

    double t_settle = 0.0;
    if (settle)
    {
        const auto t0 = now();
        ASSERT(settle_all(cfg, /*headless=*/true) && settle_pose(cfg, /*headless=*/true), "settle failed");
        t_settle = since(t0);
    }

    WorldSetup world = prepare_world(cfg);
    world.collision.collect_backward = false;
    const int  substeps = cfg.solver.FPS * cfg.solver.frame_substeps;
    const Real dt       = 1.0 / substeps;
    const int  n_steps  = substeps * cfg.solver.secs;

    Object obj = build_run_cloth(cfg, cfg.guess_k());
    construct_pd_lhs(obj, dt);
    attach_waist(obj, world, cfg.start_frame());

    Tape tape;
    stage_timer.reset();
    stage_timer.enabled = true;
    const auto t0 = now();
    simulate_forward(obj, world.collision, cfg.solver, n_steps, tape, "run", /*export_obj=*/false, /*verbose=*/false, nullptr,
                     cfg.world.compute_unresolved ? cfg.world.unresolved_contact_threshold : -1.0, cfg.first_step());
    const double t_sim = since(t0);
    stage_timer.enabled = false;

    std::printf("[run] %s: %d particles, %d steps x %d iters, dt %g\n", path.c_str(), (int)obj.num_particles(), n_steps, cfg.solver.n_iters, dt);
    if (settle) std::printf("[run] settle   %8.2f s\n", t_settle);
    std::printf("[run] forward  %8.2f s  (%.3f ms/step, %.2fx real time)\n", t_sim, 1e3 * t_sim / n_steps, (n_steps * dt) / t_sim);
    for (const StageShare& s : stage_timer.shares("loop", "viewer_callback"))
        std::printf("[run]   %-12s %5.1f %%\n", s.name.c_str(), 100.0 * s.fraction);
    return 0;
}
