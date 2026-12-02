#pragma once

// diffpd --ply-run: setup screen (viewer_show_ply_config) -> forward run of a PLY garment from its tracked PC2 start on the
// skinned body -> playback with the PC2 frames drawn as the target. Forward only. Plan: plans/REAL_GARMENT_FIT_PLAN.md.

#include "app/ply_run.h"
#include "driver/run.h"
#include "driver/settle.h"

#include <cstdio>

inline int run_ply_app()
{
    ANIM_DIR = ANIM_DIR_DEFAULT;
    viewer_open();
    PlyRunConfig pc;
    PlyData data;
    while (viewer_show_ply_config(pc, data))
    {
        AppConfig cfg = ply_run_app_config(pc);
        anderson_m = pc.anderson_m;
        CollisionWorld& world = data.world.collision;
        world.contact = cfg.world.contact;
        world.collect_backward = false; // forward only
        const int body_frame = 2 * pc.start_frame;

        Object obj = ply_run_cloth(pc, data);
        if (pc.push_out)
        {
            world.stamp_skinned_body(0, 1, body_frame); // the body where the run starts
            int moved = 0;
            const int still = project_out_of_colliders(world, obj, moved);
            std::printf("[ply-run] push out: %d of %d vertices were inside the %.1f mm shell, %d still inside\n", moved,
                        (int)obj.num_particles(), 1000.0 * pc.thickness, still);
            obj.prev_x = obj.x;
        }

        const Real dt      = 1.0 / (kColliderAnimFPS * pc.substeps);
        const int  n_steps = 2 * pc.n_frames * pc.substeps;
        bool aborted = false;
        stage_timer.reset();
        stage_timer.enabled = true;
        SimRunResult run = run_forward_object(std::move(obj), cfg, dt, n_steps, data.world, "ply", "PLY run", /*verbose=*/false,
                                              aborted, body_frame, pc.tol);
        stage_timer.enabled = false;
        if (aborted) break;

        // First look at the fit: RMS distance per vertex to the PC2 frame, only on the steps that fall on a PC2 frame.
        const Tape target = ply_target_tape(pc, data);
        for (int j = 0; j <= pc.n_frames; j += std::max(1, pc.n_frames / 10))
        {
            const int s = j * 2 * pc.substeps;
            std::printf("[ply-run] frame %3d: RMS distance to the PC2 %.2f mm\n", pc.start_frame + j,
                        1000.0 * std::sqrt((run.tape.positions[s] - target.positions[s]).rowwise().squaredNorm().mean()));
        }
        int iters = 0;
        for (const StepResidual& r : run.tape.forward_residual) iters += r.iters;
        std::printf("[ply-run] %d steps, %.1f iterations per step\n", n_steps, (double)iters / std::max(1, n_steps));

        const ResidualHistory residuals{ {}, run.tape.forward_residual, {} };
        if (!viewer_interactive_playback(run.obj.mesh, run.tape, /*backward=*/nullptr, world, dt, 1, (int)kColliderAnimFPS * pc.substeps,
                                          residuals, stage_timer.shares("loop", "viewer_callback"), run.obj.waist, nullptr, &target))
            break; // window closed; "Back to Setup" loops back
    }
    viewer_close();
    return 0;
}
