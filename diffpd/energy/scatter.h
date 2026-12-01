#pragma once

// Threaded (OpenMP) form of the energies' scatter loops
//     for e: for a: if (dof(e, a) >= 0) b[dof(e, a)] += value(e, a)
// Pass 1 computes every element's values into its own slots, in parallel; pass 2 lets each particle add its own slots in
// ascending (e, a) order, the serial loop's order. So b gets the same bits for any thread count (and, with MSVC, the same bits as
// the serial loop; GCC may fuse the serial loop's multiply-add, see plans/OPENMP_LOCAL_STEP_PLAN.md).
// Rules for compute(e, v): write exactly the expression the serial loop added (a serial `-= x` becomes `v[a] = -(x)`), skip the
// slots of pinned vertices, return false where the serial loop skipped the whole element.
// Not thread-safe per object: the slots are scratch shared by add_forces and add_jacobian_product of one energy.

#include "core/diffpd_core.h"

#include <vector>

template <int K> // slots (vertices) per element
struct Scatter
{
    static constexpr int kParallelMin = 1024; // fewer elements: one thread (fork/join would cost more than it saves)

    std::vector<int>  start, slot; // particle i owns slot[start[i] .. start[i+1]), ascending; slot s = e*K + a
    std::vector<Vec3> val;         // one value per slot
    std::vector<char> on;          // per element: false = the serial loop's `continue`, none of its slots is added

    // dof(e, a): particle of slot a of element e, < 0 = none (pinned vertex, or an unused slot).
    template <class Dof> void build_if_needed(int n_elems, int n_particles, Dof&& dof)
    {
        if ((int)on.size() == n_elems && (int)start.size() == n_particles + 1) return; // shortcut: elements only change at generation, always adding some
        start.assign(n_particles + 1, 0);
        for (int e = 0; e < n_elems; ++e)
            for (int a = 0; a < K; ++a)
                if (dof(e, a) >= 0) ++start[dof(e, a) + 1];
        for (int i = 0; i < n_particles; ++i) start[i + 1] += start[i];
        slot.resize(start[n_particles]);
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int e = 0; e < n_elems; ++e) // ascending e, then a: each particle's list comes out ascending
            for (int a = 0; a < K; ++a)
                if (dof(e, a) >= 0) slot[fill[dof(e, a)]++] = e * K + a;
        val.assign((size_t)n_elems * K, Vec3::Zero());
        on.assign(n_elems, 0);
    }

    template <class Compute> void run(RealVecX& b, Compute&& compute)
    {
        const int n_elems = (int)on.size(), n = (int)start.size() - 1;
        #pragma omp parallel if (n_elems > kParallelMin)
        {
            #pragma omp for schedule(static)
            for (int e = 0; e < n_elems; ++e) on[e] = compute(e, &val[(size_t)e * K]);
            #pragma omp for schedule(static) // implicit barrier above: every slot is written before any particle reads
            for (int i = 0; i < n; ++i)
                for (int p = start[i]; p < start[i + 1]; ++p)
                    if (on[slot[p] / K]) b.segment<3>(3 * i) += val[slot[p]];
        }
    }
};
