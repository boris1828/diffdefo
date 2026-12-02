#pragma once

// Physical parameters theta <-> optimizer coordinates u, per component: log (a positive parameter such as a stiffness: a step in u is a
// relative change) or linear clamped at >= 0 (such as a friction coefficient, which may reach 0). Depends only on core/.

#include "core/diffpd_core.h"

#include <vector>

struct ParamMap
{
    std::vector<bool> log; // one per component

    RealVecX to_u(const RealVecX& th) const
    {
        RealVecX u = th;
        for (Index i = 0; i < th.size(); ++i) if (log[i]) u[i] = std::log(th[i]);
        return u;
    }
    RealVecX to_theta(const RealVecX& u) const
    {
        RealVecX th = u;
        for (Index i = 0; i < u.size(); ++i) th[i] = log[i] ? std::exp(u[i]) : std::max<Real>(0.0, u[i]);
        return th;
    }
    // dL/du from dL/dtheta at theta (d theta / du = theta for a log component, 1 otherwise).
    RealVecX grad_u(const RealVecX& th, const RealVecX& g) const
    {
        RealVecX gu = g;
        for (Index i = 0; i < g.size(); ++i) if (log[i]) gu[i] *= th[i];
        return gu;
    }
};
