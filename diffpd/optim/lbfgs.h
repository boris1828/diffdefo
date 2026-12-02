#pragma once

// L-BFGS with a backtracking Armijo line search on a flat parameter vector; knows nothing about the simulation. Depends only on core/.
// Moved in general form from optimization_experiment/chunk_stiffness_opt.cpp (which keeps its own copy).

#include "core/diffpd_core.h"

#include <deque>
#include <vector>

struct Lbfgs
{
    Real inv_lambda;       // initial inverse Hessian (a scale): the first step is -inv_lambda g
    int  memory = 10;      // curvature pairs kept
    Real armijo = 1e-4;    // sufficient-decrease constant
    int  max_halvings = 10;
    std::deque<RealVecX> S, Y;
    int  evaluations = 0;  // eval() calls so far
    bool stalled = false;  // the last step failed with an empty memory: retrying would repeat the same steepest-descent step
    bool failed  = false;  // the last step found no Armijo point (x unchanged, memory reset)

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

    // One step from x, whose evaluation is e (any type with a `.loss`) and gradient g. eval(x) evaluates a point; grad(evaluation)
    // gives its gradient in x's coordinates. Returns the evaluation at the new x (e itself when the line search fails).
    template <class E, class Eval, class Grad>
    E step(RealVecX& x, const E& e, const RealVecX& g, Eval&& eval, Grad&& grad)
    {
        const RealVecX d = direction(g);
        const Real slope = g.dot(d);
        E trial;
        Real alpha = 1.0;
        bool ok = false;
        for (int k = 0; k < max_halvings && !ok; ++k)
        {
            if (k > 0) alpha *= 0.5;
            trial = eval(RealVecX(x + alpha * d));
            ++evaluations;
            ok = trial.loss <= e.loss + armijo * alpha * slope;
        }
        failed = !ok;
        if (!ok) // stay at x and restart from the scaled steepest descent
        {
            stalled = S.empty();
            S.clear(); Y.clear();
            return e;
        }
        const RealVecX s = alpha * d, y = grad(trial) - g;
        if (s.dot(y) > 1e-12 * s.norm() * y.norm()) // keep only curvature pairs that keep the inverse Hessian positive
        {
            S.push_back(s); Y.push_back(y);
            if ((int)S.size() > memory) { S.pop_front(); Y.pop_front(); }
        }
        x += s;
        return trial;
    }
};

// A list of vectors (one per chunk) <-> one flat vector, in order.
inline RealVecX flatten(const std::vector<RealVecX>& v)
{
    Index n = 0;
    for (const auto& x : v) n += x.size();
    RealVecX out(n);
    n = 0;
    for (const auto& x : v) { out.segment(n, x.size()) = x; n += x.size(); }
    return out;
}

inline std::vector<RealVecX> unflatten(const RealVecX& flat, const std::vector<RealVecX>& shape)
{
    std::vector<RealVecX> out;
    Index n = 0;
    for (const auto& x : shape) { out.push_back(flat.segment(n, x.size())); n += x.size(); }
    return out;
}
