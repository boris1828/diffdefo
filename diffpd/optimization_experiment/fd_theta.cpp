// Central-difference check of the analytic dL/dtheta on a real scene: theta = (stretch k, bend k, mu), one at a time.
// stretch k = the spring k (tri_energy springs) or the ARAP k (arap); bend k = the cotangent hinge. L = the app's loss
// (MSE of the guess against the target run, every frame_substeps steps). The start pose is the full settle (seams, cloth,
// pose) with the target k, as in the app, and is the same for every run: it is data, not a function of theta.
// usage: fd_theta <config.conf> <springs|arap> study                         convergence: analytic grads vs substeps / tol
//        fd_theta <config.conf> <springs|arap> fd <substeps> <tol> <steps> [eps...]  FD of each theta at the relative steps eps, over the first
//        <steps> physics steps of the run (0 = the config's secs)
// tol = early-stop tolerance of every forward step (est_rel) and of every adjoint step; the iteration caps are large.
// tol >= 1: a fixed iteration count instead (no early stop: the loss is then a smooth function of theta).
#define main diffpd_main
#include "diffpd.cpp"
#undef main

namespace
{
int kForwardCap = 3000, kAdjointCap = 3000;
int g_steps = 0; // > 0: run only this many physics steps

struct Run
{
    Object obj;
    Tape   tape;
    double seconds = 0.0;
    double mean_iters = 0.0, tail10 = 0.0; // forward iterations per step; mean of the worst 10% est_rel
    size_t contacts = 0;                   // sum over steps: a change between +eps and -eps = the contact set moved
};

// `start` != null: a chunk of `chunk_steps` steps from start's state at step s (x and v injected, clock at run start + s)
Run simulate(const AppConfig& cfg, WorldSetup& world, const Stiffness& k, Real mu, Real tol, const Tape* start = nullptr, int s = 0, int chunk_steps = 0)
{
    const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = start ? chunk_steps : g_steps > 0 ? g_steps : cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    world.collision.contact.friction = mu;
    Run r;
    r.obj = build_run_cloth(cfg, k);
    construct_pd_lhs(r.obj, dt);
    attach_waist(r.obj, world, cfg.start_frame());
    if (start)
    {
        r.obj.x = Eigen::Map<const RealVecX>(start->positions[s].data(),  r.obj.num_dofs());
        r.obj.v = Eigen::Map<const RealVecX>(start->velocities[s].data(), r.obj.num_dofs());
    }
    const auto t0 = std::chrono::steady_clock::now();
    pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, kForwardCap, n_steps, cfg.solver.frame_substeps, r.tape, "fd_theta",
               /*export_obj=*/false, /*verbose=*/false, nullptr, -1.0, /*frozen=*/false, cfg.first_step() + s, tol);
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<Real> est;
    for (const StepResidual& s : r.tape.forward_residual) { est.push_back(s.est_rel); r.mean_iters += s.iters; }
    r.mean_iters /= est.size();
    std::sort(est.begin(), est.end(), std::greater<Real>());
    const size_t n = std::max<size_t>(1, est.size() / 10);
    r.tail10 = std::accumulate(est.begin(), est.begin() + n, 0.0) / n;
    for (const Contacts& c : r.tape.contacts) r.contacts += c.size();
    return r;
}
}

int main(int argc, char** argv)
{
    ASSERT(argc >= 4, "usage: fd_theta <config.conf> <springs|arap> study | fd <substeps> <tol> [eps...]");
    const std::string energy = argv[2], mode = argv[3];
    AppConfig cfg;
    ASSERT(load_config(argv[1], cfg), "cannot load config " << argv[1]);
    ASSERT(cfg.cloth.use_tri() && (energy == "springs" || energy == "arap"), "a Tri cloth, and springs or arap");
    cfg.cloth.tri_energy = energy == "arap" ? TriEnergy::ARAP : TriEnergy::Springs;
    cfg.run_mode = RunMode::GuessTargetBackward; // settle with the target k
    cfg.solver.contact_method = ContactMethod::Impulse;

    auto t0 = std::chrono::steady_clock::now();
    settle_all(cfg, /*headless=*/true);
    settle_pose(cfg, /*headless=*/true);
    std::printf("[fd] %s: settled in %.0f s, run starts at frame %d, %lld particles, %d s, mu %.3g\n", energy.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), cfg.start_frame(),
                (long long)cfg.posed.x.size() / 3, cfg.solver.secs, cfg.world.contact.friction);
    WorldSetup world = prepare_world(cfg);
    const Stiffness kt = cfg.target_k(), kg = cfg.guess_k();
    const Real mu = cfg.world.contact.friction;
    std::printf("[fd] target k (%.6g, %.6g)  guess k (%.6g, %.6g)\n", kt.stretch, kt.bend, kg.stretch, kg.bend);

    // One target + guess + backward pass at these settings: the loss and the analytic gradients.
    struct Base { Run target, guess; Real loss; BackwardGradContact grad; double bwd_s; };
    auto base = [&](int substeps, Real tol)
    {
        cfg.solver.frame_substeps = substeps;
        const Real dt = 1.0 / (cfg.solver.FPS * substeps);
        Base b{ simulate(cfg, world, kt, mu, tol), simulate(cfg, world, kg, mu, tol) };
        const Loss loss(b.guess.tape, b.target.tape, substeps);
        b.loss = loss.total;
        const auto t = std::chrono::steady_clock::now();
        world.collision.contact.friction = mu;
        b.grad = backward_pd_contact(b.guess.obj, world.collision, b.guess.tape, loss, cfg.solver.gravity, kAdjointCap, dt, nullptr, false, tol);
        b.bwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        double adj = 0.0; for (int i : b.grad.adjoint_iters) adj += i;
        std::printf("[base] substeps %d tol %.0e | fwd %.1f s, %.0f it/step, tail10 %.1e | adj %.1f s, %.0f it/step | loss %.10e | dL/dk_s %.10e dL/dk_b %.10e dL/dmu %.10e\n",
                    substeps, tol, b.guess.seconds, b.guess.mean_iters, b.guess.tail10, b.bwd_s, adj / b.grad.adjoint_iters.size(), b.loss,
                    b.grad.dphi_dk.stretch, b.grad.dphi_dk.bend, b.grad.dphi_dmu);
        std::fflush(stdout);
        return b;
    };

    if (mode == "study")
    {
        for (int substeps : { 3, 6 })
            for (Real tol : { 1e-5, 1e-6, 1e-7, 1e-8 })
                base(substeps, tol);
        return 0;
    }

    ASSERT(mode == "fd" && argc >= 7, "fd <substeps> <tol> <steps> [eps...]");
    const int  substeps = std::stoi(argv[4]);
    Real tol = std::stod(argv[5]);
    if (tol >= 1.0) { kForwardCap = kAdjointCap = (int)tol; tol = 0.0; }
    g_steps = std::stoi(argv[6]);
    std::vector<Real> eps;
    for (int i = 7; i < argc; ++i) eps.push_back(std::stod(argv[i]));
    if (eps.empty()) eps = { 1e-2, 1e-3, 1e-4, 1e-5, 1e-6 };

    const Base b = base(substeps, tol);
    const char* names[3] = { energy == "arap" ? "k_arap" : "k_spring", "k_bend", "mu" };
    const Real analytic[3] = { b.grad.dphi_dk.stretch, b.grad.dphi_dk.bend, b.grad.dphi_dmu };
    const Real value[3] = { kg.stretch, kg.bend, mu };
    auto run_at = [&](int p, Real d) // the loss with theta_p moved by d
    {
        Stiffness k = kg;
        if (p == 0) k.stretch += d;
        if (p == 1) k.bend    += d;
        const Run r = simulate(cfg, world, k, p == 2 ? mu + d : mu, tol);
        return std::pair<Real, size_t>{ Loss(r.tape, b.target.tape, substeps).total, r.contacts };
    };
    if (const char* dif = std::getenv("FD_DIFF")) // "<p> <rel_h> <i1> <i2>": the two runs at theta_p (1 + i rel_h), step by step, the contacts that differ
    {
        int p, i1, i2; Real rel_h;
        ASSERT(std::sscanf(dif, "%d %lf %d %d", &p, &rel_h, &i1, &i2) == 4, "FD_DIFF=\"<p> <rel_h> <i1> <i2>\"");
        auto at = [&](int i) { Stiffness k = kg; const Real d = i * rel_h * value[p]; if (p == 0) k.stretch += d; if (p == 1) k.bend += d;
                               return simulate(cfg, world, k, p == 2 ? mu + d : mu, tol); };
        const Run A = at(i1), B = at(i2);
        const char* feat[3] = { "face", "edge", "vert" };
        int listed = 0;
        for (size_t t = 0; t < A.tape.contacts.size(); ++t)
        {
            std::map<ParticleId, const Contact*> a, b;
            for (const Contact& c : A.tape.contacts[t]) a[c.particle] = &c;
            for (const Contact& c : B.tape.contacts[t]) b[c.particle] = &c;
            Index worst;
            const Real dx = (A.tape.positions[t + 1] - B.tape.positions[t + 1]).rowwise().norm().maxCoeff(&worst);
            static Real prev_dx = 0.0;
            if (dx > 3.0 * prev_dx && dx > 2e-5) // the trajectories split here: the particle that moved most, its contact in both runs
                for (const Run* R : { &A, &B })
                {
                    const Vec3 xm = R->tape.positions[t].row(worst).transpose(), xp = R->tape.positions[t + 1].row(worst).transpose();
                    std::printf("   split particle %lld x- (%.6f %.6f %.6f) x+ (%.6f %.6f %.6f)", (long long)worst, xm.x(), xm.y(), xm.z(), xp.x(), xp.y(), xp.z());
                    bool found = false;
                    for (const Contact& c : R->tape.contacts[t])
                        if (c.particle == worst)
                        {
                            found = true;
                            std::printf(" | %s tri %d gap %+.4e n (%.4f %.4f %.4f) inv_r %.3g", feat[(int)c.feature], c.triangle_id, c.gap, c.normal.x(), c.normal.y(), c.normal.z(), c.inv_r);
                        }
                    std::printf(found ? "\n" : " | no contact\n");
                }
            prev_dx = dx;
            int only_a = 0, only_b = 0, feat_sw = 0;
            for (auto& [i, c] : a) if (!b.count(i)) ++only_a; else if (b[i]->triangle_id != c->triangle_id || b[i]->feature != c->feature) ++feat_sw;
            for (auto& [i, c] : b) if (!a.count(i)) ++only_b;
            std::printf("[diff] step %zu contacts %zu %zu only_A %d only_B %d feature_switch %d max|dx| %.3e\n", t, a.size(), b.size(), only_a, only_b, feat_sw, dx);
            if ((only_a || only_b || feat_sw) && listed < 4) // the first steps where the sets differ: each differing contact
            {
                ++listed;
                auto show = [&](const char* tag, const Contact& c, const Run& R)
                {
                    const Vec3 x0 = R.tape.positions[t].row(c.particle).transpose(), x1 = R.tape.positions[t + 1].row(c.particle).transpose();
                    const Vec3 v0 = R.tape.velocities[t].row(c.particle).transpose();
                    std::printf("   %s particle %d collider %d %s tri %d  gap %+.4e  margin-gap %+.2e  v-.n %+.3e  (v-v_c).n after %+.3e\n", tag, (int)c.particle, c.collider_id,
                                feat[(int)c.feature], c.triangle_id, c.gap, world.collision.contact.margin - c.gap, v0.dot(c.normal), ((x1 - x0) / (1.0 / (cfg.solver.FPS * substeps)) - c.v_c).dot(c.normal));
                };
                for (auto& [i, c] : a) if (!b.count(i)) show("only_A", *c, A); else if (b[i]->triangle_id != c->triangle_id || b[i]->feature != c->feature) { show("A     ", *c, A); show("B     ", *b[i], B); }
                for (auto& [i, c] : b) if (!a.count(i)) show("only_B", *c, B);
            }
        }
        std::printf("[diff] L %.17g %.17g\n", Loss(A.tape, b.target.tape, substeps).total, Loss(B.tape, b.target.tape, substeps).total);
        return 0;
    }
    if (const char* ch = std::getenv("FD_CHUNK")) // "<Nk>": windowed loss L = sum_j L_j, chunk j = Nk steps from the TARGET state at step j Nk.
    {                                              // Analytic = sum of per-chunk backward passes; FD of each chunk and of the sum.
        const int nk = std::atoi(ch), n = (int)b.target.tape.positions.size() - 1;
        ASSERT(nk > 0 && nk % substeps == 0 && n % nk == 0, "FD_CHUNK: Nk must divide the steps and be a multiple of substeps");
        const int nc = n / nk;
        const Real dt = 1.0 / (cfg.solver.FPS * substeps);
        auto chunk_loss = [&](int j, const Stiffness& k, Real m) { Run r = simulate(cfg, world, k, m, tol, &b.target.tape, j * nk, nk);
                                                                   Loss l(r.tape, b.target.tape, substeps, j * nk); return std::pair<Run, Loss>(std::move(r), std::move(l)); };
        { Real l0 = 0.0; for (int j = 0; j < nc; ++j) l0 = std::max<Real>(l0, chunk_loss(j, kt, mu).second.total);
          std::printf("[chunk] %d chunks of %d steps; max chunk loss at the target theta (must be ~0): %.3e\n", nc, nk, l0); }
        std::vector<std::array<Real, 3>> an(nc);
        Real Lsum = 0.0, A[3] = {};
        for (int j = 0; j < nc; ++j)
        {
            auto [r, loss] = chunk_loss(j, kg, mu);
            world.collision.contact.friction = mu;
            const BackwardGradContact g = backward_pd_contact(r.obj, world.collision, r.tape, loss, cfg.solver.gravity, kAdjointCap, dt, nullptr, false, tol);
            an[j] = { g.dphi_dk.stretch, g.dphi_dk.bend, g.dphi_dmu };
            Lsum += loss.total;
            for (int p = 0; p < 3; ++p) A[p] += an[j][p];
        }
        std::printf("[chunk] L %.10e  dL/dk_s %.10e dL/dk_b %.10e dL/dmu %.10e\n", Lsum, A[0], A[1], A[2]);
        std::fflush(stdout);
        auto rel = [](Real a, Real f) { return std::abs(f - a) / std::max(std::abs(f), std::abs(a)); };
        for (int p = 0; p < 3; ++p)
            for (Real e : eps)
            {
                const Real h = e * value[p];
                Real F = 0.0;
                std::string per;
                for (int j = 0; j < nc; ++j)
                {
                    Real L[2];
                    for (int sg = 0; sg < 2; ++sg)
                    {
                        Stiffness k = kg; const Real d = sg == 0 ? h : -h;
                        if (p == 0) k.stretch += d;
                        if (p == 1) k.bend    += d;
                        L[sg] = chunk_loss(j, k, p == 2 ? mu + d : mu).second.total;
                    }
                    const Real f = (L[0] - L[1]) / (2.0 * h);
                    F += f;
                    char buf[32]; std::snprintf(buf, sizeof buf, " %.1e", rel(an[j][p], f)); per += buf;
                }
                std::printf("[chunk] %-8s eps %.0e  fd %+.10e  analytic %+.10e  rel_err %.2e | per chunk%s\n", names[p], e, F, A[p], rel(A[p], F), per.c_str());
                std::fflush(stdout);
            }
        return 0;
    }
    if (const char* scan = std::getenv("FD_SCAN")) // "<rel_h> <n>": L at theta_p (1 + i rel_h), i = -n..n, to see kinks and jumps
    {
        Real rel_h; int n;
        ASSERT(std::sscanf(scan, "%lf %d", &rel_h, &n) == 2, "FD_SCAN=\"<rel_h> <n>\"");
        for (int p = 0; p < 3; ++p)
            for (int i = -n; i <= n; ++i)
            {
                const auto [L, c] = run_at(p, i * rel_h * value[p]);
                std::printf("[scan] %s %d %.17g %zu %.17g %.17g\n", names[p], i, L, c, rel_h * value[p], analytic[p]);
                std::fflush(stdout);
            }
        return 0;
    }
    for (int p = 0; p < 3; ++p)
        for (Real e : eps)
        {
            const Real h = e * value[p];
            Real L[2]; size_t contacts[2];
            for (int s = 0; s < 2; ++s)
            {
                const Real sign = s == 0 ? 1.0 : -1.0;
                Stiffness k = kg;
                if (p == 0) k.stretch += sign * h;
                if (p == 1) k.bend    += sign * h;
                const Run r = simulate(cfg, world, k, p == 2 ? mu + sign * h : mu, tol);
                L[s] = Loss(r.tape, b.target.tape, substeps).total;
                contacts[s] = r.contacts;
            }
            const Real fd = (L[0] - L[1]) / (2.0 * h);
            std::printf("[fd] %-8s eps %.0e  fd %+.10e  analytic %+.10e  rel_err %.2e  contacts +%zu -%zu base %zu\n", names[p], e, fd, analytic[p],
                        std::abs(fd - analytic[p]) / std::max(std::abs(fd), std::abs(analytic[p])), contacts[0], contacts[1], b.guess.contacts);
            std::fflush(stdout);
        }
    return 0;
}
