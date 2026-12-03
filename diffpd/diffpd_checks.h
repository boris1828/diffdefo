#pragma once

// Headless self-checks (--regression, --meshgen-check, --arap-check, --shape-check, ...) and diagnostics, split out of diffpd.cpp.
// Not a standalone header: it is #included once, just above main(), and uses that file's functions and globals.

#include "app/config_io.h" // --fd-config
#include "meshgen/pattern_io.h"
#include "optim/adam.h"
#include "optim/bspline.h"
#include "optim/path_regulariser.h"
#include <numeric>

// `diffpd --regression`: runs a few fixed configs headless (target sim, guess sim, loss, adjoint) and prints the
// results with 17 digits, so a refactor that must not change the numerics can be diffed bit for bit against a saved
// stdout. Wall times go to stderr, since they never match.
static int run_regression()
{
    auto square = []
    {
        AppConfig c;
        c.cloth.cloth_type           = ClothType::Square;
        c.cloth.mesh_gen             = MeshGen::Quad; // the golden output predates the Tri default
        c.cloth.width = c.cloth.height     = 10;
        c.cloth.size_x = c.cloth.size_y    = 2.0; // the golden output predates the 1x1 default
        c.cloth.pin_mode             = PinMode::CORNERS;
        c.world.colliders            = { make_sphere(Vec3(1.0, 0.3, 1.0), 0.5) };
        c.world.animation_file       = "";
        c.world.waist_attach_enabled = false;
        c.solver.secs = 1; c.solver.n_iters = 50; c.solver.n_iters_adjoint = 50;
        c.world.contact.recheck = ContactRecheckMode::NTimes; // the golden output predates the Once default
        return c;
    };
    std::vector<std::pair<std::string, AppConfig>> configs;
    configs.push_back({ "A square, per-type, sphere", square() });
    {
        AppConfig c = square();
        c.solver.damping_enabled = true; c.solver.damping_alpha = 0.1; c.per_type_stiffness = false;
        configs.push_back({ "B square, damped, unified", c });
    }
    {
        AppConfig c; // default skirt + skinned body + waist attachment
        c.cloth.mesh_gen = MeshGen::Quad; c.cloth.radius_top = 0.19; // the golden output predates the Tri default
        c.cloth.particles_per_ring = 16; c.cloth.num_rings = 8;
        c.world.contact.recheck = ContactRecheckMode::NTimes; // the golden output predates the Once default
        c.solver.secs = 3; c.solver.n_iters = 50; c.solver.n_iters_adjoint = 50; // 3 s: the legs reach the skirt
        configs.push_back({ "C skirt, skinned body, waist", c });
    }
    {
        AppConfig c = square();
        const Object procedural = build_cloth(c, c.target_k(), c.cloth.origin);
        c.settled.valid = true;
        c.settled.x     = procedural.x + RealVecX::Constant(procedural.x.size(), 0.01);
        for (const Vec3& p : procedural.mesh.pinned_rest) c.settled.pins.push_back(p + Vec3(0.02, 0.0, 0.0));
        configs.push_back({ "D square, settled pose with moved pins", c });
    }

    std::cout << std::setprecision(17);
    for (auto& [name, cfg] : configs)
    {
        const auto t0 = std::chrono::steady_clock::now();
        WorldSetup world = prepare_world(cfg);
        const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
        const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
        auto simulate = [&](const Stiffness& k)
        {
            SimRunResult r;
            r.obj = build_run_cloth(cfg, k);
            construct_pd_lhs(r.obj, dt);
            attach_waist(r.obj, world);
            pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "regression",
                       /*export_obj=*/false, /*verbose=*/false, nullptr, cfg.world.unresolved_contact_threshold);
            return r;
        };
        SimRunResult target = simulate(cfg.target_k());
        SimRunResult guess  = simulate(cfg.guess_k());
        const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
        const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);

        auto axis_sums = [](const RealVecX& g) -> Vec3
        { return Eigen::Map<const PointsX>(g.data(), g.size() / 3, 3).colwise().sum().transpose(); };
        Real fwd_res = 0.0, adj_res = 0.0;
        for (const StepResidual& r : guess.tape.forward_residual) fwd_res += r.est_rel;
        for (Real r : grad.residual) adj_res += r;
        size_t n_contacts = 0;
        for (const Contacts& c : guess.tape.contacts) n_contacts += c.size();
        const Vec3 dx = axis_sums(grad.dphi_dx), dv = axis_sums(grad.dphi_dv);

        std::cout << "== " << name << "\n"
                  << "loss " << loss.total << "\n"
                  << "target_x sum " << target.obj.x.sum() << " sqnorm " << target.obj.x.squaredNorm() << "\n"
                  << "guess_x sum " << guess.obj.x.sum() << " sqnorm " << guess.obj.x.squaredNorm() << "\n"
                  << "guess_v sqnorm " << guess.obj.v.squaredNorm() << "\n"
                  << "dphi_dk " << grad.dphi_dk.stretch << " " << grad.dphi_dk.shear << " " << grad.dphi_dk.bend << "\n"
                  << "dphi_dx0 " << dx.x() << " " << dx.y() << " " << dx.z() << " sqnorm " << grad.dphi_dx.squaredNorm() << "\n"
                  << "dphi_dv0 " << dv.x() << " " << dv.y() << " " << dv.z() << " sqnorm " << grad.dphi_dv.squaredNorm() << "\n"
                  << "dphi_dalpha " << grad.dphi_dalpha << " dphi_dbeta " << grad.dphi_dbeta << "\n"
                  << "residual_sums fwd " << fwd_res << " adj " << adj_res << "\n"
                  << "contacts " << n_contacts << std::endl;
        std::cerr << "[regression] " << name << ": "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    }
    return 0;
}

// Pattern contours (meshgen::PatternChart, pattern_io.h): unit checks of flattening / contains / bad input, then the generator on
// small test polygons and on the pieces of patterns/tshirt.json. Aborts (ASSERT) on any failure; part of --meshgen-check.
static void run_pattern_check()
{
    using meshgen::PatternChart;
    using meshgen::PatternSeg;
    using meshgen::PatternShape;
    using meshgen::Vec2;
    auto polygon = [](std::initializer_list<std::pair<double, double>> pts) // closed polygon of lines, pixel coordinates
    {
        PatternShape s{ Vec2(pts.begin()->first, pts.begin()->second), true, {} };
        for (auto it = pts.begin() + 1; it != pts.end(); ++it) s.segs.push_back({ false, Vec2::Zero(), Vec2::Zero(), Vec2(it->first, it->second) });
        s.segs.push_back({ false, Vec2::Zero(), Vec2::Zero(), s.start });
        return s;
    };
    auto throws = [](auto&& f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; };
    const std::string kTf = R"("transform":{"pivot":[0,0],"position":[0,0,0],"rotation":[0,0,0,1],"scale":1})"; // identity placement of a version 7 shape

    // flattening: a circle of 4 cubic Beziers, area and samples on the circle (Bezier circle error ~3e-4 R)
    const double R = 100, k = 0.5522847498 * R;
    const PatternShape circle{ Vec2(R, 0), true, { { true, Vec2(R, k), Vec2(k, R), Vec2(0, R) }, { true, Vec2(-k, R), Vec2(-R, k), Vec2(-R, 0) },
                                                    { true, Vec2(-R, -k), Vec2(-k, -R), Vec2(0, -R) }, { true, Vec2(k, -R), Vec2(R, -k), Vec2(R, 0) } } };
    {
        const PatternChart c(circle, 0.001, 1e-5);
        ASSERT(std::abs(c.area() / (3.14159265358979 * 0.1 * 0.1) - 1.0) < 1e-3, "pattern: circle area off");
        for (const meshgen::BoundaryCurve& cv : c.sample_boundary(0.02))
            for (const Vec2& p : cv.p) ASSERT(std::abs(p.norm() - 0.1) < 1e-4, "pattern: a boundary sample is off the circle");
        ASSERT(c.contains(Vec2(0, 0)) && c.contains(Vec2(0.099, 0)) && !c.contains(Vec2(0.101, 0)) && !c.contains(Vec2(0.2, 0)), "pattern: circle contains()");
    }
    {   // Bezier whose controls sit on its end points (as in the example file) is a straight edge
        PatternShape sq = polygon({ { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } });
        sq.segs[0] = { true, Vec2(0, 0), Vec2(1, 0), Vec2(1, 0) };
        ASSERT(std::abs(PatternChart(sq, 1.0, 1e-3).area() - 1.0) < 1e-12, "pattern: degenerate Bezier is not a line");
    }
    // contains(): concave L (notch at the top right) and U (two collinear, non-adjacent top edges: must not count as a self crossing)
    const PatternShape L = polygon({ { 0, 0 }, { 2, 0 }, { 2, 1 }, { 1, 1 }, { 1, 2 }, { 0, 2 } });
    const PatternShape U = polygon({ { 0, 0 }, { 3, 0 }, { 3, 2 }, { 2, 2 }, { 2, 1 }, { 1, 1 }, { 1, 2 }, { 0, 2 } });
    {
        const PatternChart c(L, 1.0, 1e-3);   // pivot (0, 0), y up: (x, y) -> (x, -y)
        auto in = [&](double x, double y) { return c.contains(Vec2(x, -y)); };
        ASSERT(in(0.5, 0.5) && in(1.5, 0.5) && in(0.5, 1.5) && !in(1.5, 1.5) && !in(2.5, 0.5) && !in(-0.1, 1.0), "pattern: L contains()");
        ASSERT(std::abs(c.area() - 3.0) < 1e-12, "pattern: L area");
        const PatternChart u(U, 1.0, 1e-3);
        ASSERT(std::abs(u.area() - 5.0) < 1e-12 && u.contains(Vec2(1.5, -0.5)) && !u.contains(Vec2(1.5, -1.5)) && u.contains(Vec2(0.5, -1.0)), "pattern: U area / contains()");
    }
    // bad input throws instead of aborting
    PatternShape open = L; open.closed = false;
    PatternShape not_back = L; not_back.segs.back().to = Vec2(0.5, 0.5);
    ASSERT(throws([&] { PatternChart(open, 1.0, 1e-3); }), "pattern: an open shape must be rejected");
    ASSERT(throws([&] { PatternChart(not_back, 1.0, 1e-3); }), "pattern: a closed shape not ending at its start must be rejected");
    ASSERT(throws([&] { PatternChart(polygon({ { 0, 0 }, { 2, 2 }, { 2, 0 }, { 0, 2 } }), 1.0, 1e-3); }), "pattern: a bow-tie must be rejected");
    ASSERT(throws([&] { load_pattern("no_such_pattern_file.json"); }), "pattern: a missing file must throw");

    // generator: boundary vertex lists in order, uniform spacing inside each segment, clean surface, deterministic
    std::printf("%-30s %5s %5s %5s %4s %4s %6s %6s %7s %s\n", "pattern case", "V", "E", "F", "euler", "open", "minAng", "meanE/h", "area", "ok");
    auto mesh = [&](const char* name, const PatternShape& shape, Real scale, Real h)
    {
        const PatternChart chart(shape, scale, h / 50);
        meshgen::Params p;
        p.h = h; p.smooth_iters = 10;
        const meshgen::TriSurface s = meshgen::generate(chart, p);
        const meshgen::Report r = meshgen::validate(s, chart, p);
        std::printf("%-30s %5lld %5lld %5lld %5d %4d %6.1f %7.2f %+6.2f%% %s\n", name, (long long)r.vertices, (long long)r.edges, (long long)r.triangles,
                    r.euler, r.open_edges, r.min_angle_deg, r.edge_mean, 100 * r.area_error, r.quality_ok ? "ok" : "QUALITY");
        ASSERT(r.structure_ok && r.euler == 1, name << ": not a clean disk");
        ASSERT(std::abs(r.area_error) < 0.02, name << ": mesh area differs from the contour area");
        ASSERT(r.min_angle_deg > 15.0, name << ": a triangle has an angle below 15 degrees");
        const std::vector<meshgen::BoundaryCurve> curves = chart.sample_boundary(h);
        ASSERT(s.boundary.size() == curves.size(), name << ": boundary lists missing");
        for (size_t c = 0; c < curves.size(); ++c)
        {
            const std::vector<Index>& b = s.boundary[c];
            ASSERT(b.size() == curves[c].p.size(), name << ": a boundary curve lost a vertex");
            for (size_t i = 0; i + 1 < b.size(); ++i)
            {
                ASSERT((s.uv[b[i]] - curves[c].p[i]).norm() < 1e-9, name << ": boundary vertices are not the samples, in order");
                const Real d = (s.pos[b[i + 1]] - s.pos[b[i]]).norm();
                ASSERT(b.size() == 2 || (d > 0.55 * h && d < 1.65 * h), name << ": boundary spacing " << d << " is not ~h");
            }
        }
        const meshgen::TriSurface again = meshgen::generate(chart, p);
        ASSERT(again.tris == s.tris && again.uv.size() == s.uv.size(), name << ": generate() is not deterministic");
        meshgen::Params q = p;
        q.seed += 11; // beyond the seed retries of generate(): a mesh that needed a retry would equal the next seed's
        ASSERT(meshgen::generate(chart, q).tris != s.tris, name << ": a different seed gave the same mesh");
    };
    mesh("L (concave)", L, 0.3, 0.05);
    mesh("U (thin arms)", U, 0.2, 0.04);
    mesh("circle (4 Beziers)", circle, 0.004, 0.05);

    {   // 3D placement (version 7, metres): a 2 x 2 square at pivot (1, 1), position (10, -20, 5), rotated +90 deg about y (quaternion x y z w), through the loader and the mesher
        auto load_text = [&](const char* name, const std::string& text)
        {
            const std::filesystem::path f = std::filesystem::temp_directory_path() / name;
            std::ofstream(f) << text;
            return load_pattern(f.string());
        };
        auto v7 = [&](const std::string& transform) // one square shape with the given "transform" body (or none)
        {
            const std::string sq = R"({"version":7,"shapes":[{"closed":true,"start":[0,0],"segments":[{"type":"line","to":[2,0]},{"type":"line","to":[2,2]},{"type":"line","to":[0,2]},{"type":"line","to":[0,0]}])";
            return sq + (transform.empty() ? "" : R"(,"transform":{)" + transform + "}") + "}]}";
        };
        const std::string rot90 = R"("pivot":[1,1],"position":[10,-20,5],"rotation":[0,0.70710678118,0,0.70710678118])";
        const std::vector<PatternShape> placed7 = load_text("diffpd_pattern_v7.json", v7(rot90 + R"(,"scale":1)"));
        const PatternChart c(placed7[0], 1.0, 1e-3);
        ASSERT((c.to3d(Vec2(1, 0)) - Vec3(10, -20, 4)).norm() < 1e-9 && (c.to3d(Vec2(0, 1)) - Vec3(10, -19, 5)).norm() < 1e-9, "pattern: +90 deg about y must send local +x to -z, around the file's position");
        ASSERT((c.outward(Vec3::Zero()) - Vec3::UnitX()).norm() < 1e-9, "pattern: the front side must follow the rotation");
        const PatternChart half(placed7[0], 0.5, 1e-3); // the global size scales the layout about the world origin: position and local size together
        ASSERT((half.to3d(Vec2(0, 0)) - Vec3(5, -10, 2.5)).norm() < 1e-9 && (half.to3d(Vec2(0.5, 0)) - Vec3(5, -10, 2.0)).norm() < 1e-9, "pattern: size must scale position and extent about the origin");
        meshgen::Params p;
        p.h = 0.25; p.smooth_iters = 5;
        const meshgen::TriSurface s = meshgen::generate(c, p);
        ASSERT(meshgen::validate(s, c, p).structure_ok, "pattern: a rotated piece must mesh as a clean disk");
        for (const Vec3& v : s.pos) ASSERT(std::abs(v.x() - 10.0) < 1e-9, "pattern: the rotated piece left its plane");
        for (const auto& t : s.tris)
            ASSERT((s.pos[t[1]] - s.pos[t[0]]).cross(s.pos[t[2]] - s.pos[t[0]]).x() > 0, "pattern: triangles must face the rotated +z");

        // the piece's own `scale` is part of the chart: twice the extent in the start pose AND in the rest shape (area x4, lengths x2), so nothing is stretched at the start
        const PatternChart twice(load_text("diffpd_pattern_v7_s2.json", v7(rot90 + R"(,"scale":2)"))[0], 1.0, 1e-3);
        ASSERT((twice.to3d(Vec2(2, 0)) - Vec3(10, -20, 3)).norm() < 1e-9 && (twice.to3d_rest(Vec2(2, 0)) - Vec3(10, -20, 3)).norm() < 1e-9
               && std::abs(twice.area() - 4.0 * c.area()) < 1e-12 && std::abs(twice.segment_length(0) - 2.0 * c.segment_length(0)) < 1e-12,
               "pattern: scale 2 must double the piece, start pose and rest shape alike");

        // only version 7 loads; the placement is mandatory
        for (const char* old : { "1", "2", "4", "6" })
        {
            std::string text = v7(rot90 + R"(,"scale":1)");
            text.replace(text.find("7"), 1, old);
            ASSERT(throws([&] { load_text("diffpd_pattern_old.json", text); }), "pattern: version " << old << " must be rejected");
        }
        ASSERT(throws([&] { load_text("diffpd_pattern_notf.json", v7("")); }), "pattern: a shape without a transform must be rejected");
        ASSERT(throws([&] { load_text("diffpd_pattern_noscale.json", v7(rot90)); }) && throws([&] { load_text("diffpd_pattern_s0.json", v7(rot90 + R"(,"scale":0)")); }),
               "pattern: a transform without scale, or with scale 0, must be rejected");
    }

    {   // sew(): chains of boundary vertices are paired by index (flipped for `reversed`); the two chains must have the same length
        using Links = std::vector<std::pair<Index, Index>>;
        auto piece = [](int n_curves, std::vector<int> ids, std::vector<std::vector<Index>> lists, size_t n_vertices)
        {
            meshgen::TriSurface s;
            s.n_curves = n_curves; s.boundary_id = std::move(ids); s.boundary = std::move(lists); s.pos.assign(n_vertices, Vec3::Zero());
            return s;
        };
        auto strip = [&](int n) // one edge of n vertices
        {
            std::vector<Index> v;
            for (int i = 0; i < n; ++i) v.push_back(i);
            return piece(1, { 0 }, { v }, n);
        };
        const std::vector<meshgen::TriSurface> two = { strip(4), strip(4) }; // vertex ids 0..3 and 4..7
        ASSERT(meshgen::sew(two, { { 0, 0, 1, 0, false } }) == (Links{ { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 } }), "pattern: sew() same direction");
        ASSERT(meshgen::sew(two, { { 0, 0, 1, 0, true } }) == (Links{ { 0, 7 }, { 1, 6 }, { 2, 5 }, { 3, 4 } }), "pattern: sew() reversed");
        // a side of 3 edges (neighbouring edges share their corner vertex), and one of 2 edges wrapping from the last edge to edge 0
        const meshgen::TriSurface three = piece(3, { 0, 1, 2 }, { { 0, 1, 2 }, { 2, 3, 4 }, { 4, 5, 6 } }, 7);
        ASSERT(meshgen::sew({ three, strip(7) }, { { 0, 0, 1, 0, false, 3, 1 } }) == (Links{ { 0, 7 }, { 1, 8 }, { 2, 9 }, { 3, 10 }, { 4, 11 }, { 5, 12 }, { 6, 13 } }),
               "pattern: sew() side of 3 edges");
        ASSERT(meshgen::sew({ three, strip(6) }, { { 0, 2, 1, 0, false, 2, 1 } }) == (Links{ { 0, 10 }, { 1, 11 }, { 2, 12 }, { 4, 7 }, { 5, 8 }, { 6, 9 } }),
               "pattern: sew() side wrapping from the last edge to edge 0");
        const meshgen::TriSurface gap = piece(3, { 0, 2 }, { { 0, 1, 2 }, { 2, 3, 4 } }, 5); // edge 1 had zero length: no boundary list
        ASSERT(meshgen::sew({ gap, strip(5) }, { { 0, 0, 1, 0, false, 3, 1 } }) == (Links{ { 0, 5 }, { 1, 6 }, { 2, 7 }, { 3, 8 }, { 4, 9 } }), "pattern: sew() skips a zero-length edge");
        ASSERT(throws([&] { meshgen::sew({ strip(4), strip(5) }, { { 0, 0, 1, 0, false } }); }), "pattern: sides with different vertex counts must be rejected");
        ASSERT(throws([&] { meshgen::sew(two, { { 0, 3, 1, 0, false } }); }) && throws([&] { meshgen::sew(two, { { 0, 0, 2, 0, false } }); }), "pattern: a seam to a missing edge / shape must be rejected");
    }

    {   // seam fields: count and level default to 1, bad seams are rejected with a message
        auto load_seams = [&](const std::string& seam_list, bool open0) // two squares (4 edges each; shape 0 open with 2 edges when open0) + the given seams
        {
            const std::string square = std::string(R"({"closed":true,"start":[0,0],"segments":[{"type":"line","to":[2,0]},{"type":"line","to":[2,2]},{"type":"line","to":[0,2]},{"type":"line","to":[0,0]}])") + "," + kTf + "}";
            const std::string open = std::string(R"({"closed":false,"start":[0,0],"segments":[{"type":"line","to":[2,0]},{"type":"line","to":[2,2]}])") + "," + kTf + "}";
            const std::filesystem::path f = std::filesystem::temp_directory_path() / "diffpd_pattern_seams.json";
            std::ofstream(f) << R"({"version":7,"shapes":[)" << (open0 ? open : square) << "," << square << R"(],"seams":[)" << seam_list << "]}";
            std::vector<meshgen::PatternSeam> seams;
            load_pattern(f.string(), &seams);
            return seams;
        };
        const auto d = load_seams(R"({"a":{"shape":0,"edge":1},"b":{"shape":1,"edge":3},"reversed":true})", false);
        ASSERT(d.size() == 1 && d[0].edge_a == 1 && d[0].edge_b == 3 && d[0].reversed && d[0].count_a == 1 && d[0].count_b == 1 && d[0].level == 1, "pattern: seam defaults");
        const auto w = load_seams(R"({"a":{"shape":0,"edge":3,"count":2},"b":{"shape":1,"edge":0,"count":3},"reversed":false,"level":3})", false); // wraps 3 -> 0
        ASSERT(w.size() == 1 && w[0].count_a == 2 && w[0].count_b == 3 && w[0].level == 3, "pattern: seam count / level");
        ASSERT(load_seams(R"({"a":{"shape":0,"edge":0},"b":{"shape":0,"edge":2},"reversed":false})", false).size() == 1, "pattern: a seam inside one shape");
        ASSERT(load_seams(R"({"a":{"shape":0,"edge":0,"count":2},"b":{"shape":1,"edge":0},"reversed":false})", true).size() == 1, "pattern: a side fitting an open shape");
        for (const char* bad : { R"({"a":{"shape":2,"edge":0},"b":{"shape":1,"edge":0},"reversed":false})",                       // no such shape
                                 R"({"a":{"shape":0,"edge":4},"b":{"shape":1,"edge":0},"reversed":false})",                       // no such edge
                                 R"({"a":{"shape":0,"edge":0,"count":0},"b":{"shape":1,"edge":0},"reversed":false})",            // empty side
                                 R"({"a":{"shape":0,"edge":0,"count":5},"b":{"shape":1,"edge":0},"reversed":false})",            // more edges than the shape has
                                 R"({"a":{"shape":0,"edge":0},"b":{"shape":1,"edge":0},"reversed":false,"level":0})",            // level out of range
                                 R"({"a":{"shape":0,"edge":0},"b":{"shape":1,"edge":0},"reversed":false,"level":5})",
                                 R"({"a":{"shape":0,"edge":0,"count":2},"b":{"shape":0,"edge":1},"reversed":false})" })           // the sides share edge 1
            ASSERT(throws([&] { load_seams(bad, false); }), "pattern: a bad seam must be rejected: " << bad);
        ASSERT(throws([&] { load_seams(R"({"a":{"shape":0,"edge":1,"count":2},"b":{"shape":1,"edge":0},"reversed":false})", true); }), "pattern: a side running past the end of an open shape");
    }

    {   // per-shape `deformation`, top-level `pulls` (a 4-edge closed square and a 2-edge open piece)
        auto load_v6 = [&](const std::string& deform, const std::string& pull_list, std::vector<meshgen::PatternPull>* pulls = nullptr)
        {
            const std::string square = std::string(R"({"closed":true,"start":[0,0],"segments":[{"type":"line","to":[2,0]},{"type":"line","to":[2,2]},{"type":"line","to":[0,2]},{"type":"line","to":[0,0]}])") + "," + kTf + deform + "}";
            const std::string open = std::string(R"({"closed":false,"start":[0,0],"segments":[{"type":"line","to":[2,0]},{"type":"line","to":[2,2]}])") + "," + kTf + "}";
            const std::filesystem::path f = std::filesystem::temp_directory_path() / "diffpd_pattern_v7_pulls.json";
            std::ofstream(f) << R"({"version":7,"shapes":[)" << square << "," << open << R"(],"pulls":[)" << pull_list << "]}";
            return load_pattern(f.string(), nullptr, pulls);
        };
        using Kind = meshgen::PatternDeform::Kind;
        ASSERT(load_v6("", "")[0].deform.kind == Kind::None, "pattern: no deformation field means flat");
        const meshgen::PatternDeform cyl = load_v6(R"(,"deformation":{"type":"cylinder","direction":"y","strength":-0.6})", "")[0].deform;
        ASSERT(cyl.kind == Kind::Cylinder && cyl.axis == 1 && cyl.strength == -0.6, "pattern: cylinder deformation fields");
        ASSERT(load_v6(R"(,"deformation":{"type":"cylinder","direction":"x","strength":1})", "")[0].deform.axis == 0, "pattern: strength 1 and direction x are valid");
        ASSERT(load_v6(R"(,"deformation":{"type":"twist","amount":3})", "")[0].deform.kind == Kind::Unknown, "pattern: an unknown deformation type is kept as unknown, not an error");
        for (const char* bad : { R"(,"deformation":{"type":"cylinder","direction":"x","strength":1.5})", R"(,"deformation":{"type":"cylinder","direction":"x","strength":-1.01})",
                                 R"(,"deformation":{"type":"cylinder","direction":"z","strength":0.5})", R"(,"deformation":{"type":"cylinder","direction":"x"})",
                                 R"(,"deformation":{"direction":"x","strength":0.5})" })
            ASSERT(throws([&] { load_v6(bad, ""); }), "pattern: a bad deformation must be rejected: " << bad);
        std::vector<meshgen::PatternPull> pulls;
        load_v6("", R"({"shape":0,"edge":3,"count":2,"direction":[0,-1,0]},{"shape":1,"edge":0,"direction":[1,0,0]},{"shape":0,"edge":2,"direction":[0,0,1]})", &pulls);
        ASSERT(pulls.size() == 3 && pulls[0].count == 2 && pulls[0].direction == Vec3(0, -1, 0) && pulls[1].count == 1 && pulls[1].shape == 1 && pulls[2].direction == Vec3(0, 0, 1),
               "pattern: pull fields (count defaults to 1, a side may wrap)");
        for (const char* bad : { R"({"shape":0,"edge":0,"direction":[1,1,0]})", R"({"shape":0,"edge":0,"direction":[0,0,0]})", R"({"shape":0,"edge":0,"direction":[0,2,0]})",
                                 R"({"shape":0,"edge":0,"direction":[0,0.5,0]})", R"({"shape":0,"edge":0,"direction":[0,1]})", R"({"shape":0,"edge":0,"direction":"z"})",
                                 R"({"shape":0,"edge":0})", R"({"shape":2,"edge":0,"direction":[0,1,0]})", R"({"shape":0,"edge":4,"direction":[0,1,0]})",
                                 R"({"shape":0,"edge":0,"count":5,"direction":[0,1,0]})", R"({"shape":1,"edge":1,"count":2,"direction":[0,1,0]})" }) // last: runs past the open shape
            ASSERT(throws([&] { load_v6("", bad, &pulls); }), "pattern: a bad pull must be rejected: " << bad);
    }

    {   // equal vertex counts on both sides of a seam (plan_seam_intervals)
        const PatternShape A = polygon({ { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } });                                // edge 0: one segment, 1.0 long
        const PatternShape B = polygon({ { 0, 0 }, { 0.5, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } });                    // edges 0 + 1: two segments, 0.5 + 0.5
        auto charts = [&](std::initializer_list<PatternShape> shapes)
        {
            std::vector<PatternChart> v;
            for (const PatternShape& s : shapes) v.emplace_back(s, 1.0, 1e-3);
            return v;
        };
        auto points = [](const PatternChart& c, Real h, int id) // samples on input segment `id`
        {
            for (const meshgen::BoundaryCurve& cv : c.sample_boundary(h)) if (cv.id == id) return cv.p.size();
            return size_t(0);
        };
        auto cs = charts({ A, B });
        ASSERT(points(cs[1], 0.3, 0) + points(cs[1], 0.3, 1) - 1 == 5, "pattern: without seams the two halves get round(L/h) each");
        meshgen::plan_seam_intervals(cs, { { 0, 0, 1, 0, false, 1, 2 } }, 0.3);                                     // N = round(1 / 0.3) = 3
        ASSERT(points(cs[0], 0.3, 0) == 4 && points(cs[1], 0.3, 0) + points(cs[1], 0.3, 1) - 1 == 4, "pattern: both sides of the seam must have N + 1 = 4 vertices");
        ASSERT(points(cs[1], 0.3, 0) == 3 && points(cs[1], 0.3, 1) == 2, "pattern: N = 3 splits 2 + 1 between two equal halves (ties to the first)");
        ASSERT(points(cs[1], 0.3, 2) == points(charts({ A, B })[1], 0.3, 2), "pattern: a segment in no seam keeps round(L/h)");
        auto bad_cs = charts({ A, polygon({ { 0, 0 }, { 2, 0 }, { 2, 1 }, { 0, 1 } }) });
        ASSERT(throws([&] { meshgen::plan_seam_intervals(bad_cs, { { 0, 0, 1, 0, false } }, 0.3); }), "pattern: sides of very different length must be rejected");
        auto coarse = charts({ A, B });
        ASSERT(throws([&] { meshgen::plan_seam_intervals(coarse, { { 0, 0, 1, 0, false, 1, 2 } }, 1.0); }), "pattern: a side with more edges than intervals must be rejected");
        auto conflict = charts({ A, B, polygon({ { 0, 0 }, { 1.1, 0 }, { 1.1, 1 }, { 0, 1 } }) });
        ASSERT(throws([&] { meshgen::plan_seam_intervals(conflict, { { 0, 0, 1, 0, false, 1, 2 }, { 0, 0, 2, 0, false } }, 0.29); }),
               "pattern: a segment in two seams needing different counts must be rejected");

        // meshed: a side of two edges sewn to a side of one edge gives one link per vertex, paired within half an interval along the seam
        auto sew_cs = charts({ A, B });
        const std::vector<meshgen::PatternSeam> two_one = { { 0, 0, 1, 0, false, 1, 2 } };
        meshgen::plan_seam_intervals(sew_cs, two_one, 0.3);
        meshgen::Params sp;
        sp.h = 0.3; sp.smooth_iters = 3;
        std::vector<meshgen::TriSurface> sewn;
        for (const PatternChart& c : sew_cs) sewn.push_back(meshgen::generate(c, sp));
        const auto sewn_links = meshgen::sew(sewn, two_one);
        ASSERT(sewn_links.size() == 4, "pattern: 2 edges sewn to 1 edge must give N + 1 = 4 links, got " << sewn_links.size());
        for (const auto& [a, b] : sewn_links)
        {
            const Vec3 pa = sewn[0].pos[a], pb = sewn[1].pos[b - (Index)sewn[0].pos.size()];
            ASSERT(std::abs(pa.y() - pb.y()) < 1e-9 && std::abs(pa.x() - pb.x()) <= 0.5 / 3 + 1e-6, "pattern: a sewn pair is off along the seam by " << std::abs(pa.x() - pb.x()));
        }

        // curved sides: a quarter circle (one cubic, radius 2 m) sewn to the same arc running the other way, and to the same arc split in two cubics.
        // Both pieces share one frame, so the length of a link is how far apart its two vertices are along the seam.
        const double q = 0.5522847498; // cubic quarter circle
        const Vec2 o = Vec2::Zero(), P0(1, 0), P1(1, q), P2(q, 1), P3(0, 1);
        const PatternShape arc{ P0, true, { { true, P1, P2, P3 }, { false, o, o, Vec2(0, 0) }, { false, o, o, P0 } } };
        const PatternShape arc_back{ P3, true, { { true, P2, P1, P0 }, { false, o, o, Vec2(0, 0) }, { false, o, o, P3 } } };
        const Vec2 q1 = 0.5 * (P0 + P1), q2 = 0.25 * (P0 + 2.0 * P1 + P2), mid = 0.125 * (P0 + 3.0 * P1 + 3.0 * P2 + P3), r1 = 0.25 * (P1 + 2.0 * P2 + P3), r2 = 0.5 * (P2 + P3);
        const PatternShape arc_split{ P0, true, { { true, q1, q2, mid }, { true, r1, r2, P3 }, { false, o, o, Vec2(0, 0) }, { false, o, o, P0 } } };
        auto curved = [&](const PatternShape& s0, const PatternShape& s1, const meshgen::PatternSeam& seam) // { number of links, longest link }
        {
            std::vector<PatternChart> v;
            v.emplace_back(s0, 2.0, 1e-3);
            v.emplace_back(s1, 2.0, 1e-3);
            meshgen::plan_seam_intervals(v, { seam }, 0.28);
            meshgen::Params cp;
            cp.h = 0.28; cp.smooth_iters = 3;
            std::vector<meshgen::TriSurface> m;
            for (const PatternChart& c : v) m.push_back(meshgen::generate(c, cp));
            const auto ls = meshgen::sew(m, { seam });
            Real longest = 0;
            for (const auto& [a, b] : ls) longest = std::max(longest, (m[0].pos[a] - m[1].pos[b - (Index)m[0].pos.size()]).norm());
            return std::make_pair(ls.size(), longest);
        };
        const auto same = curved(arc, arc_back, { 0, 0, 1, 0, true });    // same curve, opposite direction: the pairs must coincide
        ASSERT(same.first == 12 && same.second < 2e-3, "pattern: an arc sewn to itself reversed: " << same.first << " links, longest " << same.second);
        const auto split = curved(arc, arc_split, { 0, 0, 1, 0, false, 1, 2 }); // N = 11 is odd: the corner of the split arc cannot sit on a vertex of the other side
        ASSERT(split.first == 12 && split.second <= 0.5 * (3.1416 / 11) * 1.02 + 2e-3, "pattern: an arc sewn to the same arc split in two: " << split.first << " links, longest " << split.second);
    }

    {   // corners shared by two seams, and a seam inside one piece (a tube)
        auto edges = [](std::vector<int> ids, std::vector<std::vector<Index>> lists, size_t n_vertices) // a square piece with 4 edges, only some sampled
        {
            meshgen::TriSurface s;
            s.n_curves = 4; s.boundary_id = std::move(ids); s.boundary = std::move(lists); s.pos.assign(n_vertices, Vec3::Zero());
            return s;
        };
        using Links = std::vector<std::pair<Index, Index>>;
        // P edges 1 (ends at corner 4) and 2 (starts at corner 4); Q edges 3 (ends at corner 4) and 0 (starts at corner 4); Q's vertex ids start at 9
        const meshgen::TriSurface P = edges({ 1, 2 }, { { 0, 1, 2, 3, 4 }, { 4, 5, 6, 7, 8 } }, 9), Q = edges({ 3, 0 }, { { 0, 1, 2, 3, 4 }, { 4, 5, 6, 7, 8 } }, 9);
        const Links consistent = meshgen::sew({ P, Q }, { { 0, 1, 1, 3, false }, { 0, 2, 1, 0, false } }); // end meets end, start meets start: both give corner <-> corner
        ASSERT(consistent == (Links{ { 0, 9 }, { 1, 10 }, { 2, 11 }, { 3, 12 }, { 4, 13 }, { 5, 14 }, { 6, 15 }, { 7, 16 }, { 8, 17 } }),
               "pattern: the corner shared by two seams must be linked once (9 links, got " << consistent.size() << ")");
        const Links conflicting = meshgen::sew({ P, Q }, { { 0, 1, 1, 3, true }, { 0, 2, 1, 0, false } }); // the corner of P is asked to meet two vertices of Q: both links kept
        ASSERT(conflicting.size() == 10 && std::count_if(conflicting.begin(), conflicting.end(), [](const auto& l) { return l.first == 4; }) == 2,
               "pattern: a vertex asked to meet two vertices keeps both links, got " << conflicting.size());

        // levels: every link carries the level of its seam, the corner shared by a level 2 and a level 1 seam keeps level 1
        std::vector<int> lv;
        const Links leveled = meshgen::sew({ P, Q }, { { 0, 1, 1, 3, false, 1, 1, 2 }, { 0, 2, 1, 0, false, 1, 1, 1 } }, &lv);
        ASSERT(leveled == consistent && lv == (std::vector<int>{ 2, 2, 2, 2, 1, 1, 1, 1, 1 }), "pattern: sew() levels (the shared corner keeps the lower one)");

        // SeamEnergy: only the links up to max_level are in K and in the force; only the links of pull_level are pulled
        SeamEnergy se;
        se.k = 5.0;
        se.add_link(0, 1, 1); se.add_link(2, 3, 1); se.add_link(4, 5, 2); se.add_link(6, 7, 3); se.add_link(0, 0, 1);
        ASSERT(se.links.size() == 4 && se.level.size() == 4 && se.highest_level() == 3, "pattern: SeamEnergy links / levels");
        std::vector<Triplet> tr;
        for (int m = 1; m <= 4; ++m)
        {
            se.max_level = m;
            tr.clear();
            se.add_stiffness_triplets(tr, 1.0);
            ASSERT(tr.size() == 12 * (size_t)(m == 1 ? 2 : m == 2 ? 3 : 4), "pattern: SeamEnergy stiffness triplets up to level " << m << ": " << tr.size());
        }
        se.max_level = 4; se.offset.assign(4, Vec3(1, 0, 0)); se.pull = 0.5; se.pull_level = 2;
        RealVecX fb = RealVecX::Zero(24);
        se.add_forces(RealVecX::Zero(24), {}, fb, 2.0);
        ASSERT(std::abs(fb(12) - 5.0) < 1e-12 && std::abs(fb(15) + 5.0) < 1e-12 && fb.squaredNorm() < 50.0 + 1e-9, "pattern: SeamEnergy pulls only the links of pull_level");
        se.max_level = 1;
        fb.setZero();
        se.add_forces(RealVecX::Zero(24), {}, fb, 2.0);
        ASSERT(fb.squaredNorm() == 0.0, "pattern: a pulled level above max_level has no force");

        // a tube: the right edge of one rectangular piece sewn to its own left edge
        const PatternShape sheet = polygon({ { 0, 0 }, { 1.2, 0 }, { 1.2, 0.6 }, { 0, 0.6 } });                    // edges: 0 bottom, 1 right, 2 top, 3 left
        const std::vector<meshgen::PatternSeam> tube_seams = { { 0, 1, 0, 3, true } };
        std::vector<PatternChart> tc;
        tc.emplace_back(sheet, 1.0, 1e-3);
        meshgen::plan_seam_intervals(tc, tube_seams, 0.1);
        meshgen::Params tp;
        tp.h = 0.1; tp.smooth_iters = 3;
        const std::vector<meshgen::TriSurface> tube = { meshgen::generate(tc[0], tp) };
        meshgen::TriSurface tube_mesh = meshgen::merge(tube);
        tube_mesh.seams = meshgen::sew(tube, tube_seams);
        ASSERT(tube_mesh.seams.size() == 7, "pattern: a tube seam of 6 intervals must give 7 links, got " << tube_mesh.seams.size());
        for (const auto& [a, b] : tube_mesh.seams)
            ASSERT(a != b && std::abs(std::abs(tube_mesh.pos[a].x() - tube_mesh.pos[b].x()) - 1.2) < 1e-9, "pattern: a tube link must join the left and the right edge");
        AppConfig t;
        t.world.colliders.clear(); t.world.animation_file = ""; t.world.waist_attach_enabled = false;
        WorldSetup world = prepare_world(t);
        Object tube_obj = tri_cloth(tube_mesh, {}, Stiffness{ 2.0, 0.0, 0.0 }, Vec3::Zero(), 0.5, TriEnergy::Springs, true, 200.0);
        const Real tube_gap0 = tube_obj.energies.seams.max_gap(tube_obj.x);
        construct_pd_lhs(tube_obj, 1.0 / 60.0);
        Tape tube_tape;
        pd_contact(tube_obj, world.collision, 1.0 / 60.0, t.solver.gravity, 100, 60, 1, tube_tape, "tube_check", false, false);
        std::printf("tube: %zu links, longest %.4f m at the start, %.4f m after 60 steps\n", tube_mesh.seams.size(), tube_gap0, tube_obj.energies.seams.max_gap(tube_obj.x));
        ASSERT(tube_obj.x.allFinite() && tube_obj.energies.seams.max_gap(tube_obj.x) < 0.2 * tube_gap0, "pattern: the tube seam did not close");
    }

    {   // cylinder_bend (FORMAT.md): identity at strength 0, isometric (a line keeps its length, a strip its area), the middle stays at z = 0, sign of z, ends meet at +-1
        const Real pi = 3.14159265358979323846;
        ASSERT(meshgen::cylinder_bend(Vec2(0.3, -0.2), 1, 0.0, -1.0, 1.0) == Vec3(0.3, -0.2, 0.0), "pattern: strength 0 must be the identity");
        for (int axis : { 0, 1 })
            for (Real s : { 0.6, -0.6, 1.0, -1.0, 0.25 })
            {
                auto P = [&](Real u, Real v) { return meshgen::cylinder_bend(axis == 0 ? Vec2(u, v) : Vec2(v, u), axis, s, -1.0, 1.0); }; // u in [-1, 1]
                const int n = 400;
                Real len = 0, area = 0;
                for (int i = 0; i < n; ++i)
                {
                    const Real u0 = -1.0 + 2.0 * i / n, u1 = -1.0 + 2.0 * (i + 1) / n;
                    len += (P(u1, 0.4) - P(u0, 0.4)).norm();
                    for (int j = 0; j < 4; ++j) // strip v in [0, 0.5], two triangles per cell
                    {
                        const Vec3 a = P(u0, 0.125 * j), b = P(u1, 0.125 * j), c = P(u1, 0.125 * (j + 1)), d = P(u0, 0.125 * (j + 1));
                        area += 0.5 * (b - a).cross(c - a).norm() + 0.5 * (c - a).cross(d - a).norm();
                    }
                }
                ASSERT(std::abs(len - 2.0) < 1e-3 && std::abs(area - 1.0) < 1e-3, "pattern: cylinder_bend must be isometric (axis " << axis << ", strength " << s << ": length " << len << ", area " << area << ")");
                ASSERT((P(0.0, 0.4) - (axis == 0 ? Vec3(0.0, 0.4, 0.0) : Vec3(0.4, 0.0, 0.0))).norm() < 1e-12, "pattern: the middle of the piece must stay at z = 0");
                ASSERT(s * P(1.0, 0.4).z() > 0 && s * P(-1.0, 0.4).z() > 0, "pattern: a positive strength curls towards +z, a negative one towards -z");
                if (std::abs(s) == 1.0)
                    ASSERT((P(-1.0, 0.4) - P(1.0, 0.4)).norm() < 1e-9 && std::abs(std::abs(P(1.0, 0.4).z()) - 2.0 / pi) < 1e-9, "pattern: at strength +-1 the ends meet at distance 2R from the middle");
            }
    }

    {   // a bent starting pose (strength 1 cylinder): the mesh, uv and rest shape are the flat piece's, only `pos` is bent; tri_cloth takes its rest lengths from the flat shape
        using Kind = meshgen::PatternDeform::Kind;
        auto strip = [&](meshgen::PatternDeform d) { PatternShape r = polygon({ { 0, 0 }, { 40, 0 }, { 40, 20 }, { 0, 20 } }); r.deform = d; return r; }; // 0.4 x 0.2 m at 0.01 m/px
        meshgen::Params p;
        p.h = 0.02; p.smooth_iters = 3;
        const PatternChart flat_chart(strip({}), 0.01, 1e-4), bent_chart(strip({ Kind::Cylinder, 0, 1.0 }), 0.01, 1e-4);
        const meshgen::TriSurface f = meshgen::generate(flat_chart, p), b = meshgen::generate(bent_chart, p);
        ASSERT(b.tris == f.tris && b.uv == f.uv && b.rest_pos == f.pos && f.rest_pos == f.pos && b.vertex_area == f.vertex_area, "pattern: a bent piece must mesh exactly like the flat one (same uv, triangles, rest shape, masses)");
        ASSERT(meshgen::generate(PatternChart(strip({ Kind::Cylinder, 0, 0.0 }), 0.01, 1e-4), p).pos == f.pos && meshgen::generate(PatternChart(strip({ Kind::Unknown, 0, 0.0 }), 0.01, 1e-4), p).pos == f.pos,
               "pattern: strength 0 and an unknown deformation must equal no deformation");
        Real area_f = 0, area_b = 0, rest_len = 0, start_len = 0;
        for (const auto& e : b.edges)
        {
            const Real lf = (f.pos[e.first] - f.pos[e.second]).norm(), lb = (b.pos[e.first] - b.pos[e.second]).norm();
            ASSERT(lb <= lf + 1e-12 && lb > 0.97 * lf, "pattern: a bent edge is its flat length minus the chord error: " << lb << " vs " << lf);
        }
        for (const auto& t : b.tris)
        {
            area_f += 0.5 * (f.pos[t[1]] - f.pos[t[0]]).cross(f.pos[t[2]] - f.pos[t[0]]).norm();
            area_b += 0.5 * (b.pos[t[1]] - b.pos[t[0]]).cross(b.pos[t[2]] - b.pos[t[0]]).norm();
            const Vec3 c = (b.pos[t[0]] + b.pos[t[1]] + b.pos[t[2]]) / 3.0;
            ASSERT((b.pos[t[1]] - b.pos[t[0]]).cross(b.pos[t[2]] - b.pos[t[0]]).dot(bent_chart.outward(c)) > 0, "pattern: a full tube must not flip any triangle");
        }
        ASSERT(std::abs(area_b / area_f - 1.0) < 0.02, "pattern: the bent area must stay within the chord error, " << area_b / area_f);
        const Object o = tri_cloth(b, {}, Stiffness{ 1.0, 0.0, 0.0 }, Vec3::Zero(), 1.0, TriEnergy::Springs, true, 0.0);
        for (const auto& c : o.energies.springs.constraints) rest_len += c.l;
        for (const auto& e : b.edges) start_len += (o.mesh.position(o, e.first) - o.mesh.position(o, e.second)).norm();
        std::printf("bent strip: rest edge length sum %.5f m, starting %.5f m\n", rest_len, start_len);
        ASSERT(o.energies.springs.constraints.size() == b.edges.size() && std::abs(rest_len - [&] { Real s = 0; for (const auto& e : f.edges) s += (f.pos[e.first] - f.pos[e.second]).norm(); return s; }()) < 1e-9
               && start_len < 0.999 * rest_len, "pattern: the spring rest lengths must be the flat ones while the bent start is shorter");

        {   // ARAP + cot bend with a flat rest pulls a bent start straight; rest_from() (Settle seams) makes the bent start force free
            Object a = tri_cloth(b, {}, Stiffness::uniform(1.0), Vec3::Zero(), 1.0, TriEnergy::ARAP, true, 0.0);
            std::vector<Triplet> tr;
            a.energies.bending.add_stiffness_triplets(tr, 1.0);
            SparseMat K(a.x.size(), a.x.size());
            K.setFromTriplets(tr.begin(), tr.end());
            const RealVecX Kx = K * a.x;
            auto residual = [&]() { RealVecX r = RealVecX::Zero(a.x.size()); a.energies.bending.add_forces(a.x, a.mesh.pinned_rest, r, 1.0); return (r - Kx).norm() / Kx.norm(); };
            const Real flat_rest = residual();
            a.energies.bending.rest_from(a.x, a.mesh.pinned_rest);
            const Real bent_rest = residual();
            std::printf("bent strip hinge force at x0: %.3g of |Kx| with a flat rest, %.3g after rest_from\n", flat_rest, bent_rest);
            ASSERT(flat_rest > 0.5 && bent_rest < 1e-9, "pattern: rest_from must make the bent start force free for the cot bending");
        }

        // a sleeve: the strip's right edge sewn to its left edge. Bent, the seam starts almost closed and the strain at x0 is far below the flat start's.
        const std::vector<meshgen::PatternSeam> seam = { { 0, 1, 0, 3, true } };
        auto sleeve = [&](meshgen::PatternDeform d)
        {
            std::vector<PatternChart> c;
            c.emplace_back(strip(d), 0.01, 1e-4);
            meshgen::plan_seam_intervals(c, seam, p.h);
            const std::vector<meshgen::TriSurface> piece = { meshgen::generate(c[0], p) };
            meshgen::TriSurface m = meshgen::merge(piece);
            m.seams = meshgen::sew(piece, seam);
            return m;
        };
        const meshgen::TriSurface flat_sleeve = sleeve({}), bent_sleeve = sleeve({ Kind::Cylinder, 0, 0.9 });
        ASSERT(flat_sleeve.seams == bent_sleeve.seams, "pattern: the seam links come from the flat lengths and must not change with the bend");
        auto start = [&](const meshgen::TriSurface& m, Real& gap, Real& strain) // longest link and 1/2 sum (|e| - rest)^2 + 1/2 k_seam sum gap^2 at x0
        {
            Object ob = tri_cloth(m, {}, Stiffness{ 2.0, 0.0, 0.0 }, Vec3::Zero(), 0.5, TriEnergy::Springs, true, 200.0);
            gap = ob.energies.seams.max_gap(ob.x);
            strain = 0;
            for (const auto& e : m.edges) strain += 0.5 * std::pow((ob.mesh.position(ob, e.first) - ob.mesh.position(ob, e.second)).norm() - (m.rest_pos[e.first] - m.rest_pos[e.second]).norm(), 2);
            for (const auto& [a, c] : m.seams) strain += 100.0 * (ob.mesh.position(ob, a) - ob.mesh.position(ob, c)).squaredNorm();
            return ob;
        };
        Real gap_flat = 0, strain_flat = 0, gap_bent = 0, strain_bent = 0;
        start(flat_sleeve, gap_flat, strain_flat);
        Object bent_obj = start(bent_sleeve, gap_bent, strain_bent);
        std::printf("bent sleeve (strength 0.9): longest link %.4f m (flat start %.4f), starting strain %.4g (flat %.4g)\n", gap_bent, gap_flat, strain_bent, strain_flat);
        ASSERT(gap_bent < 0.2 * gap_flat && strain_bent < 0.1 * strain_flat, "pattern: a bent sleeve must start with a much shorter seam gap and far less strain");
        WorldSetup w = prepare_world([] { AppConfig t; t.world.colliders.clear(); t.world.animation_file = ""; t.world.waist_attach_enabled = false; return t; }());
        construct_pd_lhs(bent_obj, 1.0 / 60.0);
        Tape bent_tape;
        pd_contact(bent_obj, w.collision, 1.0 / 60.0, Vec3(0, -9.81, 0), 100, 60, 1, bent_tape, "bent_sleeve", false, false);
        ASSERT(bent_obj.x.allFinite() && bent_obj.energies.seams.max_gap(bent_obj.x) < 0.05, "pattern: the bent sleeve seam must stay closed");

        {   // PullEnergy: a = 1 m/s^2 on every particle (f = m a, two entries on one particle add up), no gravity: the centre of mass moves h^2 a n (n + 1) / 2 in n steps
            Object pulled = tri_cloth(b, {}, Stiffness{ 2.0, 0.0, 0.0 }, Vec3::Zero(), 0.5, TriEnergy::Springs, true, 0.0);
            ASSERT(pulled.energies.pulls.triplet_count() == 0, "pattern: PullEnergy has no stiffness");
            for (ParticleId i = 0; i < pulled.num_particles(); ++i)
            {
                pulled.energies.pulls.add_pull(i, 0.5 * pulled.mass(3 * i) * Vec3::UnitX());
                pulled.energies.pulls.add_pull(i, 0.5 * pulled.mass(3 * i) * Vec3::UnitX());
            }
            pulled.energies.pulls.add_pull(-1, Vec3::UnitX());   // a pinned vertex is ignored
            ASSERT((Index)pulled.energies.pulls.forces.size() == 2 * pulled.num_particles(), "pattern: PullEnergy keeps one entry per free particle and pull");
            auto com_x = [](const Object& o) { Real s = 0; for (Index i = 0; i < o.num_particles(); ++i) s += o.mass(3 * i) * o.x(3 * i); return s / o.mass.segment(0, o.x.size()).sum() * 3.0; };
            const Real x0 = com_x(pulled);
            construct_pd_lhs(pulled, 1.0 / 60.0);
            pulled.energies.pulls.ramp = 1.0;
            Tape pull_tape;
            pd_contact(pulled, w.collision, 1.0 / 60.0, Vec3::Zero(), 100, 30, 1, pull_tape, "pull_check", false, false);
            const Real moved = com_x(pulled) - x0, expect = 30.0 * 31.0 / 2.0 / 3600.0;
            std::printf("PullEnergy: centre of mass moved %.5f m in 30 steps (expected %.5f)\n", moved, expect);
            ASSERT(std::abs(moved - expect) < 1e-3, "pattern: PullEnergy must accelerate the centre of mass at a (moved " << moved << ", expected " << expect << ")");
        }
    }

    const std::filesystem::path file = std::filesystem::path(__FILE__).parent_path() / "patterns" / "tshirt.json";
    if (!std::filesystem::exists(file)) { std::printf("(skipped: %s not found)\n", file.string().c_str()); return; }
    std::vector<meshgen::PatternSeam> shirt_seams;
    std::vector<meshgen::PatternPull> shirt_pulls;
    const std::vector<PatternShape> shirt = load_pattern(file.string(), &shirt_seams, &shirt_pulls);
    ASSERT(shirt.size() == 4 && shirt_seams.size() == 10 && shirt_pulls.size() == 6, "pattern: the t-shirt has 4 pieces, 10 seams and 6 pulls");
    for (size_t i = 0; i < shirt.size(); ++i)
        for (Real h : { 0.02, 0.03, 0.05 }) // piece 1 at 0.03 needs a retry with another seed (generate())
        {
            char name[48];
            std::snprintf(name, sizeof(name), "t-shirt piece %zu h %.2f", i, h);
            try { mesh(name, shirt[i], 1.0, h); }
            catch (const std::runtime_error& e) { std::printf("%s: %s\n", name, e.what()); ASSERT(false, name << " failed to mesh"); }
        }

    // wired in (ClothType::Pattern): both pieces as one pin-free object placed in 3D as in the file, bad input is an error not a crash, and it simulates
    AppConfig cfg;
    cfg.cloth.cloth_type = ClothType::Pattern;
    cfg.cloth.pattern_file = "tshirt.json";
    cfg.cloth.tri_h = 0.05; cfg.cloth.tri_smooth_iters = 5;
    cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
    cfg.world.colliders = { make_plane(Vec3(0.0, 0.3, 0.0), Vec3::UnitY()) };
    cfg.solver.secs = 1; cfg.solver.n_iters = 100;
    ASSERT(cfg.cloth.tri_ok(), "pattern: the default pattern config is rejected: " << tri_surface_for(cfg.cloth).error);
    const TriCache& cache = tri_surface_for(cfg.cloth);
    ASSERT(cache.report.structure_ok && cache.report.euler == 4, "pattern: four pieces must give four clean disks");
    Object obj = build_cloth(cfg, Stiffness::uniform(2.0), cfg.cloth.origin);
    ASSERT(obj.mesh.pinned_rest.empty() && obj.num_particles() == (Index)cache.surface.pos.size(), "pattern: no vertex may be pinned");
    ASSERT(cache.surface.seams.size() >= 10 && obj.mesh.seams == cache.surface.seams && obj.energies.seams.links.size() == obj.mesh.seams.size(),
           "pattern: the t-shirt's 10 seams must give sewing links");
    auto seam_gap = [](const Object& o) // longest link, m
    {
        Real g = 0;
        for (const auto& [a, b] : o.mesh.seams) g = std::max(g, (o.mesh.position(o, a) - o.mesh.position(o, b)).norm());
        return g;
    };
    const Real gap0 = seam_gap(obj);
    ASSERT(gap0 > 0.01, "pattern: the pieces should start apart (gap " << gap0 << ")");
    auto bbox = [](const meshgen::TriSurface& s, Vec3& lo, Vec3& hi)
    {
        lo = Vec3::Constant(1e9); hi = Vec3::Constant(-1e9);
        for (const Vec3& v : s.pos) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
    };
    Vec3 lo, hi;
    bbox(cache.surface, lo, hi);
    ASSERT(lo.y() > 0.5 && hi.y() < 2.0 && lo.x() < 0.0 && hi.x() > 0.0, "pattern: the pieces must land where the file puts them, in the body's world (y " << lo.y() << " .. " << hi.y() << ")");
    {   // the global size scales the whole layout about the world origin; cfg.cloth.origin does not move a pattern
        AppConfig big = cfg;
        big.cloth.pattern_size = 2.0; // meshes only after a seed retry at h = 0.05
        Vec3 lo2, hi2;
        ASSERT(tri_surface_for(big.cloth).error.empty(), "pattern: Scale 2 must mesh: " << tri_surface_for(big.cloth).error);
        bbox(tri_surface_for(big.cloth).surface, lo2, hi2);
        const Real err = std::max((hi2 - 2.0 * hi).cwiseAbs().maxCoeff(), (lo2 - 2.0 * lo).cwiseAbs().maxCoeff()); // two different meshes (h is absolute): extremes within a few percent
        std::printf("pattern: Scale 2 bbox error %.4f m (extent %.3f m)\n", err, (hi2 - lo2).maxCoeff());
        ASSERT(err < 0.05 * (hi2 - lo2).maxCoeff(), "pattern: Scale 2 must scale the layout about the origin");
        AppConfig moved = cfg;
        moved.cloth.origin = Vec3(5.0, 5.0, 5.0);
        const Object a = build_cloth(cfg, Stiffness::uniform(2.0), cfg.cloth.origin), b = build_cloth(moved, Stiffness::uniform(2.0), moved.cloth.origin);
        ASSERT(a.x == b.x, "pattern: the cloth origin must not move a pattern file");
    }
    cfg.world.colliders = { make_plane(Vec3(0.0, lo.y() - 0.05, 0.0), Vec3::UnitY()) }; // the cloth falls onto a ground just below it
    AppConfig bad = cfg;
    bad.cloth.pattern_size = 0.0;
    ASSERT(!bad.cloth.tri_ok() && !tri_surface_for(bad.cloth).error.empty(), "pattern: a zero size must be an error");
    bad = cfg;
    bad.cloth.pattern_file = "no_such_pattern.json";
    ASSERT(!bad.cloth.tri_ok(), "pattern: a missing file must be an error");
    WorldSetup world = prepare_world(cfg);
    const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    Object sim = build_run_cloth(cfg, Stiffness::uniform(2.0));
    construct_pd_lhs(sim, dt);
    Tape tape;
    pd_contact(sim, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, tape, "pattern_check", /*export_obj=*/false, /*verbose=*/false,
               nullptr, cfg.world.unresolved_contact_threshold);
    size_t n_contacts = 0;
    for (const Contacts& c : tape.contacts) n_contacts += c.size();
    ASSERT(sim.x.allFinite() && sim.x.cwiseAbs().maxCoeff() < 10.0, "pattern: the free-falling pieces diverged");
    std::printf("pattern seams: %zu links, longest %.4f m at the start, %.4f m after %d steps\n", obj.mesh.seams.size(), gap0, seam_gap(sim), n_steps);
    ASSERT(seam_gap(sim) < 0.2 * gap0, "pattern: the seams did not pull the pieces together");
    {   // "Settle seams": no gravity, the links close smoothly from the 0.3 m start instead of snapping; "Settle cloth" then continues from that pose
        AppConfig s = cfg;
        s.seam_settle_seconds = 1.0; s.settle_iters = 30; s.settle_seconds = 1.0;
        settle_seams(s, /*headless=*/true);
        ASSERT(s.sewn.valid && !s.settled.valid && s.sewn.x.allFinite(), "pattern: settle seams produced no pose");
        std::printf("settle seams: longest link %.5f m (from %.4f), final speed %.4f m/s\n", s.sewn.seam_gap, gap0, s.sewn.max_speed); std::fflush(stdout);
        ASSERT(s.sewn.seam_gap < 0.005, "pattern: the seams did not close gently");
        ASSERT(seam_gap(build_run_cloth(s, Stiffness::uniform(2.0))) < 0.005, "pattern: a real run must start from the sewn pose");
        settle_cloth(s, /*headless=*/true);
        ASSERT(s.settled.valid && s.settled.x.allFinite(), "pattern: settle cloth after the seams failed");
        std::printf("settle cloth from the sewn pose: longest link %.5f m, final speed %.4f m/s\n", seam_gap(build_run_cloth(s, Stiffness::uniform(2.0))), s.settled.max_speed);
        ASSERT(seam_gap(build_run_cloth(s, Stiffness::uniform(2.0))) < 0.02, "pattern: the seams opened again while settling the cloth");
    }
    {   // dphi/dk with the seams in K: they have no parameter of their own, so the stretch k gradient must still match finite differences
        AppConfig f = cfg;
        f.world.colliders.clear(); // contact flips between k +- eps would hide the seam's own effect (they break the FD check with or without seams)
        WorldSetup world_f = prepare_world(f);
        f.per_type_stiffness = false;
        f.world.contact.recheck = ContactRecheckMode::Once;
        f.solver.n_iters = 1000; f.solver.n_iters_adjoint = 1000;
        const int fd_steps = 15; // a short horizon: over a second the closing seams ring and dphi/dk is chaotic (it changes 6x between 1000 and 3000 iterations)
        auto simulate = [&](Real k)
        {
            SimRunResult r;
            r.obj = build_run_cloth(f, Stiffness::uniform(k));
            construct_pd_lhs(r.obj, dt);
            pd_contact(r.obj, world_f.collision, dt, f.solver.gravity, f.solver.n_iters, fd_steps, f.solver.frame_substeps, r.tape, "pattern_check", false, false, nullptr, f.world.unresolved_contact_threshold);
            return r;
        };
        SimRunResult target = simulate(f.target_stiffness), guess = simulate(f.stiffness);
        const Loss loss(guess.tape, target.tape, f.solver.frame_substeps);
        const BackwardGradContact grad = backward_pd_contact(guess.obj, world_f.collision, guess.tape, loss, f.solver.gravity, f.solver.n_iters_adjoint, dt);
        for (Real eps : { 1e-4, 1e-6 })
        {
            const FDCheckResult fd = fd_check_contact_stiffness(world_f.collision, [&](Real k) { return build_run_cloth(f, Stiffness::uniform(k)); }, target.tape, f.stiffness, dt,
                f.solver.gravity, f.solver.n_iters, fd_steps, f.solver.frame_substeps, f.solver.frame_substeps, grad.dphi_dk.sum(), eps);
            std::printf("  sewn shirt FD eps %.0e: fd %.8g analytic %.8g rel_err %.2e\n", eps, fd.fd, fd.analytic, fd.rel_err); std::fflush(stdout);
            ASSERT(eps > 1e-5 || fd.rel_err < 1e-3, "pattern: dphi/dk of the sewn shirt does not match central differences");
        }
    }
    std::printf("pattern cloth: %d free particles, no pins, %zu ground contacts over %d steps, ok\n", (int)sim.num_particles(), n_contacts, n_steps);

    // every version 7 file in patterns/ must load, mesh and sew with the default settings, an older one must be rejected (last: tri_surface_for's cache is overwritten)
    for (const std::string& name : list_pattern_files())
    {
        AppConfig c = cfg;
        c.cloth.pattern_file = name;
        const TriCache& pc = tri_surface_for(c.cloth);
        std::printf("pattern file %-42s %zu vertices, %zu seam links%s%s\n", name.c_str(), pc.surface.pos.size(), pc.surface.seams.size(), pc.error.empty() ? "" : "  ERROR: ", pc.error.c_str());
        ASSERT(pc.error.empty() ? pc.report.structure_ok : pc.error.find("unsupported version") != std::string::npos, "pattern file " << name << " does not load: " << pc.error); // older versions: rejected with that message
    }

    // tshirt.json (seam levels 1-3, bent sleeves, pulls): Settle seams level by level, then Settle cloth with the pulls, from the bent start
    const std::vector<std::string> files = list_pattern_files();
    if (std::find(files.begin(), files.end(), "tshirt.json") != files.end())
    {
        AppConfig c = cfg;
        c.cloth.pattern_file = "tshirt.json";
        c.world.colliders.clear();
        c.seam_settle_seconds = 1.0; c.settle_iters = 30; c.settle_seconds = 1.0;
        const Object before = build_run_cloth(c, Stiffness::uniform(2.0));
        ASSERT(before.energies.seams.highest_level() == 3, "pattern: the t-shirt file should have seams of levels 1 to 3");
        const Real gap_before = before.energies.seams.max_gap(before.x);
        ASSERT(!tri_surface_for(c.cloth).surface.pulls.empty(), "pattern: the t-shirt has pulls, they must reach the surface");
        settle_seams(c, /*headless=*/true);
        ASSERT(c.sewn.valid && !c.settled.valid && c.sewn.x.allFinite(), "pattern: settle seams on the t-shirt failed");
        std::printf("t-shirt: longest link %.4f -> %.5f m after settle seams (3 levels)\n", gap_before, c.sewn.seam_gap);
        ASSERT(c.sewn.seam_gap < 0.005, "pattern: the seams of the t-shirt did not close (" << c.sewn.seam_gap << " m)");
        AppConfig no_pull = c; // the pulls act in settle cloth only (0 -> 1 -> 0 over its time): same settle without them
        no_pull.pull_accel = 0.0;
        settle_cloth(no_pull, /*headless=*/true);
        settle_cloth(c, /*headless=*/true);
        ASSERT(c.settled.valid && c.settled.x.allFinite(), "pattern: settle cloth on the t-shirt failed");
        const Real moved = (c.settled.x - no_pull.settled.x).cwiseAbs().maxCoeff();
        std::printf("t-shirt: the pulls moved the settled cloth by up to %.4f m\n", moved);
        ASSERT(moved > 1e-4, "pattern: the pulls must act in settle cloth");
    }
}

// `diffpd --meshgen-check`: headless checks of the triangle-mesh generator (tri_surface.h) over a few cones, then a small
// tri-skirt sim with a dphi/dk central-difference check. Aborts (ASSERT) on any failure.
static int run_meshgen_check()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0); // keep the progress lines if a check aborts
    run_pattern_check();
    struct Case { Real r_top, r_bot, H, h, beta; int smooth_iters; uint64_t seed; };
    const Case cases[] = {
        { 0.20, 0.40, 0.6, 0.07, 0.85, 5, 0 },  // widening
        { 0.40, 0.20, 0.6, 0.07, 0.85, 3, 3 },  // narrowing
        { 0.20, 0.50, 0.3, 0.05, 1.00, 10, 1 }, // dense, beta = 1
        { 0.30, 0.302, 0.6, 0.07, 0.85, 5, 2 }, // near-cylinder (thin strip, huge apex distance)
        { 0.20, 0.30, 0.5, 0.03, 0.80, 30, 0 }, // the UI default
    };
    std::printf("%-28s %5s %5s %5s %4s %4s %6s %6s %7s %s\n", "case", "V", "E", "F", "euler", "open", "minAng", "meanE/h", "area", "ok");
    for (const Case& c : cases)
    {
        meshgen::Params p;
        p.h = c.h; p.beta = c.beta; p.smooth_iters = c.smooth_iters; p.seed = c.seed;
        const meshgen::ConeFrustum cone(c.r_top, c.r_bot, c.H);
        const meshgen::TriSurface s = meshgen::generate(cone, p);
        const meshgen::Report r = meshgen::validate(s, cone, p);
        char name[64];
        std::snprintf(name, sizeof(name), "r %.3f->%.3f H %.1f h %.2f", c.r_top, c.r_bot, c.H, c.h);
        std::printf("%-28s %5lld %5lld %5lld %5d %4d %6.1f %7.2f %+6.2f%% %s\n", name, (long long)r.vertices, (long long)r.edges,
                    (long long)r.triangles, r.euler, r.open_edges, r.min_angle_deg, r.edge_mean, 100 * r.area_error,
                    r.quality_ok ? "ok" : "QUALITY");
        ASSERT(r.structure_ok, name << ": not a clean surface");
        ASSERT(c.smooth_iters < 3 || r.quality_ok, name << ": mesh quality below the thresholds");

        const meshgen::TriSurface again = meshgen::generate(cone, p);
        ASSERT(again.pos.size() == s.pos.size() && again.tris == s.tris, name << ": generate() is not deterministic");
        for (size_t i = 0; i < s.pos.size(); ++i) ASSERT(again.pos[i] == s.pos[i], name << ": generate() is not deterministic");
        meshgen::Params q = p;
        q.seed += 1;
        const meshgen::TriSurface other = meshgen::generate(cone, q);
        ASSERT(other.pos.size() != s.pos.size() || other.tris != s.tris, name << ": a different seed gave the same mesh");
    }

    {   // a chart with no seam (the Chart defaults): a flat rectangle, euler 1, the two top corners owned by their own curves
        const meshgen::Rectangle rect(0.6, 0.4, /*vertical=*/false);
        meshgen::Params p;
        p.h = 0.05; p.smooth_iters = 5;
        const meshgen::TriSurface s = meshgen::generate(rect, p);
        const meshgen::Report r = meshgen::validate(s, rect, p);
        std::printf("%-28s %5lld %5lld %5lld %5d %4d %6.1f %7.2f %+6.2f%% %s\n", "flat rectangle (no seam)", (long long)r.vertices,
                    (long long)r.edges, (long long)r.triangles, r.euler, r.open_edges, r.min_angle_deg, r.edge_mean, 100 * r.area_error,
                    r.quality_ok ? "ok" : "QUALITY");
        ASSERT(r.structure_ok && r.quality_ok, "rectangle: not a clean surface");
        for (int corner : { (int)meshgen::Rectangle::CornerTL, (int)meshgen::Rectangle::CornerTR })
            ASSERT(std::count(s.curve.begin(), s.curve.end(), corner) == 1, "rectangle: a corner curve must own exactly one vertex");
    }

    AppConfig cfg;
    cfg.cloth.mesh_gen = MeshGen::Tri;
    cfg.per_type_stiffness = false;
    cfg.cloth.tri_h = 0.07; cfg.cloth.tri_smooth_iters = 5; // coarse and fast; the UI default is finer
    cfg.world.colliders = { make_sphere(Vec3(0.0, 0.55, 0.0), 0.25) };
    cfg.world.animation_file = "";
    cfg.world.waist_attach_enabled = false;
    cfg.world.contact.recheck = ContactRecheckMode::Once;
    cfg.solver.secs = 1; cfg.solver.n_iters = 1000; cfg.solver.n_iters_adjoint = 1000; // converged solves, as the FD check needs
    ASSERT(cfg.cloth.tri_ok(), "default tri config rejected");
    WorldSetup world = prepare_world(cfg);
    const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    const Real kBend = 0.05; // Spring + CotBend: the hinge rides along; the check differentiates the spring k alone
    auto simulate = [&](Real k)
    {
        SimRunResult r;
        r.obj = build_run_cloth(cfg, Stiffness{ k, 0.0, kBend });
        construct_pd_lhs(r.obj, dt);
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "meshgen_check",
                   /*export_obj=*/false, /*verbose=*/false, nullptr, cfg.world.unresolved_contact_threshold);
        return r;
    };
    SimRunResult target = simulate(cfg.target_stiffness);
    SimRunResult guess  = simulate(cfg.stiffness);
    const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
    const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
    size_t n_contacts = 0;
    for (const Contacts& c : guess.tape.contacts) n_contacts += c.size();
    ASSERT(std::isfinite(loss.total) && std::isfinite(grad.dphi_dk.sum()), "tri skirt sim diverged");
    ASSERT(grad.dphi_dk.shear == 0.0 && !guess.obj.energies.bending.elems.empty(), "tri skirt: shear gradient or no hinges");
    std::printf("tri skirt: %d free particles, %zu contacts, loss %.6g, dphi/dk %.8g\n",
                (int)guess.obj.num_particles(), n_contacts, loss.total, grad.dphi_dk.stretch);
    for (Real eps : { 1e-5, 1e-6, 1e-7 })
    {
        const FDCheckResult fd = fd_check_contact_stiffness(
            world.collision, [&](Real k) { return build_run_cloth(cfg, Stiffness{ k, 0.0, kBend }); }, target.tape, cfg.stiffness, dt, cfg.solver.gravity,
            cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, cfg.solver.frame_substeps, grad.dphi_dk.stretch, eps);
        std::printf("  FD eps %.0e: fd %.8g analytic %.8g rel_err %.2e\n", eps, fd.fd, fd.analytic, fd.rel_err);
        std::fflush(stdout);
        ASSERT(eps > 1e-5 || fd.rel_err < 1e-4, "tri skirt dphi/dk does not match central differences");
    }
    return 0;
}

// `diffpd --speculative-check`: gradient check of the experimental speculative (gap-aware) contact against the
// current model, on a 10x10 quad cloth pinned at two corners: static sphere, tilted plane, sphere moving up, capsule
// rotating about Y. Converged solves with Once (fixed contact set) so FD differentiates the same map. Prints
// dphi/dk and the uniform-offset dphi/dx0, dphi/dv0 against central differences. Report only, no asserts.
static int run_speculative_check()
{
    const Vec3 center(1.0, 0.3, 1.0);
    Collider rotating = make_capsule(Vec3(0.4, 0.3, 1.0), Vec3(1.6, 0.3, 1.0), 0.3);
    rotating.rotation_axis = RotationAxis::Y; rotating.rotation_origin = center; rotating.omega = 1.0;
    const std::pair<const char*, Collider> cases[] = {
        { "static sphere",    make_sphere(center, 0.5) },
        { "tilted plane",     make_plane(Vec3(1.0, 0.2, 1.0), Vec3(0.3, 1.0, 0.0)) },
        { "moving sphere",    make_sphere(center, 0.5, Vec3(0.0, 0.3, 0.0)) },
        { "rotating capsule", rotating },
    };
    const std::pair<bool, Real> modes[] = { { false, 0.0 }, { true, 0.0 }, { true, 0.05 } }; // { speculative, margin }
    for (const auto& [name, collider] : cases)
        for (const auto& [spec, margin] : modes)
        {
            AppConfig cfg;
            cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad;
            cfg.cloth.width = cfg.cloth.height = 10; cfg.cloth.size_x = cfg.cloth.size_y = 2.0;
            cfg.cloth.pin_mode = PinMode::CORNERS;
            cfg.per_type_stiffness = false;
            cfg.world.colliders = { collider };
            cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
            cfg.world.contact.recheck = ContactRecheckMode::Once;
            cfg.world.contact.model = spec ? ContactModel::Gap : ContactModel::RelativeVelocity;
            cfg.world.contact.margin = margin;
            cfg.solver.secs = 1; cfg.solver.n_iters = 1000; cfg.solver.n_iters_adjoint = 1000;
            WorldSetup world = prepare_world(cfg);
            const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
            const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
            auto build = [&](Real k) { return build_run_cloth(cfg, Stiffness::uniform(k)); };
            auto simulate = [&](Real k)
            {
                SimRunResult r;
                r.obj = build(k);
                construct_pd_lhs(r.obj, dt);
                pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "speculative_check",
                           /*export_obj=*/false, /*verbose=*/false);
                return r;
            };
            SimRunResult target = simulate(cfg.target_stiffness);
            SimRunResult guess  = simulate(cfg.stiffness);
            const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
            const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
            size_t n_contacts = 0;
            for (const Contacts& c : guess.tape.contacts) n_contacts += c.size();
            Real worst_est = 0.0;
            for (const StepResidual& r : guess.tape.forward_residual) worst_est = std::max(worst_est, r.est_rel);
            std::printf("== %s, speculative %s, margin %.2f: %zu contacts, loss %.8g, worst fwd est_rel %.1e\n",
                        name, spec ? "ON" : "off", margin, n_contacts, loss.total, worst_est);
            for (Real eps : { 1e-5, 1e-6, 1e-7 })
            {
                const FDCheckResult fd = fd_check_contact_stiffness(world.collision, build, target.tape, cfg.stiffness, dt, cfg.solver.gravity,
                    cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, cfg.solver.frame_substeps, grad.dphi_dk.sum(), eps);
                std::printf("  dphi/dk eps %.0e: fd %.8g analytic %.8g rel_err %.2e\n", eps, fd.fd, fd.analytic, fd.rel_err);
            }
            std::fflush(stdout);
            fd_check_contact_offsets(world.collision, [&] { return build(cfg.stiffness); }, target.tape, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps,
                                     cfg.solver.frame_substeps, cfg.solver.frame_substeps, guess.obj.num_dofs(), grad.dphi_dx, grad.dphi_dv);
            std::cout << std::flush;
        }
    return 0;
}

// `diffpd --thickness-check`: Gap contact with ContactOptions::thickness t > 0, a 10x10 quad cloth pinned at two corners draped on
// a plane, a sphere and a triangle-mesh sphere (animation/tri_sphere.obj, so edge / vertex shell contacts). Asserts the cloth
// rests at d = t (no particle closer than t, some at t), then prints dphi/dk and dphi/dx0, dphi/dv0 against central
// differences (converged solves, fixed contact set; report only, a contact flip between k +- eps spoils FD).
// --ply-check [file.ply]: read_ply_quads + quad_cloth on a written 4x4 grid (spring counts = cloth()'s grid rule, springs at rest,
// mass sums to m_tot, bad files throw); with a file: the same invariants on it and 60 free-fall steps that must keep every edge length.
static int run_ply_check(const char* file)
{
    auto write_ply = [](const std::string& path, const std::vector<Vec3>& v, const std::vector<std::vector<int32_t>>& faces) {
        std::ofstream f(path, std::ios::binary);
        f << "ply\nformat binary_little_endian 1.0\nelement vertex " << v.size() << "\nproperty double x\nproperty double y\nproperty double z\n"
          << "element face " << faces.size() << "\nproperty list uint8 int32 vertex_indices\nend_header\n";
        for (const Vec3& p : v) f.write((const char*)p.data(), 24);
        for (const auto& q : faces) { const uint8_t n = (uint8_t)q.size(); f.write((const char*)&n, 1); f.write((const char*)q.data(), 4 * q.size()); }
    };
    auto check_obj = [](const QuadMesh& m, const Object& obj, Real m_tot) {
        Real max_rest_err = 0.0;
        for (const Constraint& c : obj.energies.springs.constraints)
            max_rest_err = std::max(max_rest_err, std::abs(c.l - (obj.x.segment<3>(3 * c.spring2.i1) - obj.x.segment<3>(3 * c.spring2.i2)).norm()));
        ASSERT(max_rest_err < 1e-12, "ply-check: a spring is not at rest at the build positions (" << max_rest_err << ")");
        ASSERT(std::abs(obj.mass.sum() / 3 - m_tot) < 1e-12 * m_tot, "ply-check: masses sum to " << obj.mass.sum() / 3 << ", not " << m_tot);
        ASSERT(obj.num_particles() == (Index)m.verts.size() && obj.mesh.triangles.size() == 2 * m.quads.size(), "ply-check: vertex / triangle count");
    };
    auto count = [](const Object& obj) {
        std::array<int, 3> n = { 0, 0, 0 };
        for (const Constraint& c : obj.energies.springs.constraints) ++n[(int)c.kind];
        return n;
    };

    {   // 4x4 vertices, 3x3 quads: cloth()'s rule gives 24 stretch, 18 shear, 16 bend
        const std::string path = (std::filesystem::temp_directory_path() / "diffpd_ply_check.ply").string();
        std::vector<Vec3> v;
        std::vector<std::vector<int32_t>> faces;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) v.push_back(Vec3(0.1 * i, 0.02 * i * j, 0.13 * j)); // not flat, uneven spacing
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) faces.push_back({ 4 * i + j, 4 * (i + 1) + j, 4 * (i + 1) + j + 1, 4 * i + j + 1 });
        write_ply(path, v, faces);
        const QuadMesh m = read_ply_quads(path);
        ASSERT(m.verts.size() == 16 && m.quads.size() == 9 && m.verts[7] == v[7] && m.quads[4][2] == faces[4][2], "ply-check: grid read back wrong");
        const Object obj = quad_cloth(m, Stiffness::uniform(5.0), 0.3);
        check_obj(m, obj, 0.3);
        const auto n = count(obj);
        std::printf("[ply-check] 4x4 grid: %d stretch, %d shear, %d bend springs\n", n[0], n[1], n[2]);
        ASSERT(n[0] == 24 && n[1] == 18 && n[2] == 16, "ply-check: the grid must give cloth()'s 24 / 18 / 16 springs");
        {   // rest_scale multiplies each kind's rest lengths by its own factor
            const Object sc = quad_cloth(m, Stiffness::uniform(5.0), 0.3, { 0.9, 0.8, 0.7 });
            const Stiffness f = { 0.9, 0.8, 0.7 };
            for (size_t i = 0; i < sc.energies.springs.constraints.size(); ++i)
            {
                const auto& a = obj.energies.springs.constraints[i]; const auto& b = sc.energies.springs.constraints[i];
                ASSERT(a.kind == b.kind && std::abs(b.l - Stiffness(f)[a.kind] * a.l) < 1e-15, "ply-check: rest_scale not applied per kind");
            }
        }
        faces[3].pop_back(); // a triangle
        write_ply(path, v, faces);
        bool threw = false;
        try { read_ply_quads(path); } catch (const std::runtime_error&) { threw = true; }
        ASSERT(threw, "ply-check: a non-quad face must throw");
        std::filesystem::remove(path);
    }
    {   // read_pc2 + window_velocity: 3 points moving x = p0 + v t + noise-free, so every window gives v exactly; bad header throws
        const std::string path = (std::filesystem::temp_directory_path() / "diffpd_ply_check.pc2").string();
        const int n = 3, frames = 9;
        const Vec3 v(0.5, -1.0, 2.0);
        {
            std::ofstream f(path, std::ios::binary);
            const int32_t hdr[2] = { 1, n }; const float sr[2] = { 1.0f, 30.0f }; const int32_t ns = frames;
            f.write("POINTCACHE2\0", 12); f.write((const char*)hdr, 8); f.write((const char*)sr, 8); f.write((const char*)&ns, 4);
            for (int s = 0; s < frames; ++s)
                for (int i = 0; i < n; ++i) { const float p[3] = { float(i + v.x() * s / 30.0), float(v.y() * s / 30.0), float(-i + v.z() * s / 30.0) }; f.write((const char*)p, 12); }
        }
        const Pc2 pc = read_pc2(path);
        ASSERT(pc.frames.size() == frames && pc.frames[0].rows() == n && pc.rate == 30.0 && std::abs(pc.frames[3](2, 2) - (-2 + 2.0 * 3 / 30)) < 1e-6, "ply-check: pc2 read back wrong");
        for (int w = 1; w <= 4; ++w)
            ASSERT((window_velocity(pc, 4, w).rowwise() - v.transpose()).cwiseAbs().maxCoeff() < 1e-4, "ply-check: window velocity w = " << w << " is not the exact one");
        { std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary); f.write("POINTCACHE3", 11); }
        bool threw = false;
        try { read_pc2(path); } catch (const std::runtime_error&) { threw = true; }
        ASSERT(threw, "ply-check: a bad pc2 signature must throw");
        std::filesystem::remove(path);

        {   // hole distances on a flat 5x5 grid, spacing 1 (the whole border is one hole): ring 1 at 1, the centre at 2; falloff ends; weighted loss
            QuadMesh g;
            for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) g.verts.push_back(Vec3(i, 0, j));
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) g.quads.push_back({ 5 * i + j, 5 * (i + 1) + j, 5 * (i + 1) + j + 1, 5 * i + j + 1 });
            const std::vector<Real> d = distance_to_holes(g);
            ASSERT(d[0] == 0.0 && d[4] == 0.0 && d[6] == 1.0 && d[8] == 1.0 && d[12] == 2.0, "ply-check: hole distances on the 5x5 grid");
            const RealVecX w = hole_weights(d, 2.0, 0.1);
            ASSERT(w(0) == 0.1 && w(12) == 1.0 && std::abs(w(6) - (0.1 + 0.9 * 0.5)) < 1e-15, "ply-check: hole weight falloff");
            Tape ga, ta; // 2 steps, sampled every step; uniform weights must give the plain loss, a zero weight a zero gradient
            for (int s = 0; s < 3; ++s) { ga.positions.push_back(PointsX::Random(25, 3)); ta.positions.push_back(PointsX::Random(25, 3)); }
            const RealVecX ones = RealVecX::Constant(25, 0.7);
            const Loss plain(ga, ta, 1), uni(ga, ta, 1, 0, &ones), wl(ga, ta, 1, 0, &w);
            ASSERT(std::abs(plain.total - uni.total) < 1e-14 * plain.total && (plain.dloss_dx[1] - uni.dloss_dx[1]).norm() < 1e-14, "ply-check: uniform weights must give the plain loss");
            for (int i : { 0, 6, 12 })
                ASSERT(std::abs(wl.dloss_dx[2](3 * i) - 2.0 * w(i) * (ga.positions[2](i, 0) - ta.positions[2](i, 0)) / (3.0 * w.sum())) < 1e-15,
                       "ply-check: weighted gradient of particle " << i);
        }
        PlyRunConfig a, b;
        a.take = "t1"; a.start_frame = 17; a.k.bend = 0.0123; a.push_out = false; a.tol = 3e-7; a.loss = PlyLoss::HoleWeighted; a.hole_d0 = 0.05; a.scale_rest = true;
        const std::string conf = (std::filesystem::temp_directory_path() / "diffpd_ply_check.plyrun").string();
        ASSERT(save_ply_run(conf, a) && load_ply_run(conf, b), "ply-check: .plyrun save / load failed");
        ASSERT(b.take == "t1" && b.start_frame == 17 && b.k.bend == 0.0123 && !b.push_out && b.tol == 3e-7 && b.loss == PlyLoss::HoleWeighted && b.hole_d0 == 0.05 && b.scale_rest, "ply-check: .plyrun did not round-trip");
        std::filesystem::remove(conf);
    }
    if (file)
    {
        const QuadMesh m = read_ply_quads(file);
        Object obj = quad_cloth(m, Stiffness::uniform(5.0), 0.16);
        std::vector<Real> hd = distance_to_holes(m);
        std::nth_element(hd.begin(), hd.begin() + hd.size() / 2, hd.end());
        std::printf("[ply-check] hole distance: median %.6f m, max %.6f m (edoardo/edge_weights.py on the same file must agree)\n", hd[hd.size() / 2], *std::max_element(hd.begin(), hd.end()));
        check_obj(m, obj, 0.16);
        const auto n = count(obj);
        std::printf("[ply-check] %s: %zu vertices, %zu quads -> %d stretch, %d shear, %d bend springs; vertex mass %.3g .. %.3g kg\n", file, m.verts.size(),
                    m.quads.size(), n[0], n[1], n[2], obj.mass.minCoeff(), obj.mass.maxCoeff());
        const RealVecX x0 = obj.x;
        CollisionWorld world;
        const Real dt = 1.0 / 60.0;
        construct_pd_lhs(obj, dt);
        Tape tape;
        pd_contact(obj, world, dt, Vec3(0.0, -9.81, 0.0), 50, 60, 1, tape, "ply_check", false, false);
        Real max_len_change = 0.0; // free fall without contact is a rigid drop: no spring changes length
        for (const Constraint& c : obj.energies.springs.constraints)
            max_len_change = std::max(max_len_change, std::abs((obj.x.segment<3>(3 * c.spring2.i1) - obj.x.segment<3>(3 * c.spring2.i2)).norm() - c.l));
        std::printf("[ply-check] 60 free-fall steps: dropped %.4f m, max spring length change %.2e m\n", x0(1) - obj.x(1), max_len_change);
        ASSERT(obj.x.allFinite() && max_len_change < 1e-9, "ply-check: free fall changed the cloth's shape");

        // Headless --ply-run path (what an optimizer calls), when the file sits in a take folder of edo_data: 2 PC2 frames from frame 12 on the body.
        PlyRunConfig c;
        c.take    = std::filesystem::path(file).parent_path().filename().string();
        c.garment = std::filesystem::path(file).stem().string();
        c.loss    = PlyLoss::HoleWeighted;
        PlyData d;
        load_ply_data(c, d);
        if (!d.error.empty()) std::printf("[ply-check] headless run skipped: %s\n", d.error.c_str());
        else
        {
            const int k = 12, n = 2, spf = ply_steps_per_frame(c);
            const AppConfig app = ply_run_app_config(c);
            d.world.collision.contact = app.world.contact;
            Object cl = ply_run_cloth(c, d); // c.start_frame = 12
            ASSERT(c.start_frame == k && cl.x == Eigen::Map<const RealVecX>(d.pc2.frames[k].data(), cl.num_dofs()), "ply-check: cloth not at PC2 frame 12");
            construct_pd_lhs(cl, 1.0 / (kColliderAnimFPS * c.substeps));
            Tape tape;
            pd_contact(cl, d.world.collision, 1.0 / (kColliderAnimFPS * c.substeps), app.solver.gravity, c.n_iters, n * spf, c.substeps, tape, "ply_check",
                       false, false, nullptr, -1.0, false, ply_first_step(c, k), c.tol);
            const Tape target = ply_target_tape(c, d, k, n);
            const RealVecX w = ply_loss_weights(c, d);
            const Loss loss(tape, target, spf, 0, w.size() ? &w : nullptr);
            size_t contacts = 0;
            for (const Contacts& cs : tape.contacts) contacts += cs.size();
            std::printf("[ply-check] headless run: frames %d..%d, %d steps, %zu contacts, hole-weighted loss %.4e\n", k, k + n, n * spf, contacts, loss.total);
            ASSERT(tape.positions.size() == target.positions.size() && std::isfinite(loss.total) && loss.total > 0.0 && loss.dloss_dx[0].norm() == 0.0 && contacts > 0,
                   "ply-check: headless run (tape length, finite loss, frame 0 = the PC2, body contact)");
        }
    }
    std::printf("[ply-check] passed\n");
    return 0;
}

static int run_thickness_check()
{
    {   // projection in a slot narrower than 2t (two facing planes 4 mm apart, t = 3 mm): every particle must end on the midplane, not be thrown out
        const Real ts = 0.003, w = 0.004, margin = 1e-4;
        AppConfig cfg;
        cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad; cfg.cloth.width = cfg.cloth.height = 6;
        cfg.cloth.pin_mode = PinMode::NONE;
        Object obj = build_cloth(cfg, cfg.guess_k(), cfg.cloth.origin);
        CollisionWorld world;
        world.colliders = { make_plane(Vec3::Zero(), Vec3(0, 1, 0)), make_plane(Vec3(0, w, 0), Vec3(0, -1, 0)) };
        world.contact.model = ContactModel::Gap; world.contact.thickness = ts;
        for (Index i = 0; i < obj.num_particles(); ++i) obj.x(3 * i + 1) = (i % 5) * 0.001; // y = 0 .. 4 mm, on both walls and between
        int moved = 0;
        const int still = project_out_of_colliders(world, obj, moved, margin);
        Real y_err = 0.0;
        for (Index i = 0; i < obj.num_particles(); ++i) y_err = std::max(y_err, std::abs(obj.x(3 * i + 1) - 0.5 * w));
        std::printf("[thickness-check] slot projection: %d moved, %d still inside the shell, max distance from the midplane %.2e m\n", moved, still, y_err);
        ASSERT(moved == obj.num_particles() && y_err < 1e-12, "slot projection does not settle on the midplane");

        world.colliders.pop_back(); world.contact.thickness = 0.0; // one wall, t = 0: straight out to `margin`, as before
        for (Index i = 0; i < obj.num_particles(); ++i) obj.x(3 * i + 1) = -0.01 * (i % 3);
        ASSERT(project_out_of_colliders(world, obj, moved, margin) == 0, "one wall: particles left inside");
        for (Index i = 0; i < obj.num_particles(); ++i)
            ASSERT(obj.x(3 * i + 1) >= 0.0 && obj.x(3 * i + 1) <= margin + 1e-15, "one wall: particle " << i << " at y " << obj.x(3 * i + 1));
    }
    const Real t = 0.02;
    const Vec3 center(1.0, 0.3, 1.0);
    Collider mesh_sphere;
    mesh_sphere.type = ColliderType::Mesh; mesh_sphere.mesh_id = 0; mesh_sphere.rigid_pose.position = center;
    const std::pair<const char*, Collider> cases[] = {
        { "plane",       make_plane(Vec3(1.0, 0.5, 1.0), Vec3(0.0, 1.0, 0.0)) },
        { "sphere",      make_sphere(center, 0.5) },
        { "mesh sphere", mesh_sphere },
    };
    for (const auto& [name, collider] : cases)
    {
        AppConfig cfg;
        cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad;
        cfg.cloth.width = cfg.cloth.height = 10; cfg.cloth.size_x = cfg.cloth.size_y = 2.0;
        cfg.cloth.pin_mode = PinMode::CORNERS;
        cfg.per_type_stiffness = false;
        cfg.world.colliders = { collider };
        cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
        cfg.world.contact.model = ContactModel::Gap; cfg.world.contact.margin = 0.01; cfg.world.contact.thickness = t;
        cfg.solver.secs = 2; cfg.solver.n_iters = 1000; cfg.solver.n_iters_adjoint = 1000;
        WorldSetup world = prepare_world(cfg);
        if (collider.type == ColliderType::Mesh)
        {
            TriMesh mesh;
            ASSERT(load_trimesh_obj(animation_path("tri_sphere.obj"), mesh), "thickness-check needs animation/tri_sphere.obj");
            world.collision.trimeshes = { std::move(mesh) };
        }
        const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
        const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
        auto build = [&](Real k) { return build_run_cloth(cfg, Stiffness::uniform(k)); };
        auto simulate = [&](Real k)
        {
            SimRunResult r;
            r.obj = build(k);
            construct_pd_lhs(r.obj, dt);
            pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "thickness_check",
                       /*export_obj=*/false, /*verbose=*/false);
            return r;
        };
        SimRunResult target = simulate(cfg.target_stiffness);
        SimRunResult guess  = simulate(cfg.stiffness);

        // rest: distance of every free particle to the real surface at the end
        const ColliderPose pose = collider_pose_at(world.collision.colliders[0], 0.0);
        const auto distance = [&](const Object& obj, Index i, Contact& c)
        { return contact_geometry(world.collision, world.collision.colliders[0], 0, pose, (ParticleId)i, obj.x.segment<3>(3 * i), c); };
        Real d_min = 1e9;
        int  at_t = 0;
        for (Index i = 0; i < guess.obj.num_particles(); ++i)
        {
            Contact c;
            const Real d = distance(guess.obj, i, c);
            d_min = std::min(d_min, d);
            at_t += std::abs(d - t) < 1e-3;
        }
        size_t n_contacts = 0, shell_edge = 0, shell_vertex = 0;
        for (const Contacts& cs : guess.tape.contacts)
            for (const Contact& c : cs)
            {
                ++n_contacts;
                if (c.triangle_id >= 0 && c.gap + t > 0.0) { shell_edge += c.feature == ContactFeature::Edge; shell_vertex += c.feature == ContactFeature::Vertex; }
            }
        std::printf("== %s, thickness %.3f: %zu contacts (shell edge %zu, vertex %zu), final min distance %.6f, %d particles at t +- 1 mm\n",
                    name, t, n_contacts, shell_edge, shell_vertex, d_min, at_t);
        std::fflush(stdout);
        ASSERT(d_min > t - 1e-3 && at_t > 0, name << ": the cloth does not rest at d = t");
        if (collider.type == ColliderType::Mesh) ASSERT(shell_edge > 0, "mesh sphere: no edge contact in the shell, the new normal is not exercised");

        const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
        const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
        for (Real eps : { 1e-5, 1e-6, 1e-7 })
        {
            const FDCheckResult fd = fd_check_contact_stiffness(world.collision, build, target.tape, cfg.stiffness, dt, cfg.solver.gravity,
                cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, cfg.solver.frame_substeps, grad.dphi_dk.sum(), eps);
            std::printf("  dphi/dk eps %.0e: fd %.8g analytic %.8g rel_err %.2e\n", eps, fd.fd, fd.analytic, fd.rel_err);
            if (eps == 1e-6) ASSERT(fd.rel_err < 1e-4, name << ": dphi/dk does not match central differences"); // without the shell curvature the mesh sphere is 15% off
        }
        std::fflush(stdout);
        fd_check_contact_offsets(world.collision, [&] { return build(cfg.stiffness); }, target.tape, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps,
                                 cfg.solver.frame_substeps, cfg.solver.frame_substeps, guess.obj.num_dofs(), grad.dphi_dx, grad.dphi_dv);
        std::cout << std::flush;

        // settle projection: push the resting particles 1 mm into the real surface; project_out_of_colliders must put them back out of the shell
        int pushed = 0, moved = 0;
        for (Index i = 0; i < guess.obj.num_particles(); ++i)
        {
            Contact c;
            if (distance(guess.obj, i, c) < t + 1e-3) { guess.obj.x.segment<3>(3 * i) = c.surface_point - 1e-3 * c.normal; ++pushed; }
        }
        const int still_inside = project_out_of_colliders(world.collision, guess.obj, moved);
        Real d_after = 1e9;
        for (Index i = 0; i < guess.obj.num_particles(); ++i) { Contact c; d_after = std::min(d_after, distance(guess.obj, i, c)); }
        std::printf("  projection: %d pushed inside, %d moved, %d still inside, min distance after %.6f\n", pushed, moved, still_inside, d_after);
        ASSERT(pushed > 0 && still_inside == 0 && d_after >= t, name << ": project_out_of_colliders leaves particles in the shell");
    }
    return 0;
}

// --settle-check: the settle phases on a sewn pattern: order, redo, invalidation, Run all, substeps.
static int run_settle_check()
{
    AppConfig s;
    s.cloth.cloth_type = ClothType::Pattern;
    s.cloth.pattern_file = "tshirt_S.json";
    s.cloth.tri_h = 0.05; s.cloth.tri_smooth_iters = 5;
    s.world.colliders.clear(); s.world.animation_file = ""; s.world.waist_attach_enabled = false;
    s.seam_settle_seconds = 1.0; s.settle_iters = 30; s.settle_seconds = 1.0;
    ASSERT(has_seams(s.cloth), "settle-check: " << s.cloth.pattern_file << " has no seams: " << tri_surface_for(s.cloth).error);
    ASSERT(!s.start_pose(), "settle-check: a new config starts from the procedural mesh");
    settle_seams(s, /*headless=*/true);
    ASSERT(s.sewn.valid && !s.settled.valid && s.sewn.seam_gap < 0.005, "settle-check: the seams did not close (" << s.sewn.seam_gap << " m)");
    settle_cloth(s, /*headless=*/true);
    ASSERT(s.settled.valid && s.settled.steps == 60 && s.start_pose() == &s.settled, "settle-check: settle cloth after the seams failed");
    // redoing the cloth starts again from the sewn pose; an edit drops only the phases that depend on it; redoing the seams drops the cloth
    const RealVecX first = s.settled.x;
    settle_cloth(s, /*headless=*/true);
    ASSERT(s.settled.x == first, "settle: redoing the cloth must give the same pose (it starts from the sewn one)");
    AppConfig e = s;
    for (auto edit : { +[](AppConfig& c) { c.pull_accel += 1.0; }, +[](AppConfig& c) { c.settle_seconds += 1.0; }, +[](AppConfig& c) { c.solver.gravity.y() += 1.0; }, +[](AppConfig& c) { c.settle_friction += 0.1; } })
    {
        e = s; edit(e);
        ASSERT(settle_seam_key(e) == s.sewn.key && settle_key(e) != s.settled.key, "settle: a cloth-only edit must keep the seams and drop the cloth");
    }
    for (auto edit : { +[](AppConfig& c) { c.settle_substeps += 1; }, +[](AppConfig& c) { c.settle_iters += 1; }, +[](AppConfig& c) { c.seam_settle_seconds += 1.0; }, +[](AppConfig& c) { c.cloth.m_tot *= 2.0; } })
    {
        e = s; edit(e);
        ASSERT(settle_seam_key(e) != s.sewn.key && settle_key(e) != s.settled.key, "settle: a shared edit must drop both phases");
    }
    e = s; e.cloth.pattern_offset = Vec3(0.1, -0.2, 0.3);
    ASSERT(settle_seam_key(e) != s.sewn.key, "settle: moving the pattern must drop the seams");
    {
        const Object a = build_cloth(s, s.settle_k(), s.cloth.origin), b = build_cloth(e, e.settle_k(), e.cloth.origin);
        for (Index i = 0; i < a.num_particles(); ++i)
            ASSERT((b.x.segment<3>(3 * i) - a.x.segment<3>(3 * i) - e.cloth.pattern_offset).norm() < 1e-12, "settle: pattern_offset must move every vertex by exactly that much");
    }
    e = s;
    settle_all(e, /*headless=*/true);
    ASSERT(e.settled.x == first, "settle: Run all must give the same pose as the two phases");
    settle_seams(s, /*headless=*/true);
    ASSERT(s.sewn.valid && !s.settled.valid && s.start_pose() == &s.sewn, "settle: redoing the seams must drop the cloth");
    s.settle_substeps = 2; // half the step, same duration
    settle_all(s, /*headless=*/true);
    ASSERT(s.settled.steps == 120 && s.settled.x.allFinite() && s.sewn.seam_gap < 0.005, "settle: substeps");

    // Settle pose: lead-in + run started at the clip must be the same trajectory as one run through both.
    AppConfig p;
    p.cloth.cloth_type = ClothType::Skirt;
    p.cloth.particles_per_ring = 40; p.cloth.num_rings = 12;
    p.cloth.radius_top = 0.18; p.cloth.radius_bottom = 0.25; p.cloth.skirt_height = 0.4;
    p.cloth.origin = Vec3(0, 1.1, 0); p.cloth.m_tot = 0.1;
    p.world.colliders.clear(); p.world.animation_file = "Start_Walking_male.json"; p.world.waist_attach_enabled = true;
    p.world.contact.model = ContactModel::Gap; p.world.contact.margin = 0.01; p.world.contact.thickness = 0.003; p.world.contact.friction = p.settle_friction = 0.4;
    p.solver.FPS = 60; p.solver.frame_substeps = p.settle_substeps = 2; p.solver.n_iters = p.settle_iters; p.solver.anderson_m = 0;
    p.settle_seconds = 1.0;
    settle_all(p, /*headless=*/true);
    const AppConfig at_rest = p;
    settle_pose(p, /*headless=*/true);
    ASSERT(p.posed.valid && p.start_frame() == 60 && p.first_step() == 120 && p.start_pose() == &p.posed, "settle-check: no posed cloth at frame 60");
    const auto run = [](const AppConfig& c, int steps)
    {
        WorldSetup w = prepare_world(c);
        Object obj = build_run_cloth(c, c.settle_k());
        construct_pd_lhs(obj, 1.0 / 120.0);
        attach_waist(obj, w, c.start_frame());
        Tape tape;
        simulate_forward(obj, w.collision, c.solver, steps, tape, "settle_check", false, false, nullptr, -1.0, c.first_step());
        return tape;
    };
    const Tape through = run(at_rest, 160), resumed = run(p, 40);
    ASSERT(resumed.clock.first_step == 120, "settle-check: first step");
    for (int t = 0; t <= 40; ++t)
        ASSERT((through.positions[120 + t] - resumed.positions[t]).cwiseAbs().maxCoeff() < 1e-12, "settle-check: pose + run differs from one run at step " << t);
    const size_t n_contacts = resumed.contacts.back().size();
    ASSERT(n_contacts > 0, "settle-check: the skirt does not touch the body, the check proves nothing");

    // The adjoint and the FD check from the posed start (converged): both must use the clip's frames.
    {
        e = p; e.solver.n_iters = 400;
        WorldSetup w = prepare_world(e);
        const Stiffness k = e.settle_k();
        auto build = [&](Real ks) { Object o = build_run_cloth(e, Stiffness{ ks, k.shear, k.bend }); construct_pd_lhs(o, 1.0 / 120.0); attach_waist(o, w, e.start_frame()); return o; };
        auto sim = [&](Object& o, Tape& t) { simulate_forward(o, w.collision, e.solver, 10, t, "settle_check", false, false, nullptr, -1.0, e.first_step()); };
        Object target = build(1.2 * k.stretch), guess = build(k.stretch);
        Tape target_tape, guess_tape;
        sim(target, target_tape); sim(guess, guess_tape);
        const Loss loss(guess_tape, target_tape, 2);
        const Real analytic = backward_pd_contact(guess, w.collision, guess_tape, loss, e.solver.gravity, 400, 1.0 / 120.0).dphi_dk.stretch;
        const FDCheckResult r = fd_check_contact_stiffness(w.collision, build, target_tape, k.stretch, 1.0 / 120.0, e.solver.gravity, 400, 10, 2, 2, analytic, 1e-5);
        std::printf("settle-check: posed start dphi/dk_stretch fd %.8g analytic %.8g rel_err %.1e\n", r.fd, r.analytic, r.rel_err);
        ASSERT(r.rel_err < 1e-5, "settle-check: the gradient from the posed start does not match FD");
    }
    e = p; e.world.contact.friction += 0.1;
    ASSERT(settle_key(e) == p.settled.key && settle_key(e) == p.posed.key, "settle-check: the run's friction must not drop a settle result");
    settle_cloth(p, /*headless=*/true);
    ASSERT(!p.posed.valid && p.start_frame() == 0, "settle-check: redoing the cloth must drop the pose");

    // Settle friction: a sheet dropped on a 20 deg slope (tan = 0.36) slides off with mu = 0 and stays with 0.6. The run's own friction must not matter.
    {
        AppConfig q;
        q.cloth.cloth_type = ClothType::Square; q.cloth.pin_mode = PinMode::NONE;
        q.cloth.origin = Vec3(0, 0.5, 0);
        q.world.animation_file = ""; q.world.waist_attach_enabled = false;
        const Vec3 down(std::cos(0.35), -std::sin(0.35), 0.0);
        q.world.colliders = { make_plane(Vec3(0, -0.5, 0), Vec3(std::sin(0.35), std::cos(0.35), 0.0)) };
        q.world.contact.model = ContactModel::Gap; q.world.contact.margin = 0.01;
        const auto travel = [&](Real seconds, Real settle_mu, Real run_mu)
        {
            AppConfig c = q; c.settle_seconds = seconds; c.settle_friction = settle_mu; c.world.contact.friction = run_mu;
            settle_all(c, /*headless=*/true);
            return Eigen::Map<const PointsX>(c.settled.x.data(), c.settled.x.size() / 3, 3).colwise().mean().dot(down.transpose());
        };
        const Real stick = travel(7.0, 0.6, 0.0) - travel(2.0, 0.6, 0.0), slip = travel(7.0, 0.0, 0.6) - travel(2.0, 0.0, 0.6);
        std::printf("settle-check: 20 deg slope, slide from 2 s to 7 s: mu 0.6 %.2e m, mu 0 %.2f m\n", stick, slip);
        ASSERT(std::abs(stick) < 0.02 && slip > 1.0, "settle-check: settle friction");
    }

    std::printf("settle-check: ok (posed skirt: %zu contacts)\n", n_contacts);
    return 0;
}

// `diffpd --fd-config <file.conf>`: the UI's Guess + Target + Backward pipeline headless on a saved config, then the
// stiffness FD check (dphi/dk, or dphi/dk_stretch per-type) for every epsilon selected in the file (fd_eps0..8). Starts
// from the procedural cloth (a config file never holds a settled pose), or with `--settle` from the pose the "Settle
// cloth" button would compute. Prints timings and the forward convergence.
static int run_fd_config(const std::string& path, bool settle)
{
    AppConfig cfg;
    ASSERT(load_config(path, cfg), "cannot load config " << path);
    ASSERT(cfg.backward_enabled(), "config is forward-only (run_mode 1)");
    if (settle) settle_all(cfg, /*headless=*/true);
    WorldSetup world = prepare_world(cfg);
    const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    auto seconds_since = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto build = [&](const Stiffness& k)
    {
        Object obj = build_run_cloth(cfg, k);
        attach_waist(obj, world);
        return obj;
    };
    auto simulate = [&](const Stiffness& k)
    {
        SimRunResult r;
        r.obj = build(k);
        construct_pd_lhs(r.obj, dt);
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "fd_config",
                   /*export_obj=*/false, /*verbose=*/false, nullptr, cfg.world.unresolved_contact_threshold);
        return r;
    };
    {
        Object probe = build(cfg.guess_k());
        int free_inside = 0, pinned_inside = 0;
        count_cloth_inside_skinned(probe, world.collision, free_inside, pinned_inside);
        std::printf("[fd-config] %s: %d free particles, %d steps x %d iters (adjoint %d), speculative %d margin %g, settled %d, start inside body: %d free %d pinned\n",
                    path.c_str(), (int)probe.num_particles(), n_steps, cfg.solver.n_iters, cfg.solver.n_iters_adjoint,
                    (int)cfg.world.contact.gap(), cfg.world.contact.margin, (int)cfg.settled.valid, free_inside, pinned_inside);
    }
    auto t0 = std::chrono::steady_clock::now();
    const SimRunResult target = simulate(cfg.target_k());
    const double t_forward = seconds_since(t0);
    SimRunResult guess = simulate(cfg.guess_k());
    const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
    t0 = std::chrono::steady_clock::now();
    const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
    const double t_backward = seconds_since(t0);

    std::vector<Real> est;
    for (const StepResidual& r : guess.tape.forward_residual) est.push_back(r.est_rel);
    std::sort(est.begin(), est.end(), std::greater<Real>());
    const size_t n_tail = std::max<size_t>(1, est.size() / 10);
    const Real tail10 = std::accumulate(est.begin(), est.begin() + n_tail, 0.0) / n_tail;
    size_t n_contacts = 0;
    for (const Contacts& c : guess.tape.contacts) n_contacts += c.size();
    const Real analytic = cfg.per_type_k() ? grad.dphi_dk.stretch : grad.dphi_dk.sum();
    std::printf("[fd-config] loss %.10g, %s %.10g (stretch %.6g shear %.6g bend %.6g), contacts %zu, fwd est_rel tail10 %.1e max %.1e, "
                "forward %.1f s, backward %.1f s\n", loss.total, cfg.per_type_k() ? "dphi/dk_stretch" : "dphi/dk", analytic,
                grad.dphi_dk.stretch, grad.dphi_dk.shear, grad.dphi_dk.bend, n_contacts, tail10, est.front(), t_forward, t_backward);
    std::fflush(stdout);

    const Stiffness k0 = cfg.guess_k();
    auto build_k = [&](Real k) { return build(cfg.per_type_k() ? Stiffness{ k, k0.shear, k0.bend } : Stiffness::uniform(k)); };
    for (int i = 0; i < 9; ++i)
    {
        if (!cfg.fd_eps_selected[i]) continue;
        t0 = std::chrono::steady_clock::now();
        const FDCheckResult r = fd_check_contact_stiffness(world.collision, build_k, target.tape, k0.stretch, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps,
                                                           cfg.solver.frame_substeps, cfg.solver.frame_substeps, analytic, kFDEpsilonValues[i]);
        std::printf("[fd-config] FD eps %.0e: fd %.10g analytic %.10g rel_err %.2e (%.1f s)\n",
                    kFDEpsilonValues[i], r.fd, r.analytic, r.rel_err, seconds_since(t0));
        std::fflush(stdout);
    }
    return 0;
}

// `diffpd --contact-diff <file.conf> <eps> [--settle]`: runs the guess at k_stretch (or unified k) +- eps and prints,
// every 10 steps and at every step where they disagree, the trajectory sensitivity |x+ - x-| / 2eps (max over particles,
// and the particle), how many particles differ in contact membership / collider / mesh feature, and push-out stats
// (contacts starting inside, the deepest gap). Localizes where a converged, eps-consistent FD mismatch comes from.
static int run_contact_diff(const std::string& path, Real eps, bool settle)
{
    AppConfig cfg;
    ASSERT(load_config(path, cfg), "cannot load config " << path);
    if (settle) settle_all(cfg, /*headless=*/true);
    WorldSetup world = prepare_world(cfg);
    const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    const Stiffness k0 = cfg.guess_k();
    auto simulate = [&](Real k)
    {
        SimRunResult r;
        r.obj = build_run_cloth(cfg, cfg.per_type_k() ? Stiffness{ k, k0.shear, k0.bend } : Stiffness::uniform(k));
        attach_waist(r.obj, world);
        construct_pd_lhs(r.obj, dt);
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "contact_diff", false, false);
        return r;
    };
    const SimRunResult p = simulate(k0.stretch + eps), m = simulate(k0.stretch - eps);
    std::printf("step   time  max|dx|/2eps  particle  contacts+  contacts-  set_diff  feat_diff  inside  deepest_gap\n");
    for (int t = 1; t <= n_steps; ++t)
    {
        const PointsX d = (p.tape.positions[t] - m.tape.positions[t]) / (2.0 * eps);
        Index worst = 0;
        const Real sens = d.rowwise().norm().maxCoeff(&worst);
        std::map<ParticleId, const Contact*> cm;
        for (const Contact& c : m.tape.contacts[t - 1]) cm[c.particle] = &c;
        int set_diff = 0, feat_diff = 0, inside = 0;
        Real deepest = 0.0;
        for (const Contact& c : p.tape.contacts[t - 1])
        {
            inside += c.gap < 0.0;
            deepest = std::min(deepest, c.gap);
            const auto it = cm.find(c.particle);
            if (it == cm.end() || it->second->collider_id != c.collider_id) { ++set_diff; continue; }
            feat_diff += it->second->triangle_id != c.triangle_id || it->second->feature != c.feature;
            cm.erase(it);
        }
        set_diff += (int)cm.size();
        if (t % 10 == 0 || set_diff || feat_diff)
            std::printf("%5d  %5.3f  %12.4g  %8d  %9zu  %9zu  %8d  %9d  %6d  %11.3e\n", t, t * dt, sens, (int)worst,
                        p.tape.contacts[t - 1].size(), m.tape.contacts[t - 1].size(), set_diff, feat_diff, inside, deepest);
    }
    return 0;
}

// ARAP failure-mode diagnostics (not called by default: add `arap_diagnostics(run.obj, run.tape);` after the forward-only run in main) over a finished run, printed to stdout (remove once the backward pass is validated).
// Per frame and triangle: sigma2 (collapse), |s1-s2|/(s1+s2) (isotropic: SVD frame not unique), a jump of the principal axis
// V(:,0) between consecutive frames at a near-isotropic triangle (SVD frame flip); per hinge: fold (dihedral > 90 deg from flat).
// Plus the rest triangles' min area / min quality. shortcut: pinned positions are the end-of-run ones (a waist attachment moves
// them per step), so triangles touching a pin are slightly off there.
[[maybe_unused]] static void arap_diagnostics(const Object& obj, const Tape& tape)
{
    const auto& tris = obj.energies.arap.tris;
    if (tris.empty() || tape.positions.empty()) return;
    const auto& pinned = obj.mesh.pinned_rest;
    using Mat32 = ArapEnergy::Mat32;
    using Vec2  = Eigen::Matrix<Real, 2, 1>;

    Real min_area = 1e300, min_quality = 1e300;
    for (const auto& t : tris)
    {
        const Eigen::Matrix<Real, 2, 2> Dm = Eigen::Matrix<Real, 2, 2>(t.ghat.bottomRows<2>()).inverse(); // ghat rows 1,2 = Dm^-1
        const Real area = 0.5 * std::abs(Dm.determinant());
        const Real l2   = Dm(0, 0) * Dm(0, 0) + Dm.col(1).squaredNorm() + (Dm.col(1) - Vec2(Dm(0, 0), 0.0)).squaredNorm();
        min_area    = std::min(min_area, area);
        min_quality = std::min(min_quality, 4.0 * std::sqrt(3.0) * area / l2); // 1 = equilateral
    }

    auto vertex = [&](const PointsX& P, ParticleId d) -> Vec3
    { return d >= 0 ? Vec3(P.row(d).transpose()) : pinned[-(d + 1)]; };

    std::vector<Vec2> axis_prev(tris.size(), Vec2::Zero());
    std::vector<Real> gap_prev(tris.size(), 1.0);
    Real min_s2 = 1e300, min_gap = 1e300, min_det = 1e300;
    size_t n_s2 = 0, n_iso = 0, n_jump = 0, n_det = 0, n_fold = 0, n_samples = 0, worst_fold_frame = 0;
    size_t n_pin_stretched = 0;
    Real max_s1 = 0.0, max_s1_pin = 0.0;
    Real worst_fold = 1.0; // min over hinges and frames of the cos of the dihedral deviation (flat = 1)

    for (size_t f = 0; f < tape.positions.size(); ++f)
    {
        const PointsX& P = tape.positions[f];
        for (size_t i = 0; i < tris.size(); ++i)
        {
            const auto& t = tris[i];
            Mat3 X;
            for (int a = 0; a < 3; ++a) X.col(a) = vertex(P, t.dof[a]);
            const Mat32 S = X * t.ghat;
            Eigen::JacobiSVD<Mat32> svd(S, Eigen::ComputeThinV);
            const Real s1 = svd.singularValues()(0), s2 = svd.singularValues()(1);
            const Real gap = std::abs(s1 - s2) / std::max(s1 + s2, 1e-300);
            const Vec2 axis = svd.matrixV().col(0);
            if (t.has_pinned) { n_pin_stretched += s1 > 3.0; max_s1_pin = std::max(max_s1_pin, s1); continue; } // pins are end-of-run: unreliable
            ++n_samples;
            max_s1 = std::max(max_s1, s1);
            min_s2  = std::min(min_s2, s2);
            min_gap = std::min(min_gap, gap);
            n_s2    += s2 < 0.05;                // strongly compressed along one direction
            n_iso   += gap < 1e-2;               // frame ill-defined
            if (f > 0 && (gap < 1e-2 || gap_prev[i] < 1e-2) && std::abs(axis.dot(axis_prev[i])) < std::cos(0.5)) ++n_jump;
            axis_prev[i] = axis;
            gap_prev[i]  = gap;
            // 2D-area ratio s1*s2; "inverted" in 3D has no sign, so the fold test below is the real one
            min_det = std::min(min_det, s1 * s2);
            n_det  += s1 * s2 < 0.1;
        }
        for (const auto& h : obj.energies.bending.elems)
        {
            if (h.has_pinned) continue;
            const Vec3 p0 = vertex(P, h.dof[0]), p1 = vertex(P, h.dof[1]), p2 = vertex(P, h.dof[2]), p3 = vertex(P, h.dof[3]);
            const Vec3 e0 = p1 - p0, n0 = e0.cross(p2 - p0), n1 = -e0.cross(p3 - p0); // both on the same side when flat
            const Real denom = n0.norm() * n1.norm();
            if (denom < 1e-30) continue;
            const Real c = n0.dot(n1) / denom;
            if (c < worst_fold) { worst_fold = c; worst_fold_frame = f; }
            n_fold += c < 0.0;
        }
    }

    std::printf("ARAP diagnostics (%zu triangles, %zu frames, %zu hinges)\n", tris.size(), tape.positions.size(), obj.energies.bending.elems.size());
    std::printf("  rest: min area %.3e, min quality %.3f (1 = equilateral)\n", min_area, min_quality);
    std::printf("  (free triangles/hinges only) max sigma1 %.3f; pin-touching triangles: max sigma1 %.3f, %zu samples > 3\n", max_s1, max_s1_pin, n_pin_stretched);
    std::printf("  sigma2 -> 0:        min %.3e, %zu/%zu samples < 0.05\n", min_s2, n_s2, n_samples);
    std::printf("  area ratio s1*s2:   min %.3e, %zu samples < 0.1\n", min_det, n_det);
    std::printf("  sigma1 ~ sigma2:    min gap %.3e, %zu samples < 1e-2 (expected near rest), %zu axis jumps > 0.5 rad at those\n", min_gap, n_iso, n_jump);
    std::printf("  folded hinges:      %zu samples with dihedral > 90 deg, worst cos %.3f at frame %zu\n", n_fold, worst_fold, worst_fold_frame);
    std::fflush(stdout);
}

// `diffpd --arap-check`: ARAP force balance. At a rigid motion of the rest state R = S, so K x = b must hold exactly
// (free dofs, pinned vertices moved along). Aborts (ASSERT) on failure.
static int run_arap_check()
{
    meshgen::Params p;
    p.h = 0.07; p.smooth_iters = 5;
    const meshgen::TriSurface s = meshgen::generate(meshgen::ConeFrustum(0.2, 0.4, 0.6), p);
    Object obj = tri_cloth(s, { 0 }, Stiffness::uniform(1.0), Vec3::Zero(), 1.0);
    const SimMesh& mesh = obj.mesh;
    ArapEnergy arap;
    for (const auto& t : mesh.triangles)
    {
        const ParticleId dof[3] = { mesh.vertices[t[0]].dof, mesh.vertices[t[1]].dof, mesh.vertices[t[2]].dof };
        Vec3 pos[3];
        for (int a = 0; a < 3; ++a)
            pos[a] = dof[a] >= 0 ? Vec3(obj.x.segment<3>(3 * dof[a])) : mesh.pinned_rest[-(dof[a] + 1)];
        arap.add_triangle(dof, pos, SpringKind::Stretch, 2.0);
    }
    ASSERT(!arap.tris.empty(), "arap check: no triangles");

    const Index n3 = obj.num_dofs();
    std::vector<Triplet> trip;
    trip.reserve(arap.triplet_count());
    arap.add_stiffness_triplets(trip, 1.0);
    SparseMat K(n3, n3);
    K.setFromTriplets(trip.begin(), trip.end());

    const Eigen::Quaternion<Real> q(Eigen::AngleAxis<Real>(0.7, Vec3(1.0, 2.0, -0.5).normalized()));
    const Vec3 shift(0.3, -0.2, 0.9);
    for (int moved = 0; moved < 2; ++moved)
    {
        RealVecX x = obj.x;
        std::vector<Vec3> pins = mesh.pinned_rest;
        if (moved)
        {
            for (Index i = 0; i < n3 / 3; ++i) x.segment<3>(3 * i) = q * Vec3(x.segment<3>(3 * i)) + shift;
            for (Vec3& v : pins) v = q * v + shift;
        }
        RealVecX b = RealVecX::Zero(n3);
        arap.add_forces(x, pins, b, 1.0);
        const Real rel = (K * x - b).norm() / b.norm();
        std::printf("arap force balance (%s): %zu tris, rel residual %.2e\n", moved ? "rotated" : "rest", arap.tris.size(), rel);
        ASSERT(rel < 1e-10, "ARAP force balance violated");

        // element_strain: 0 under rigid motion, sqrt(2) * 0.1 under a uniform 1.1 scaling (both singular values 1.1).
        std::vector<Real> strain;
        arap.element_strain(x, pins, strain);
        ASSERT(strain.size() == mesh.triangles.size(), "ARAP strain: one value per mesh triangle");
        for (Real v : strain) ASSERT(v < 1e-10, "ARAP strain not zero under rigid motion");
        std::vector<Vec3> pins_s = pins;
        for (Vec3& v : pins_s) v *= 1.1;
        arap.element_strain(1.1 * x, pins_s, strain);
        for (Real v : strain) ASSERT(std::abs(v - std::sqrt(2.0) * 0.1) < 1e-10, "ARAP strain wrong under uniform scaling");
    }

    // ARAP + hinge bending from tri_cloth, curved rest (l0 > 0): force balance under a rigid motion, pins moved too
    {
        Object o = tri_cloth(s, { 0 }, Stiffness{ 1.0, 0.0, 0.5 }, Vec3::Zero(), 1.0, TriEnergy::ARAP, /*flat_bend_rest=*/false);
        ASSERT(!o.energies.bending.elems.empty() && o.energies.springs.constraints.empty(), "ARAP skirt: no hinges or has springs");
        std::vector<Triplet> tr;
        tr.reserve(o.energies.arap.triplet_count() + o.energies.bending.triplet_count());
        o.energies.for_each([&](const auto& e) { e.add_stiffness_triplets(tr, 1.0); });
        SparseMat Kt(o.num_dofs(), o.num_dofs());
        Kt.setFromTriplets(tr.begin(), tr.end());
        RealVecX x = o.x;
        std::vector<Vec3> pins = o.mesh.pinned_rest;
        for (Index i = 0; i < o.num_particles(); ++i) x.segment<3>(3 * i) = q * Vec3(x.segment<3>(3 * i)) + shift;
        for (Vec3& v : pins) v = q * v + shift;
        RealVecX bt = RealVecX::Zero(o.num_dofs());
        o.energies.for_each([&](const auto& e) { e.add_forces(x, pins, bt, 1.0); });
        const Real rel = (Kt * x - bt).norm() / bt.norm();
        Real l0max = 0.0;
        for (const auto& e : o.energies.bending.elems) l0max = std::max(l0max, e.l0);
        std::printf("arap+hinge force balance (rotated): %zu hinges, max l0 %.3f, rel residual %.2e\n", o.energies.bending.elems.size(), l0max, rel);
        ASSERT(l0max > 0.0 && rel < 1e-10, "ARAP + hinge force balance violated");
        Object f = tri_cloth(s, { 0 }, Stiffness{ 1.0, 0.0, 0.5 }, Vec3::Zero(), 1.0, TriEnergy::ARAP, true);
        for (const auto& e : f.energies.bending.elems) ASSERT(e.l0 == 0.0, "flat_bend_rest left l0 != 0");
    }

    // forward sim of the Tri skirt and the Tri square (row pinned) with ARAP over a sphere: must stay finite and not fly off
    for (const ClothType type : { ClothType::Skirt, ClothType::Square })
    {
        AppConfig cfg;
        cfg.cloth.cloth_type = type;
        cfg.cloth.mesh_gen = MeshGen::Tri; cfg.cloth.tri_energy = TriEnergy::ARAP;
        cfg.cloth.tri_h = 0.07; cfg.cloth.tri_smooth_iters = 5;
        cfg.cloth.width = cfg.cloth.height = 12;
        cfg.world.colliders = { make_sphere(type == ClothType::Skirt ? Vec3(0.0, 0.55, 0.0) : Vec3(0.5, 0.6, 0.5), 0.25) };
        cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
        cfg.solver.secs = 1; cfg.solver.n_iters = 100;
        WorldSetup world = prepare_world(cfg);
        const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
        SimRunResult r;
        r.obj = build_run_cloth(cfg, cfg.guess_k());
        ASSERT(r.obj.energies.springs.constraints.empty() && !r.obj.energies.arap.tris.empty() && !r.obj.energies.bending.elems.empty(), "ARAP cloth has springs, no triangles or no hinges");
        construct_pd_lhs(r.obj, dt);
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs, cfg.solver.frame_substeps, r.tape, "arap_check", false, false);
        const Real max_abs = r.obj.x.cwiseAbs().maxCoeff();
        std::printf("arap %s forward: %d free particles, max |x| %.3f\n", type == ClothType::Skirt ? "skirt" : "square", (int)r.obj.num_particles(), max_abs);
        ASSERT(std::isfinite(max_abs) && max_abs < 5.0, "ARAP cloth sim diverged");
    }
    return 0;
}

// `diffpd --anderson-check`: Anderson acceleration (anderson.h) on (1) a linear contraction v <- A v + b (eigenvalues in (0, 0.99], like PD) with spectral
// radius 0.99, where it must be >= 100x closer to the fixed point than the plain iteration (3e-4 vs 0.3, as a numpy reference), and (2) the gap-aware 10x10
// cloth on a sphere, where 150 accelerated iterations must land on the pose of 1000 plain ones (same fixed point).
static int run_anderson_check()
{
    {
        const Index n = 60;
        RealVecX a(n), b(n), v_plain = RealVecX::Zero(n), v_aa = RealVecX::Zero(n);
        for (Index i = 0; i < n; ++i) { a(i) = 0.99 * (i + 1) / n; b(i) = 1.0 + 0.01 * i; }
        const RealVecX v_star = b.cwiseQuotient(RealVecX::Ones(n) - a);
        Anderson aa(5, n);
        for (int k = 0; k < 100; ++k)
        {
            v_plain = a.cwiseProduct(v_plain) + b;
            RealVecX g = a.cwiseProduct(v_aa) + b;
            aa.apply(v_aa, g);
            v_aa = g;
        }
        const Real err_plain = (v_plain - v_star).norm() / v_star.norm(), err_aa = (v_aa - v_star).norm() / v_star.norm();
        std::printf("linear contraction, 100 iterations: rel error plain %.1e, Anderson %.1e\n", err_plain, err_aa);
        std::fflush(stdout);
        ASSERT(err_aa < 1e-3 && err_plain > 1e-1, "Anderson does not accelerate a linear contraction");
    }
    AppConfig cfg;
    cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad;
    cfg.cloth.width = cfg.cloth.height = 10; cfg.cloth.size_x = cfg.cloth.size_y = 2.0;
    cfg.cloth.pin_mode = PinMode::CORNERS;
    cfg.world.colliders = { make_sphere(Vec3(1.0, 0.3, 1.0), 0.5) };
    cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
    cfg.world.contact.model = ContactModel::Gap; cfg.world.contact.margin = 0.01;
    cfg.solver.secs = 1;
    const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    auto simulate = [&](int m, int n_iters)
    {
        cfg.solver.anderson_m = m;
        WorldSetup world = prepare_world(cfg);
        SimRunResult r;
        r.obj = build_run_cloth(cfg, cfg.guess_k());
        construct_pd_lhs(r.obj, dt);
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "anderson_check", /*export_obj=*/false);
        return r;
    };
    const SimRunResult plain = simulate(0, 1000), accel = simulate(5, 150), short_plain = simulate(0, 150);
    const Real gap_aa = (plain.obj.x - accel.obj.x).cwiseAbs().maxCoeff(), gap_plain = (plain.obj.x - short_plain.obj.x).cwiseAbs().maxCoeff();
    std::printf("cloth on sphere, final pose vs 1000 plain iterations: 150 Anderson %.1e m, 150 plain %.1e m\n", gap_aa, gap_plain);
    ASSERT(gap_aa < 1e-7, "Anderson did not converge to the plain fixed point");
    return 0;
}

// `diffpd --anderson-check <file.conf>`: settles the config's cloth, then runs its guess forward with Anderson off and on
// (m = 5), both at the config's n_iters, and prints the largest position gap between the two trajectories (over all
// frames and at the last one) plus each run's time and residual tail. Converged runs must match to solver tolerance.
static int run_anderson_compare(const std::string& path)
{
    AppConfig cfg;
    ASSERT(load_config(path, cfg), "cannot load config " << path);
    settle_all(cfg, /*headless=*/true);
    const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    auto simulate = [&](int m)
    {
        cfg.solver.anderson_m = m;
        WorldSetup world = prepare_world(cfg);
        SimRunResult r;
        r.obj = build_run_cloth(cfg, cfg.guess_k());
        attach_waist(r.obj, world);
        construct_pd_lhs(r.obj, dt);
        const auto t0 = std::chrono::steady_clock::now();
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "anderson_check", /*export_obj=*/false);
        std::vector<Real> rel;
        for (const StepResidual& s : r.tape.forward_residual) rel.push_back(s.rel);
        std::sort(rel.begin(), rel.end(), std::greater<Real>());
        const size_t n_tail = std::max<size_t>(1, rel.size() / 10);
        std::printf("[anderson-check] m = %d: %d free particles, %d steps x %d iters, %.1f s, rel tail10 %.1e max %.1e\n", m,
                    (int)r.obj.num_particles(), n_steps, cfg.solver.n_iters,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                    std::accumulate(rel.begin(), rel.begin() + n_tail, 0.0) / n_tail, rel.front());
        std::fflush(stdout);
        return r;
    };
    const SimRunResult plain = simulate(0), accel = simulate(5);
    Real gap_max = 0.0; int gap_frame = 0;
    for (size_t t = 0; t < plain.tape.positions.size(); ++t)
    {
        const Real gap = (plain.tape.positions[t] - accel.tape.positions[t]).cwiseAbs().maxCoeff();
        if (gap > gap_max) { gap_max = gap; gap_frame = (int)t; }
    }
    std::printf("[anderson-check] max |x_plain - x_AA|: %.2e m over the trajectory (step %d), %.2e m at the last step\n",
                gap_max, gap_frame, (plain.tape.positions.back() - accel.tape.positions.back()).cwiseAbs().maxCoeff());
    return 0;
}

// `diffpd --chunk-check <file.conf>`: runs the config's guess for its whole horizon, then re-runs the second half as a
// chunk (first_step = n_steps / 2) started from the full run's exact state at that step. The chunk must reproduce the
// full trajectory, which proves animated colliders, skinned bodies and the waist are posed from the global step.
static int run_chunk_check(const std::string& path)
{
    AppConfig cfg;
    ASSERT(load_config(path, cfg), "cannot load config " << path);
    settle_all(cfg, /*headless=*/true);
    const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
    const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;
    const int  first   = n_steps / 2;
    WorldSetup world = prepare_world(cfg);
    world.collision.collect_backward = false; // forward only: the positions below must not depend on the backward data
    auto simulate = [&](int steps, int first_step, const Tape* start)
    {
        SimRunResult r;
        r.obj = build_run_cloth(cfg, cfg.guess_k());
        attach_waist(r.obj, world);
        construct_pd_lhs(r.obj, dt);
        if (start)
        {
            r.obj.x = Eigen::Map<const RealVecX>(start->positions[first_step].data(),  r.obj.num_dofs());
            r.obj.v = Eigen::Map<const RealVecX>(start->velocities[first_step].data(), r.obj.num_dofs());
        }
        pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, steps, cfg.solver.frame_substeps, r.tape, "chunk_check", /*export_obj=*/false,
                   false, nullptr, cfg.world.unresolved_contact_threshold, false, first_step);
        return r;
    };
    const SimRunResult full  = simulate(n_steps, 0, nullptr);
    const SimRunResult chunk = simulate(n_steps - first, first, &full.tape);
    ASSERT(!chunk.tape.has_backward_data, "chunk-check: the tape must record that backward data was skipped");
    for (const Contacts& step_contacts : chunk.tape.contacts)
        for (const Contact& c : step_contacts)
            ASSERT(c.dvc_dx.isZero(0.0) && c.gap_grad.isZero(0.0), "chunk-check: collect_backward = false still filled backward data");
    Real gap = 0.0;
    for (size_t t = 0; t < chunk.tape.positions.size(); ++t)
        gap = std::max(gap, (chunk.tape.positions[t] - full.tape.positions[first + t]).cwiseAbs().maxCoeff());
    const Real loss = Loss(chunk.tape, full.tape, 1, first).total;
    std::printf("[chunk-check] %d-step chunk from step %d: max position gap %.2e m, loss vs full run %.2e\n", n_steps - first, first, gap, loss);
    ASSERT(gap < 1e-9, "chunk does not reproduce the full run");
    return 0;
}

// `diffpd --shape-check`: the contract each shape's query() gives the backward pass, against central differences of the
// query itself. At random points near every shape (skinned bodies: only dvc_dx, at the end) it checks
//   gap_grad    d(dist)/dx          == (pos - surface_point) / dist      (what speculative contact uses)
//   curvature   dn/dx               == inv_r (I - n n^T - a a^T)         (0 for a plane, 0 for a mesh)
//   normal_correction   == -(dn/dx)^T (d_n z_perp + z_n m (v+ - v_c))    (the real backward function, numeric dn/dx)
//   J_s                 == d(surface_point)/dx                          (every shape but a plane; mesh faces, edges, vertices)
//   dvc_dx (rigid_velocity_gradient) == d(v_c)/dx, v_c = v + w x (q - pivot), and the backward term m z_n G^T n == -m z_n J_s^T (w x n)
// A point is skipped when a perturbation of +-eps changes the closest feature (mesh triangle/feature, capsule regime).
static int run_shape_check()
{
    CollisionWorld world;
    TriMesh        mesh;
    ASSERT(load_trimesh_obj(animation_path("tri_sphere.obj"), mesh), "shape-check needs animation/tri_sphere.obj");
    world.trimeshes.push_back(std::move(mesh));

    struct Case { const char* name; Collider collider; Vec3 center; Real spread; bool rotates; bool shell = false; }; // shell: gap thickness > 0 (offset_mesh_contact)
    Collider mesh_collider;
    mesh_collider.type      = ColliderType::Mesh;
    mesh_collider.mesh_id   = 0;
    mesh_collider.rigid_pose = { Vec3(0.2, 0.1, -0.3), Eigen::Quaternion<Real>(Eigen::AngleAxis<Real>(0.7, Vec3(1, 2, 3).normalized())) };
    Collider arc_collider = make_arc(Vec3::Zero(), 0.5, 0.15); // half torus
    arc_collider.rigid_pose = { Vec3(0.1, -0.2, 0.3), Eigen::Quaternion<Real>(Eigen::AngleAxis<Real>(0.6, Vec3(1, -1, 2).normalized())) };
    const auto rotating = [](Collider c) { c.rotation_axis = RotationAxis::Y; c.omega = 1.3; c.rotation_origin = Vec3(0.2, 0.1, -0.1); return c; };
    const std::vector<Case> cases = {
        { "sphere",   rotating(make_sphere(Vec3(0.3, -0.2, 0.1), 0.7)),                    Vec3(0.3, -0.2, 0.1), 1.4, true  },
        { "cylinder", rotating(make_cylinder(Vec3(0.1, 0.0, 0.2), Vec3(0.3, 1.0, 0.2), 0.4)), Vec3(0.1, 0.5, 0.2), 1.0, true },
        { "plane",    make_plane(Vec3(0.0, 0.1, 0.0), Vec3(0.2, 1.0, 0.1)),                Vec3(0.0, 0.1, 0.0),  1.0, false },
        { "capsule",  rotating(make_capsule(Vec3(0.0, 0.0, 0.0), Vec3(0.2, 1.0, 0.1), 0.3)), Vec3(0.1, 0.5, 0.05), 1.3, true },
        { "mesh",     mesh_collider,                                                       mesh_collider.rigid_pose.position, 0.9, true },
        { "arc",      rotating(arc_collider),                                              arc_collider.rigid_pose.position,  1.0, true },
        { "mesh shell", mesh_collider,                                                     mesh_collider.rigid_pose.position, 0.9, true, true },
    };

    unsigned long long seed = 12345;
    const auto rnd = [&] { seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; return Real(seed >> 11) / 9007199254740992.0; };
    const auto rand_vec = [&] { return Vec3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5); };

    const Real eps = 1e-6, tol = 1e-5;
    int failures = 0;
    for (const Case& cs : cases)
    {
        const ColliderPose pose = collider_pose_at(cs.collider, 0.0);
        const auto geom = [&](const Vec3& p, Contact& out)
        {
            const Real d = contact_geometry(world, cs.collider, 0, pose, 0, p, out);
            if (cs.shell) offset_mesh_contact(out, p, d);
            return d;
        };
        const auto regime_differs = [](const Contact& a, const Contact& b)
        { return a.triangle_id != b.triangle_id || a.feature != b.feature || (a.axis.squaredNorm() > 0.0) != (b.axis.squaredNorm() > 0.0); };

        // contact-point velocity of a point q on the surface: analytic colliders use collider_point_velocity, the mesh
        // (posed by a track) a given omega about its origin
        const bool is_mesh = cs.collider.type == ColliderType::Mesh;
        const Vec3 omega   = is_mesh ? Vec3(0.4, -0.7, 1.1) : collider_omega_vec(cs.collider);
        const auto vel     = [&](const Vec3& q) { return is_mesh ? Vec3(omega.cross(q - cs.collider.rigid_pose.position)) : collider_point_velocity(cs.collider, q, 0.0); };

        int  tested = 0, face = 0, edge = 0, vertex = 0, arc_part = 0, cap_part = 0, shell_edge = 0, shell_vertex = 0;
        Real worst = 0.0;
        for (int s = 0; s < 400; ++s)
        {
            const Vec3 x = cs.center + cs.spread * 2.0 * rand_vec();
            Contact c0;
            const Real d0 = geom(x, c0);
            if (std::abs(d0) < 1e-3) continue; // on the surface: the normal is undefined there

            Vec3 grad_d; Mat3 Jn, Js, G;
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k)
            {
                Vec3 e = Vec3::Zero(); e[k] = eps;
                Contact cp, cm;
                const Real dp = geom(x + e, cp), dm = geom(x - e, cm);
                if (regime_differs(c0, cp) || regime_differs(c0, cm)) { ok = false; break; }
                grad_d[k]  = (dp - dm) / (2.0 * eps);
                Jn.col(k)  = (cp.normal - cm.normal) / (2.0 * eps);
                Js.col(k)  = (cp.surface_point - cm.surface_point) / (2.0 * eps);
                G.col(k)   = (vel(cp.surface_point) - vel(cm.surface_point)) / (2.0 * eps);
            }
            if (!ok) continue;
            ++tested;
            if (cs.collider.type == ColliderType::Arc) (c0.axis.squaredNorm() > 0.0 ? arc_part : cap_part)++;
            if (c0.triangle_id >= 0) { face += c0.feature == ContactFeature::Face; edge += c0.feature == ContactFeature::Edge; vertex += c0.feature == ContactFeature::Vertex; }
            if (cs.shell && d0 > 0.0) { shell_edge += c0.feature == ContactFeature::Edge; shell_vertex += c0.feature == ContactFeature::Vertex; }

            const auto err = [&](const char* what, const auto& got, const auto& want)
            {
                const Real e = (got - want).norm() / (1.0 + want.norm());
                worst = std::max(worst, e);
                if (e > tol) { std::printf("[shape-check] %s point %d: %s error %.2e (feature %d)\n", cs.name, s, what, e, (int)c0.feature); ++failures; }
            };

            err("gap_grad", grad_d, Vec3(x - c0.surface_point) / d0);

            const Mat3 want_Jn = c0.inv_r * (Mat3::Identity() - c0.normal * c0.normal.transpose() - c0.axis_scale * c0.axis * c0.axis.transpose());
            if (c0.triangle_id >= 0 && !cs.shell) err("curvature", Jn, Mat3::Zero().eval()); else err("curvature", Jn, want_Jn);
            if (cs.shell && d0 > 0.0) err("normal", c0.normal, grad_d); // outside, the shell normal is grad d

            c0.d_n = 0.7; c0.v_c = Vec3(0.1, -0.2, 0.3);
            // at an active contact z_perp and v+ - v_c are tangent (that is why normal_correction needs no n n^T term)
            const auto tangent = [&] { const Vec3 r = rand_vec(); return Vec3(r - c0.normal * c0.normal.dot(r)); };
            const Vec3 z_perp = tangent(), v_plus = c0.v_c + tangent();
            const Real z_n = 0.9, m = 1.3;
            const Vec3 want_nc = -Jn.transpose() * (c0.d_n * z_perp + z_n * m * (v_plus - c0.v_c));
            err("normal_correction", normal_correction(c0, z_perp, v_plus, z_n, m, false), want_nc);

            if (cs.rotates)
            {
                const Real R = collider_surface_radius(cs.collider);
                err("J_s", visit_shape(cs.collider.type, [&](auto shape) { return shape.J_s(c0, R); }), Js);
                c0.dvc_dx = rigid_velocity_gradient(cs.collider, c0, omega);
                err("dvc_dx", c0.dvc_dx, G);
                // the term backward_pd_contact adds, against the formula it replaced
                err("velocity term", Vec3(m * z_n * (c0.dvc_dx.transpose() * c0.normal)), Vec3(-m * z_n * (Js.transpose() * omega.cross(c0.normal))));
            }
        }
        std::printf("[shape-check] %-8s %3d points, worst relative error %.2e", cs.name, tested, worst);
        if (cs.collider.type == ColliderType::Mesh) std::printf("  (faces %d, edges %d, vertices %d)", face, edge, vertex);
        if (cs.shell) std::printf("  (outside: edges %d, vertices %d)", shell_edge, shell_vertex);
        std::printf("\n");
        ASSERT(tested >= 20, cs.name << ": only " << tested << " usable points");
        if (cs.collider.type == ColliderType::Mesh) ASSERT(face > 0 && edge > 0, "mesh: the check must cover faces and edges");
        if (cs.shell) ASSERT(shell_edge > 0 && shell_vertex > 0, "mesh shell: the check must cover edges and vertices outside the surface");
        if (cs.collider.type == ColliderType::Arc) { std::printf("[shape-check] arc: %d points on the arc, %d on the end caps\n", arc_part, cap_part); ASSERT(arc_part > 0 && cap_part > 0, "arc: the check must cover the arc and the end caps"); }
    }
    // Skinned body (the default animation's walking body): Contact::dvc_dx = skinned_velocity_gradient against central differences of
    // skinned_surface_velocity at the closest point, the full 3x3 (the friction backward reads every row of G, the frictionless one only
    // G^T n), at the busiest frame of the track. Points: body vertices moved by up to +-1 cm, both sides of the surface.
    {
        AppConfig cfg; // the default world has the skinned body
        WorldSetup ws = prepare_world(cfg);
        CollisionWorld& w = ws.collision;
        int ci = -1;
        for (int i = 0; i < (int)w.colliders.size(); ++i)
            if (w.colliders[i].type == ColliderType::Skinned) { ci = i; break; }
        ASSERT(ci >= 0, "shape-check: the default animation '" << cfg.world.animation_file << "' has no skinned body");
        const Collider& col  = w.colliders[ci];
        const int       id   = col.skinned_id;
        const int       n_fr = w.skinned_meshes[id].n_frames;
        int best = 0; Real best_speed = -1.0;
        for (int f = 0; f + 1 < n_fr; f += 5)
        {
            w.stamp_skinned_body(id, 1, f);
            Real s = 0.0;
            for (const Vec3& v : w.skinned_states[id].v) s += v.norm();
            if (s > best_speed) { best_speed = s; best = f; }
        }
        w.stamp_skinned_body(id, 1, best);
        const SkinnedState& st   = w.skinned_states[id];
        const ColliderPose  pose = collider_pose_at(col, 0.0);
        const auto vel = [&](const Contact& c) { return skinned_surface_velocity(w, id, c.triangle_id, c.bary); };
        int  tested = 0, face = 0, edge = 0, vertex = 0;
        Real worst = 0.0, tangential = 0.0;
        for (int s = 0; s < 600; ++s)
        {
            const Vec3 x = st.x[(size_t)(rnd() * (st.x.size() - 1))] + 0.02 * rand_vec();
            Contact c0;
            contact_geometry(w, col, ci, pose, 0, x, c0);
            if (c0.triangle_id < 0) continue;
            Mat3 G_fd;
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k)
            {
                Vec3 e = Vec3::Zero(); e[k] = eps;
                Contact cp, cm;
                contact_geometry(w, col, ci, pose, 0, x + e, cp);
                contact_geometry(w, col, ci, pose, 0, x - e, cm);
                if (cp.triangle_id != c0.triangle_id || cm.triangle_id != c0.triangle_id || cp.feature != c0.feature || cm.feature != c0.feature
                    || cp.feature_index != c0.feature_index || cm.feature_index != c0.feature_index) { ok = false; break; }
                G_fd.col(k) = (vel(cp) - vel(cm)) / (2.0 * eps);
            }
            if (!ok) continue;
            ++tested;
            face += c0.feature == ContactFeature::Face; edge += c0.feature == ContactFeature::Edge; vertex += c0.feature == ContactFeature::Vertex;
            const Mat3 G = skinned_velocity_gradient(w, id, c0.triangle_id, c0.feature, c0.feature_index);
            const Real e = (G - G_fd).norm() / (1.0 + G_fd.norm());
            worst = std::max(worst, e);
            tangential = std::max(tangential, ((Mat3::Identity() - c0.normal * c0.normal.transpose()) * G_fd).norm()); // the rows friction adds
            if (e > tol) { std::printf("[shape-check] skinned point %d: dvc_dx error %.2e (feature %d)\n", s, e, (int)c0.feature); ++failures; }
        }
        std::printf("[shape-check] skinned  %3d points at frame %d (mean vertex speed %.2f m/s), worst relative error %.2e  (faces %d, edges %d, vertices %d), max |tangential rows of G| %.2f 1/s\n",
                    tested, best, best_speed / st.v.size(), worst, face, edge, vertex, tangential);
        ASSERT(tested >= 100 && face > 0 && edge > 0 && vertex > 0, "skinned: the check must cover faces, edges and vertices (" << tested << " points)");
        ASSERT(tangential > 0.1, "skinned: G has no tangential rows at this frame, the check would not test what friction reads");
    }
    ASSERT(failures == 0, failures << " shape-check errors");
    return 0;
}

// `diffpd --global-solve-check`: solve_global Scalar and ScalarAvx2 (N x N factor, 3 right-hand sides) against Full (3N x 3N) on every energy family, damped and not.
static int run_global_solve_check()
{
    int failures = 0;
    auto cfg_of = [](ClothType t, MeshGen m, TriEnergy e) { AppConfig c; c.cloth.cloth_type = t; c.cloth.mesh_gen = m; c.cloth.tri_energy = e; return c; };
    const std::pair<const char*, AppConfig> cases[] = {
        { "quad square", cfg_of(ClothType::Square,  MeshGen::Quad, TriEnergy::Springs) },
        { "quad skirt",  cfg_of(ClothType::Skirt,   MeshGen::Quad, TriEnergy::Springs) },
        { "tri springs", cfg_of(ClothType::Square,  MeshGen::Tri,  TriEnergy::Springs) },
        { "tri ARAP",    cfg_of(ClothType::Square,  MeshGen::Tri,  TriEnergy::ARAP) },
        { "pattern + seams", cfg_of(ClothType::Pattern, MeshGen::Tri, TriEnergy::ARAP) },
    };
    for (bool damp : { false, true })
        for (const auto& [name, base] : cases)
        {
            AppConfig cfg = base;
            cfg.solver.damping_enabled = damp; cfg.solver.damping_alpha = 0.1; cfg.solver.damping_beta = 0.01;
            Object obj = build_cloth(cfg, cfg.guess_k(), cfg.cloth.origin);
            obj.global_solve = GlobalSolve::ScalarAvx2; // factors everything the three methods need (Scalar when this CPU has no AVX2)
            construct_pd_lhs(obj, 1.0 / 60.0);
            const bool avx2 = obj.global_solve == GlobalSolve::ScalarAvx2;
            const RealVecX g = RealVecX::Random(obj.num_dofs());
            obj.global_solve = GlobalSolve::Full;
            const RealVecX full = solve_global(obj, g);
            auto rel = [&](GlobalSolve m) { obj.global_solve = m; return (solve_global(obj, g) - full).cwiseAbs().maxCoeff() / full.cwiseAbs().maxCoeff(); };
            const Real e_scalar = rel(GlobalSolve::Scalar), e_avx2 = avx2 ? rel(GlobalSolve::ScalarAvx2) : 0.0;
            std::printf("%-16s %-7s N=%-6d rel err: Scalar %.2e  ScalarAvx2 %s%.2e %s\n", name, damp ? "damped" : "", (int)obj.num_particles(), e_scalar, avx2 ? "" : "(no AVX2: skipped) ", e_avx2,
                        e_scalar < 1e-12 && e_avx2 < 1e-12 ? "ok" : "FAIL");
            failures += e_scalar >= 1e-12 || e_avx2 >= 1e-12;
        }
    { // anisotropic energy (rail along x on the top row): construct_pd_lhs must force Full, and the solve must match a dense solve of L
        AppConfig cfg = cfg_of(ClothType::Square, MeshGen::Quad, TriEnergy::Springs);
        cfg.cloth.pin_mode = PinMode::NONE;
        Object obj = build_cloth(cfg, cfg.guess_k(), cfg.cloth.origin);
        obj.energies.rails.k = 1e4;
        for (int i = 0; i < cfg.cloth.width; ++i)
        {
            const ParticleId dof = obj.mesh.vertices[i * cfg.cloth.height].dof; // grid(i, 0): the top row
            obj.energies.rails.add_rail(dof, obj.x.segment<3>(3 * dof), Vec3::UnitX());
        }
        obj.global_solve = GlobalSolve::ScalarAvx2;
        construct_pd_lhs(obj, 1.0 / 60.0);
        const RealVecX g = RealVecX::Random(obj.num_dofs());
        const Eigen::MatrixXd L_dense = Eigen::MatrixXd(obj.L);
        const RealVecX ref = L_dense.ldlt().solve(g);
        const Real err = (solve_global(obj, g) - ref).cwiseAbs().maxCoeff() / ref.cwiseAbs().maxCoeff();
        const bool ok = obj.global_solve == GlobalSolve::Full && err < 1e-9;
        std::printf("%-16s rail    N=%-6d forced Full: %s, rel err vs dense %.2e %s\n", "quad square", (int)obj.num_particles(),
                    obj.global_solve == GlobalSolve::Full ? "yes" : "NO", err, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}

// `diffpd --rail-check`: PinMode::RAIL on a quad and a tri square: one pinned end, rings every rail_stride-th top-edge particle and the last one,
// forced Full solve, then 90 steps of free hang: every ring must stay on the bar (offset across it ~ f/k), the hang must stay finite.
static int run_rail_check()
{
    int failures = 0;
    for (const MeshGen gen : { MeshGen::Quad, MeshGen::Tri })
    {
        AppConfig cfg;
        cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = gen; cfg.cloth.pin_mode = PinMode::RAIL; cfg.cloth.hang_mode = HangingMode::VERTICAL;
        cfg.cloth.tri_h = 0.08;
        Object obj = build_cloth(cfg, cfg.guess_k(), cfg.cloth.origin);
        const size_t rings = obj.energies.rails.rings.size();
        const size_t edge  = square_top_edge(cfg.cloth).size();
        const size_t want  = (edge - 1) / cfg.cloth.rail_stride + 1 - 1 + ((edge - 1) % cfg.cloth.rail_stride != 0); // strides from the start, plus the last, minus the pinned end
        const Real dt = 1.0 / 60.0;
        construct_pd_lhs(obj, dt);
        CollisionWorld world;
        Tape tape;
        pd_contact(obj, world, dt, cfg.solver.gravity, 30, 90, 1, tape, "rail_check", /*export_obj=*/false);
        Real worst = 0.0;
        for (const auto& r : obj.energies.rails.rings) worst = std::max(worst, Vec3(r.P * obj.x.segment<3>(3 * r.dof) - r.Pa).norm());
        // spacers: one per consecutive pair of selected vertices (rings + the pinned end), rest = initial distance, and they must not touch dphi/dk
        const auto& sp = obj.energies.spacers;
        Stiffness grad;
        const RealVecX z = RealVecX::Random(obj.num_dofs());
        obj.energies.spacers.precompute_local_derivative(obj.x, obj.mesh.pinned_rest);
        sp.add_param_gradient(z, obj.x, obj.v, obj.mesh.pinned_rest, dt, dt * dt, grad);
        const bool spacers_ok = sp.constraints.size() == rings && grad.sum() == 0.0; // the pinned end + the rings are rings + 1 vertices, so rings pairs
        const bool ok = spacers_ok && obj.mesh.pinned_rest.size() == 1 && rings > 0 && (gen == MeshGen::Tri || rings == want)
                        && obj.global_solve == GlobalSolve::Full && worst < 1e-3 && obj.x.allFinite();
        std::printf("[rail-check] %-4s %zu rings (edge %zu), %zu pinned, %zu spacers, solve %s, worst offset across the bar %.2e %s\n", gen == MeshGen::Quad ? "quad" : "tri",
                    rings, edge, obj.mesh.pinned_rest.size(), sp.constraints.size(), obj.global_solve == GlobalSolve::Full ? "Full" : "NOT Full", worst, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}

// `diffpd --collider-grad-check`: BackwardGradContact::colliders against central differences, for an analytic sphere moving at a constant velocity
// pushing a pinned-corner square cloth (both contact models). A rigid translation c_s = center + velocity * t_s gives
//   dL/dcenter = sum_s d_position[s]     dL/dvelocity = sum_s t_s d_position[s] + sum_s d_velocity[s]     (t_s = end_state(s) dt)
// The target is the same run with another sphere velocity, so the loss is non-zero. Needs converged solves and a fixed contact set to match.
static int run_collider_grad_check()
{
    int failures = 0;
    for (const ContactModel model : { ContactModel::RelativeVelocity, ContactModel::Gap })
    {
        AppConfig cfg;
        cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad; cfg.cloth.pin_mode = PinMode::CORNERS;
        cfg.cloth.width = cfg.cloth.height = 10; cfg.cloth.size_x = cfg.cloth.size_y = 2.0;
        cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
        cfg.world.contact.model = model;
        cfg.solver.secs = 1; cfg.solver.n_iters = 400; cfg.solver.n_iters_adjoint = 400;
        const Real dt = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
        const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;

        Collider hand = make_sphere(Vec3(1.0, 0.3, 1.0), 0.5);
        hand.velocity = Vec3(0.1, 0.15, 0.0);
        Collider target_hand = hand;
        target_hand.velocity = Vec3(0.0, 0.4, 0.1);

        auto simulate = [&](const Collider& c, bool backward_tape, WorldSetup& world, SimRunResult& r)
        {
            cfg.world.colliders = { c };
            world = prepare_world(cfg);
            world.collision.collect_backward = backward_tape;
            r.obj = build_run_cloth(cfg, cfg.guess_k());
            construct_pd_lhs(r.obj, dt);
            pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "collider_grad_check",
                       /*export_obj=*/false, /*verbose=*/false, nullptr, cfg.world.unresolved_contact_threshold);
        };
        WorldSetup tw; SimRunResult target;
        simulate(target_hand, false, tw, target);
        auto loss_of = [&](const Collider& c)
        {
            WorldSetup w; SimRunResult r;
            simulate(c, false, w, r);
            return Loss(r.tape, target.tape, cfg.solver.frame_substeps).total;
        };

        WorldSetup world; SimRunResult guess;
        simulate(hand, true, world, guess);
        const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
        const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
        const ColliderGrad& g = grad.colliders[0];
        Vec3 d_center = Vec3::Zero(), d_vel = Vec3::Zero();
        for (size_t s = 0; s < g.d_position.size(); ++s)
        {
            d_center += g.d_position[s];
            d_vel    += Real(s) * dt * g.d_position[s] + g.d_velocity[s];
        }

        const Real eps = 1e-5;
        Vec3 fd_center, fd_vel;
        for (int a = 0; a < 3; ++a)
        {
            Collider p = hand, m = hand;
            p.sphere_center[a] += eps; m.sphere_center[a] -= eps;
            fd_center[a] = (loss_of(p) - loss_of(m)) / (2 * eps);
            p = hand; m = hand;
            p.velocity[a] += eps; m.velocity[a] -= eps;
            fd_vel[a] = (loss_of(p) - loss_of(m)) / (2 * eps);
        }
        const Real e_center = (d_center - fd_center).norm() / std::max(fd_center.norm(), 1e-12);
        const Real e_vel    = (d_vel - fd_vel).norm() / std::max(fd_vel.norm(), 1e-12);
        const bool ok = e_center < 1e-3 && e_vel < 1e-3 && fd_center.norm() > 1e-9;
        std::printf("[collider-grad-check] %-16s loss %.3e\n  dL/dcenter  analytic (% .6e % .6e % .6e)  fd (% .6e % .6e % .6e)  rel err %.2e\n  dL/dvelocity analytic (% .6e % .6e % .6e)  fd (% .6e % .6e % .6e)  rel err %.2e  %s\n",
                    model == ContactModel::Gap ? "gap model" : "relative-velocity", loss.total,
                    d_center.x(), d_center.y(), d_center.z(), fd_center.x(), fd_center.y(), fd_center.z(), e_center,
                    d_vel.x(), d_vel.y(), d_vel.z(), fd_vel.x(), fd_vel.y(), fd_vel.z(), e_vel, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}

// BSplinePath on its own: partition of unity, clamped ends, a line reproduced from control points at the Greville abscissae, the mask, B^T the adjoint of B.
static void bspline_unit_checks()
{
    const int  K = 7, F = 61;
    const Vec3 start(1.0, 0.3, 1.0), end_dir(0.8, 0.4, 0.0);
    const BSplinePath path(K, F, start);
    ASSERT((path.B.rowwise().sum().array() - 1.0).abs().maxCoeff() < 1e-12 && path.B(0, 0) == 1.0 && path.B(F - 1, K - 1) == 1.0 && path.B.minCoeff() >= 0.0, "bspline: B is not a clamped partition of unity");
    const Real greville[7] = { 0.0, 1.0 / 12, 0.25, 0.5, 0.75, 11.0 / 12, 1.0 }; // control points on a line at these abscissae give that line at constant speed
    std::vector<Vec3> line_controls;
    for (Real g : greville) line_controls.push_back(start + g * end_dir);
    const std::vector<Vec3> line = path.positions(path.theta_from_controls(line_controls));
    for (int k = 0; k < F; ++k)
        ASSERT((line[k] - (start + Real(k) / (F - 1) * end_dir)).norm() < 1e-12, "bspline: control points on the Greville abscissae do not give a straight line at frame " << k);
    // the path is affine in theta: lin = positions(theta) - positions(theta_0) satisfies <lin, g> = <theta - theta_0, B^T g>, and the masked axis never moves
    const std::vector<Vec3> flat = path.positions(path.theta_from_controls(std::vector<Vec3>(K, start)));
    const RealVecX theta = RealVecX::Random(path.num_params()), theta0 = path.theta_from_controls(std::vector<Vec3>(K, start));
    const std::vector<Vec3> moved = path.positions(theta);
    std::vector<Vec3> g(F);
    for (Vec3& x : g) x = Vec3::Random();
    Real lhs = 0.0, masked = 0.0;
    for (int k = 0; k < F; ++k) { lhs += (moved[k] - flat[k]).dot(g[k]); masked = std::max(masked, std::abs(moved[k].z() - start.z())); }
    ASSERT(std::abs(lhs - (theta - theta0).dot(path.pullback(g))) < 1e-10 * (1.0 + std::abs(lhs)) && masked < 1e-12, "bspline: pullback is not the transpose of positions, or the masked axis moved");
    std::printf("[bspline-check] K=%d, %d frames, %d parameters: partition of unity, clamped ends, straight line, adjoint, mask ok\n", K, F, path.num_params());
}

// PathRegulariser: gradient against central differences of its own cost (all three terms active, some points outside the box), the physical units
// (a straight path at constant speed v costs speed * v^2 * T and no accel; a still path costs nothing) and the off switch.
static void path_regulariser_check()
{
    const int F = 41;
    PathRegulariser reg;
    reg.speed = 0.7; reg.accel = 0.3; reg.bound = 2.0;
    reg.box_min = Vec3(-0.5, -0.5, -0.1); reg.box_max = Vec3(0.5, 0.4, 0.1);
    std::vector<Vec3> p(F);
    for (Vec3& x : p) x = Vec3::Random();
    std::vector<Vec3> g(F, Vec3::Zero());
    reg.add(p, g);
    Real worst = 0.0;
    for (int k = 0; k < F; ++k)
        for (int a = 0; a < 3; ++a)
        {
            std::vector<Vec3> q = p, scratch(F, Vec3::Zero());
            const Real eps = 1e-4; // the cost is quadratic (central differences are exact) except at the box edge, so a big step only helps
            q[k][a] += eps; const Real up = reg.add(q, scratch);
            q[k][a] -= 2 * eps; scratch.assign(F, Vec3::Zero()); const Real dn = reg.add(q, scratch);
            worst = std::max(worst, std::abs(g[k][a] - (up - dn) / (2 * eps)) / (1.0 + std::abs(g[k][a]))); // relative: the cost is ~1e7, so the difference quotient has ~1e-3 of rounding
        }
    ASSERT(worst < 1e-7, "path regulariser: gradient differs from finite differences by (relative) " << worst);
    // a line at constant speed v for T seconds: integral |p'|^2 dt = v^2 T, no acceleration
    PathRegulariser units;
    units.speed = 1.0; units.accel = 1.0;
    std::vector<Vec3> line(61), gl(61, Vec3::Zero()), still(61, Vec3(0.3, 0.2, 0.1)), gs(61, Vec3::Zero());
    for (int k = 0; k < 61; ++k) line[k] = Vec3(0.5, 0.0, 0.0) * (k / 60.0); // 0.5 m/s for 1 s
    const Real c_line = units.add(line, gl), c_still = units.add(still, gs);
    ASSERT(std::abs(c_line - 0.25) < 1e-12 && c_still == 0.0, "path regulariser: cost of a constant-speed line is " << c_line << " (expected 0.25), of a still path " << c_still);
    PathRegulariser off;
    std::vector<Vec3> go(F, Vec3::Zero());
    ASSERT(off.add(p, go) == 0.0 && go[3].isZero(0.0), "path regulariser: weights 0 must switch every term off");
    std::printf("[optim-check] path regulariser: gradient vs finite differences %.1e, line at 0.5 m/s costs 0.25, still path 0, weights 0 off: ok\n", worst);
}

// `diffpd --optim-check`: the optim/ blocks without a simulation. Adam: the first step moves every component by lr0 whatever its gradient scale
// (1 and 1e-9 here), and on a quadratic with those two scales it ends at the minimum.
static int run_optim_check()
{
    bspline_unit_checks();
    path_regulariser_check();
    Adam adam;
    const RealVecX target = (RealVecX(3) << 0.7, -0.4, 0.2).finished(), scale = (RealVecX(3) << 1.0, 1e-5, 1e-9).finished();
    RealVecX theta = RealVecX::Zero(3);
    adam.step(theta, scale.cwiseProduct(theta - target));
    ASSERT((theta.array().abs() - adam.lr0).abs().maxCoeff() < 1e-9 * adam.lr0, "adam: the first step is not lr0 per component");
    for (int i = 0; i < 300; ++i) adam.step(theta, scale.cwiseProduct(theta - target));
    const Real err = (theta - target).cwiseAbs().maxCoeff();
    std::printf("[optim-check] adam on a quadratic with gradient scales 1 / 1e-5 / 1e-9: first step lr0 per component, final error %.2e %s\n", err, err < 1e-2 ? "ok" : "FAIL");
    return err < 1e-2 ? 0 : 1;
}

// `diffpd --track-grad-check`: track_position_gradient (the per-state collider gradient pulled back to the keyframes of an animated sphere
// track) against central differences of the loss w.r.t. one keyframe's position along a random direction (Blender axes), for several keyframes
// including the last ones (the guess track ends before the horizon, so the clamps are exercised), at 1 and 4 physics steps per frame.
static int run_track_grad_check()
{
    bspline_unit_checks();
    int failures = 0;
    struct Variant { ContactModel model; int substeps; };
    for (const Variant v : { Variant{ ContactModel::RelativeVelocity, 1 }, Variant{ ContactModel::RelativeVelocity, 4 }, Variant{ ContactModel::Gap, 1 } })
    {
        AppConfig cfg;
        cfg.cloth.cloth_type = ClothType::Square; cfg.cloth.mesh_gen = MeshGen::Quad; cfg.cloth.pin_mode = PinMode::CORNERS;
        cfg.cloth.width = cfg.cloth.height = 8; cfg.cloth.size_x = cfg.cloth.size_y = 2.0;
        cfg.world.animation_file = ""; cfg.world.waist_attach_enabled = false;
        cfg.world.contact.model = v.model;
        cfg.solver.secs = 1; cfg.solver.frame_substeps = v.substeps; cfg.solver.n_iters = 300; cfg.solver.n_iters_adjoint = 300;
        const Real dt      = 1.0 / (cfg.solver.FPS * cfg.solver.frame_substeps);
        const int  n_steps = cfg.solver.FPS * cfg.solver.frame_substeps * cfg.solver.secs;

        auto make_track = [](const Vec3& velocity, int frames) // a sphere moving at `velocity` (diffpd axes), stored in Blender axes
        {
            ColliderAnimation shape;
            shape.name = "track_grad_check"; shape.type = ColliderType::Sphere; shape.radius = 0.5;
            std::vector<Vec3> path;
            for (int k = 0; k < frames; ++k) path.push_back(Vec3(1.0, 0.3, 1.0) + velocity * (k / kColliderAnimFPS));
            const ColliderAnimation a = make_translation_track(shape, path);
            for (int k = 0; k < frames; ++k) // make_translation_track: positions back in sim axes, velocity 60 (p_k+1 - p_k), zero on the last frame, identity rotation
            {
                const Vec3 want_v = k + 1 < frames ? Vec3(kColliderAnimFPS * (path[k + 1] - path[k])) : Vec3(Vec3::Zero());
                ASSERT((blender_to_diffpd(a.frames[k].position) - path[k]).norm() < 1e-12 && (a.velocity_basis[k].linear_velocity - want_v).norm() < 1e-9
                       && a.frames[k].rotation.coeffs().isApprox(Eigen::Quaternion<Real>::Identity().coeffs()), "make_translation_track: frame " << k << " does not reproduce its path");
            }
            return a;
        };
        auto simulate = [&](ColliderAnimation anim, WorldSetup& world, SimRunResult& r)
        {
            cfg.world.colliders.clear();
            world = prepare_world(cfg);
            Collider c = make_sphere(Vec3::Zero(), 0.5);
            c.animated = true; c.anim_id = 0;
            world.collision.colliders = { c };
            precompute_velocity_basis(anim); // the perturbed copies must not keep the unperturbed velocities
            world.collision.animations = { std::move(anim) };
            r.obj = build_run_cloth(cfg, cfg.guess_k());
            construct_pd_lhs(r.obj, dt);
            pd_contact(r.obj, world.collision, dt, cfg.solver.gravity, cfg.solver.n_iters, n_steps, cfg.solver.frame_substeps, r.tape, "track_grad_check",
                       /*export_obj=*/false, /*verbose=*/false, nullptr, cfg.world.unresolved_contact_threshold);
        };
        const ColliderAnimation guess_track = make_track(Vec3(0.1, 0.15, 0.0), 50); // ends at 49 < n_steps / substeps = 60
        WorldSetup tw; SimRunResult target;
        simulate(make_track(Vec3(0.0, 0.4, 0.1), 70), tw, target);
        auto loss_of = [&](const ColliderAnimation& a) { WorldSetup w; SimRunResult r; simulate(a, w, r); return Loss(r.tape, target.tape, cfg.solver.frame_substeps).total; };

        WorldSetup world; SimRunResult guess;
        simulate(guess_track, world, guess);
        const Loss loss(guess.tape, target.tape, cfg.solver.frame_substeps);
        const BackwardGradContact grad = backward_pd_contact(guess.obj, world.collision, guess.tape, loss, cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
        const std::vector<Vec3> g = track_position_gradient(guess_track, cfg.solver.frame_substeps, grad.colliders[0].d_position, grad.colliders[0].d_velocity);

        const Vec3 u = Vec3(0.6, -0.3, 0.74).normalized();
        const Real eps = 1e-6;
        Real worst = 0.0, scale = 0.0;
        std::vector<std::array<Real, 3>> rows;
        for (const int k : { 0, 20, 47, 48, 49 })
        {
            ColliderAnimation p = guess_track, m = guess_track;
            p.frames[k].position += eps * u; m.frames[k].position -= eps * u;
            const Real fd = (loss_of(p) - loss_of(m)) / (2 * eps), an = g[k].dot(u);
            rows.push_back({ Real(k), an, fd });
            worst = std::max(worst, std::abs(an - fd)); scale = std::max(scale, std::abs(fd));
        }
        const bool ok = scale > 1e-9 && worst / scale < 1e-3;
        std::printf("[track-grad-check] %-16s %d substeps/frame, loss %.3e\n", v.model == ContactModel::Gap ? "gap model" : "relative-velocity", v.substeps, loss.total);
        for (const auto& r : rows) std::printf("  frame %2d  dL/dp.u analytic % .6e  fd % .6e\n", (int)r[0], r[1], r[2]);
        std::printf("  worst |analytic - fd| / max |fd| = %.2e  %s\n", worst / std::max(scale, 1e-300), ok ? "ok" : "FAIL");
        failures += !ok;

        if (v.substeps == 1 && v.model == ContactModel::RelativeVelocity) // the whole chain theta -> spline -> track -> sim -> loss, K = 7, z masked
        {
            const Vec3 start(1.0, 0.3, 1.0);
            const BSplinePath path(7, n_steps / cfg.solver.frame_substeps + 1, start);
            auto track_of = [&](const RealVecX& th) { return make_translation_track(guess_track, path.positions(th)); };
            std::vector<Vec3> controls;
            for (int j = 0; j < 7; ++j) controls.push_back(start + Vec3(0.02 * j, 0.05 * j, 0.0));
            const RealVecX theta = path.theta_from_controls(controls);
            const ColliderAnimation a = track_of(theta);
            WorldSetup ws; SimRunResult rs;
            simulate(a, ws, rs);
            const BackwardGradContact gs = backward_pd_contact(rs.obj, ws.collision, rs.tape, Loss(rs.tape, target.tape, cfg.solver.frame_substeps), cfg.solver.gravity, cfg.solver.n_iters_adjoint, dt);
            std::vector<Vec3> gp = track_position_gradient(a, cfg.solver.frame_substeps, gs.colliders[0].d_position, gs.colliders[0].d_velocity);
            for (Vec3& x : gp) x = blender_to_diffpd(x); // the track gradient is in Blender axes, the path is in diffpd axes
            const RealVecX g_theta = path.pullback(gp);
            Real worst_dir = 0.0, scale_dir = 0.0;
            for (int d = 0; d < 3; ++d)
            {
                const RealVecX dir = RealVecX::Random(path.num_params()).normalized();
                const Real fd = (loss_of(track_of(theta + eps * dir)) - loss_of(track_of(theta - eps * dir))) / (2 * eps), an = g_theta.dot(dir);
                std::printf("  spline direction %d  dL/dtheta.u analytic % .6e  fd % .6e\n", d, an, fd);
                worst_dir = std::max(worst_dir, std::abs(an - fd)); scale_dir = std::max(scale_dir, std::abs(fd));
            }
            const bool spline_ok = scale_dir > 1e-9 && worst_dir / scale_dir < 1e-3;
            std::printf("  spline chain (K=7, %d parameters): worst |analytic - fd| / max |fd| = %.2e  %s\n", path.num_params(), worst_dir / std::max(scale_dir, 1e-300), spline_ok ? "ok" : "FAIL");
            failures += !spline_ok;
        }
    }
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
