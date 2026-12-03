// read_ply_quads() and quad_cloth(): a cloth on a given quad mesh (declared in cloth/build.h).

#include "cloth/build.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>

QuadMesh read_ply_quads(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(path + ": cannot open");
    const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t h = raw.find("end_header\n");
    if (h == std::string::npos) throw std::runtime_error(path + ": no end_header");
    const std::string head = raw.substr(0, h);
    auto need = [&](const char* s) { if (head.find(s) == std::string::npos) throw std::runtime_error(path + ": header must contain '" + s + "'"); };
    need("format binary_little_endian 1.0");
    need("property double x\nproperty double y\nproperty double z\n");
    need("property list uint8 int32 vertex_indices");
    auto count = [&](const char* el) {
        const size_t p = head.find(el);
        if (p == std::string::npos) throw std::runtime_error(path + ": no '" + el + "'");
        return std::stoll(head.substr(p + std::strlen(el)));
    };
    const long long nv = count("element vertex "), nf = count("element face ");

    QuadMesh m;
    const char* p   = raw.data() + h + std::strlen("end_header\n");
    const char* end = raw.data() + raw.size();
    if (end - p < nv * 24 + nf * 17) throw std::runtime_error(path + ": file shorter than the header says");
    m.verts.resize(nv);
    for (long long i = 0; i < nv; ++i, p += 24) { double v[3]; std::memcpy(v, p, 24); m.verts[i] = Vec3(v[0], v[1], v[2]); }
    m.quads.resize(nf);
    for (long long i = 0; i < nf; ++i, p += 17)
    {
        if ((unsigned char)p[0] != 4) throw std::runtime_error(path + ": face " + std::to_string(i) + " is not a quad");
        int32_t q[4]; std::memcpy(q, p + 1, 16);
        for (int k = 0; k < 4; ++k)
        {
            if (q[k] < 0 || q[k] >= nv) throw std::runtime_error(path + ": face " + std::to_string(i) + " has a bad vertex index");
            m.quads[i][k] = q[k];
        }
    }
    if (p != end) throw std::runtime_error(path + ": extra bytes after the faces");
    return m;
}

// Every vertex free. Springs: stretch = quad edges, shear = both quad diagonals, bend = each pair of neighbours a, b of a vertex v
// that share no quad with v (on a regular grid: the i-1 -> i+1 springs of cloth(); at valence 3 / 5 / 6 there are 0 / 5 / 9 pairs).
// Rest lengths from `rest`, times rest_scale[kind]; positions start at `rest` (the caller sets obj.x for another start). Mass per vertex ~ its lumped area.
Object quad_cloth(const QuadMesh& rest, Stiffness stiffness, Real m_tot, Stiffness rest_scale)
{
    const Index nv = (Index)rest.verts.size();
    ASSERT(nv > 0 && !rest.quads.empty(), "quad_cloth: empty mesh");
    const auto& X = rest.verts;

    Object obj;
    obj.x.resize(3 * nv);
    obj.mass = MassDiag::Zero(3 * nv);
    SimMesh& mesh = obj.mesh;
    std::set<std::pair<Index, Index>> edges, diagonals;
    Real area = 0.0;
    for (const auto& q : rest.quads)
    {
        const bool d02 = (X[q[0]] - X[q[2]]).norm() <= (X[q[1]] - X[q[3]]).norm(); // split along the shorter diagonal (render only)
        const std::array<Index, 3> t0 = d02 ? std::array<Index, 3>{ q[0], q[1], q[2] } : std::array<Index, 3>{ q[0], q[1], q[3] };
        const std::array<Index, 3> t1 = d02 ? std::array<Index, 3>{ q[0], q[2], q[3] } : std::array<Index, 3>{ q[1], q[2], q[3] };
        mesh.triangles.push_back(t0);
        mesh.triangles.push_back(t1);
        const Real a = 0.5 * ((X[t0[1]] - X[t0[0]]).cross(X[t0[2]] - X[t0[0]]).norm() + (X[t1[1]] - X[t1[0]]).cross(X[t1[2]] - X[t1[0]]).norm());
        area += a;
        for (int k = 0; k < 4; ++k)
        {
            obj.mass.segment<3>(3 * q[k]).array() += a / 4;
            const Index u = q[k], v = q[(k + 1) % 4];
            edges.insert({ std::min(u, v), std::max(u, v) });
        }
        diagonals.insert({ std::min(q[0], q[2]), std::max(q[0], q[2]) });
        diagonals.insert({ std::min(q[1], q[3]), std::max(q[1], q[3]) });
    }
    obj.mass *= m_tot / area;

    std::vector<std::vector<Index>> nbrs(nv), vquads(nv);
    for (const auto& [u, v] : edges) { nbrs[u].push_back(v); nbrs[v].push_back(u); }
    for (size_t qi = 0; qi < rest.quads.size(); ++qi)
        for (Index v : rest.quads[qi]) vquads[v].push_back((Index)qi);
    auto in = [](const std::array<Index, 4>& q, Index x) { return q[0] == x || q[1] == x || q[2] == x || q[3] == x; };
    std::set<std::pair<Index, Index>> bends;
    for (Index v = 0; v < nv; ++v)
        for (size_t i = 0; i < nbrs[v].size(); ++i)
            for (size_t j = i + 1; j < nbrs[v].size(); ++j)
            {
                const Index a = nbrs[v][i], b = nbrs[v][j];
                bool same_quad = false; // a and b both in a quad that contains v
                for (Index qi : vquads[v]) same_quad |= in(rest.quads[qi], a) && in(rest.quads[qi], b);
                if (!same_quad) bends.insert({ std::min(a, b), std::max(a, b) });
            }

    for (Index v = 0; v < nv; ++v) { obj.x.segment<3>(3 * v) = X[v]; mesh.vertices.push_back({ ParticleId(v) }); }
    obj.v      = Velocities::Zero(3 * nv);
    obj.prev_x = obj.x;
    auto add = [&](const std::set<std::pair<Index, Index>>& s, SpringKind kind) {
        for (const auto& [a, b] : s) obj.energies.springs.add_edge(ParticleId(a), ParticleId(b), X[a], X[b], kind, stiffness[kind]);
    };
    add(edges, SpringKind::Stretch);
    add(diagonals, SpringKind::Shear);
    add(bends, SpringKind::Bend);
    for (auto& c : obj.energies.springs.constraints) c.l *= rest_scale[c.kind];
    mesh.edges.assign(edges.begin(), edges.end());
    return obj;
}
