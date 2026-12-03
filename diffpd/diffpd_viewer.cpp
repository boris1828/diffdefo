#include "diffpd_viewer.h"
#include "app/config_io.h"
#include "cloth/obj_output.h"
#include "collision/shapes.h"
#include "viewer_theme.h"

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"

// raygui's implementation triggers harmless warnings (unused params, a hidden local, an unused
// static helper) under this project's strict warning flags; silence them locally rather than
// project-wide since the noise is entirely inside the vendored header.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4457 4505)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#define RAYGUI_IMPLEMENTATION
#include "raygui.h"
#include "style_dark.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif

#include <cmath>
#include <algorithm>
#include <numeric>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace
{

// Recolors raygui's dark style from the current theme (font and metrics stay). Setting a DEFAULT property
// propagates to every control (and overrides the few per-control colors the dark style sets).
// Layout: controls are inset (background) on a panel with a border outline; hover = border fill with a blue
// outline; selected/pressed (active toggles, slider thumb, list items) = text-colored fill, background-colored text.
void apply_gui_style()
{
    const Theme& t = theme();
    const auto set = [](int property, Color c) { GuiSetStyle(DEFAULT, property, ColorToInt(c)); };
    set(BORDER_COLOR_NORMAL,   t.border);
    set(BASE_COLOR_NORMAL,     t.background);
    set(TEXT_COLOR_NORMAL,     t.text);
    set(BORDER_COLOR_FOCUSED,  t.blue);
    set(BASE_COLOR_FOCUSED,    t.border);
    set(TEXT_COLOR_FOCUSED,    t.guess);
    set(BORDER_COLOR_PRESSED,  t.blue);
    set(BASE_COLOR_PRESSED,    t.text);
    set(TEXT_COLOR_PRESSED,    t.background);
    set(BORDER_COLOR_DISABLED, t.panel);
    set(BASE_COLOR_DISABLED,   t.background);
    set(TEXT_COLOR_DISABLED,   t.border);
    set(LINE_COLOR,            t.border);
    set(BACKGROUND_COLOR,      t.panel);
}

// The chosen theme is remembered in a one-line file next to the saved configs (git-ignored with them). It is a
// viewer preference, not an experiment parameter, so it is not part of AppConfig.
std::string theme_prefs_path() { return std::string(CONFIGS_DIR_DEFAULT) + "/viewer.prefs"; }

int g_theme_index = 0;

// The cloth surface recolors by itself: ensure_surface_mesh refills its vertex colors when the color changes.
void set_theme(int index)
{
    g_theme_index = (index % kPaletteCount + kPaletteCount) % kPaletteCount;
    g_theme       = make_theme(kPalettes[g_theme_index]);
    apply_gui_style();

    std::error_code ec;
    std::filesystem::create_directories(CONFIGS_DIR_DEFAULT, ec);
    std::ofstream(theme_prefs_path()) << "theme " << kPalettes[g_theme_index].name << '\n';
}

void load_theme_prefs()
{
    std::ifstream in(theme_prefs_path());
    std::string key, name;
    in >> key;
    std::getline(in >> std::ws, name);
    while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
    for (int i = 0; i < kPaletteCount; ++i)
        if (key == "theme" && name == kPalettes[i].name) { g_theme_index = i; break; }
    g_theme = make_theme(kPalettes[g_theme_index]);
    apply_gui_style();
}

// F2 cycles the theme; called once per frame by every window loop.
void poll_theme_hotkey()
{
    if (IsKeyPressed(KEY_F2)) set_theme(g_theme_index + 1);
}

// Blender-style orbit camera (3-button-mouse-emulation scheme, trackpad friendly):
// left-drag orbits around `target`, Shift+left-drag or right-drag pans, scroll wheel zooms.
struct OrbitCamera
{
    Vector3 target   = { 0.0f, 0.55f, 0.0f }; // middle of the skirt + legs (skirt top at y = 1.1)
    float   distance = 2.2f;
    float   yaw      = -125.0f * DEG2RAD; // near-horizontal view of the skirt, from the front-left
    float   pitch    =   10.0f * DEG2RAD;
    bool    ortho    = false; // toggled by Numpad-5, Blender-style
    bool    top_locked = false; // true right after Numpad-7: camera looks straight down with
                                 // up = +Z, bypassing yaw/pitch below (which are singular at the
                                 // pole — up would end up parallel to the view direction)
};

// Shared FOV for both projections: used directly in perspective mode, and to size camera.fovy
// (raylib's ortho world-space height) in orthographic mode, so switching projections at the
// current distance doesn't jump the apparent framing.
constexpr float kPerspectiveFovY = 45.0f;

// Bottom-right recorder panel (REC/SHOT); defined here so the camera can ignore clicks on it.
constexpr float kRecBoxW = 200.0f, kRecBoxH = 30.0f, kRecBtnW = 90.0f, kRecShotW = 70.0f, kRecPad = 8.0f;

Rectangle recorder_panel_rect(int screen_width, int screen_height)
{
    const float w = kRecBoxW + kRecBtnW + kRecShotW + 4.0f * kRecPad;
    const float h = kRecBoxH + 2.0f * kRecPad;
    return { (float)screen_width - w - 10.0f, (float)screen_height - h - 10.0f, w, h };
}

void update_orbit_camera(OrbitCamera& orbit, Camera3D& camera)
{
    constexpr float rotate_speed = 0.01f;
    constexpr float pan_speed    = 0.0015f;
    constexpr float zoom_speed   = 0.1f;
    constexpr float min_distance = 0.1f;
    constexpr float max_pitch    = 89.0f * DEG2RAD;

    if (IsKeyPressed(KEY_KP_5)) orbit.ortho = !orbit.ortho;

    // Blender-style axis-aligned view snaps. Front/Right reuse the normal yaw/pitch orbit (world
    // up = +Y). Top needs up = +Z, which is degenerate for yaw/pitch at pitch=90°, so it's a
    // separate locked pose instead.
    if (IsKeyPressed(KEY_KP_1)) { orbit.yaw = 90.0f * DEG2RAD; orbit.pitch = 0.0f; orbit.top_locked = false; orbit.ortho = true; } // Front: look -Z
    if (IsKeyPressed(KEY_KP_3)) { orbit.yaw =  0.0f * DEG2RAD; orbit.pitch = 0.0f; orbit.top_locked = false; orbit.ortho = true; } // Right: look -X
    if (IsKeyPressed(KEY_KP_7)) { orbit.top_locked = true; orbit.ortho = true; }                                                  // Top:   look -Y

    // A press that starts on the recorder panel is not a camera drag, even if the cursor leaves it.
    static bool press_on_panel = false;
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT))
        press_on_panel = CheckCollisionPointRec(GetMousePosition(), recorder_panel_rect(GetScreenWidth(), GetScreenHeight()));
    const Vector2 mouse_delta = GetMouseDelta();

    const bool shift_held = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
    const bool pan_active   = !press_on_panel && ((IsMouseButtonDown(MOUSE_BUTTON_LEFT) && shift_held)
                            || IsMouseButtonDown(MOUSE_BUTTON_RIGHT));
    const bool orbit_active = !press_on_panel && IsMouseButtonDown(MOUSE_BUTTON_LEFT) && !shift_held;

    if (pan_active)
    {
        const Vector3 forward = Vector3Normalize(Vector3Subtract(orbit.target, camera.position));
        const Vector3 right   = Vector3Normalize(Vector3CrossProduct(forward, camera.up));
        const Vector3 up      = Vector3CrossProduct(right, forward);
        const float scale     = pan_speed * orbit.distance;
        orbit.target = Vector3Add(orbit.target, Vector3Scale(right, -mouse_delta.x * scale));
        orbit.target = Vector3Add(orbit.target, Vector3Scale(up,     mouse_delta.y * scale));
    }
    else if (orbit_active)
    {
        // Rotating away from a Numpad-7 top-lock resumes from just under the pole (the same
        // max_pitch clamp used everywhere else) rather than exactly at it, since up=(0,1,0) is
        // only valid strictly below pitch=90°. yaw keeps whatever value it last held.
        if (orbit.top_locked) { orbit.top_locked = false; orbit.pitch = max_pitch; }
        orbit.yaw   -= mouse_delta.x * rotate_speed;
        orbit.pitch += mouse_delta.y * rotate_speed;
        orbit.pitch  = std::clamp(orbit.pitch, -max_pitch, max_pitch);
    }

    orbit.distance -= GetMouseWheelMove() * zoom_speed * orbit.distance;
    orbit.distance  = std::max(orbit.distance, min_distance);

    camera.target = orbit.target;
    if (orbit.top_locked)
    {
        camera.position = Vector3Add(orbit.target, { 0.0f, orbit.distance, 0.0f });
        camera.up       = { 0.0f, 0.0f, 1.0f };
    }
    else
    {
        const Vector3 offset = {
            orbit.distance * cosf(orbit.pitch) * cosf(orbit.yaw),
            orbit.distance * sinf(orbit.pitch),
            orbit.distance * cosf(orbit.pitch) * sinf(orbit.yaw)
        };
        camera.position = Vector3Add(orbit.target, offset);
        camera.up       = { 0.0f, 1.0f, 0.0f };
    }
    camera.projection = orbit.ortho ? CAMERA_ORTHOGRAPHIC : CAMERA_PERSPECTIVE;
    camera.fovy       = orbit.ortho
        ? 2.0f * orbit.distance * tanf(kPerspectiveFovY * DEG2RAD * 0.5f) // world-space ortho height
        : kPerspectiveFovY;                                               // perspective FOV, degrees
}

Vec3 vertex_position(const SimMesh& mesh, const PointsX& frame, Index vi)
{
    const SimMesh::Vertex& vert = mesh.vertices[vi];
    if (vert.dof >= 0)
        return Vec3(frame(vert.dof, 0), frame(vert.dof, 1), frame(vert.dof, 2));
    return mesh.pinned_rest[-(vert.dof + 1)];
}

Vector3 to_raylib(const Vec3& v)
{
    return { (float)v.x(), (float)v.y(), (float)v.z() };
}

Vec3 from_raylib(const Vector3& v)
{
    return Vec3((Real)v.x, (Real)v.y, (Real)v.z);
}

// Per-vertex Lambertian shading for a constant directional light (raylib's DrawSphereEx already
// emits real per-vertex normals; this shader just lights them). Named attributes/uniforms match
// raylib's defaults (vertexNormal, matNormal, matModel) so rlgl wires them up automatically.
constexpr const char* kSphereVS = R"(
#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matNormal;
out vec3 fragNormal;
out vec4 fragColor;
void main()
{
    fragNormal = normalize((matNormal * vec4(vertexNormal, 0.0)).xyz);
    fragColor = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

// gl_FrontFacing flips the normal for back-facing triangles, so a single-layer surface (the
// subdivided cloth mesh, unlike a closed sphere) is lit correctly from either side when backface
// culling is disabled for it — folded cloth showing its underside doesn't render black.
constexpr const char* kSphereFS = R"(
#version 330
in vec3 fragNormal;
in vec4 fragColor;
uniform vec3 lightDir;
out vec4 finalColor;
void main()
{
    vec3 normal = normalize(fragNormal);
    if (!gl_FrontFacing) normal = -normal;
    float diffuse = max(dot(normal, lightDir), 0.0);
    float intensity = 0.45 + 0.55 * diffuse;
    finalColor = vec4(fragColor.rgb * intensity, fragColor.a);
}
)";

// Cloth-surface-only shading (spheres/colliders keep the plain kSphereVS/kSphereFS above): a key +
// dim fill light, so the shadow side gets its own gradient instead of sitting at one flat ambient
// constant everywhere.
constexpr const char* kSurfaceVS = R"(
#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matNormal;
out vec3 fragNormal;
out vec4 fragColor;
void main()
{
    fragNormal = normalize((matNormal * vec4(vertexNormal, 0.0)).xyz);
    fragColor  = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

constexpr const char* kSurfaceFS = R"(
#version 330
in vec3 fragNormal;
in vec4 fragColor;
uniform vec3 lightDir;      // key light direction (world space, points toward the light)
uniform vec3 fillLightDir;  // dim fill light, roughly opposite the key light
out vec4 finalColor;
void main()
{
    vec3 normal = normalize(fragNormal);
    if (!gl_FrontFacing) normal = -normal; // single-layer sheet: light both sides alike

    float keyDiffuse  = max(dot(normal, lightDir), 0.0);
    float fillDiffuse = max(dot(normal, fillLightDir), 0.0);
    float intensity = 0.16 + 0.62 * keyDiffuse + 0.22 * fillDiffuse;

    finalColor = vec4(fragColor.rgb * intensity, fragColor.a);
}
)";

// ----------------------------------------------------------------------------------------------
// Smooth-shaded cloth surface: subdivides each sim-grid quad and gives every subdivided vertex a
// normal, so the cloth renders as a continuous curved sheet instead of flat facets. The sim-grid
// particles and edges are untouched — this only affects how the surface is rendered between them.
// draw_tape_surface branches on SimMesh::wrap_i:
// - Skirt (wrap_i true, no corners): exact Catmull-Clark limit-surface evaluation via
//   bicubic_patch — see the comment above it.
// - Square cloth (wrap_i false, has real corners): bilinear/Phong-tessellation smoothing —
//   (1) average each quad's analytic face normal into its corner vertices (ordinary
//   smooth-shading), (2) bilinearly interpolate position and normal across each coarse quad,
//   reproducing the simulated corners exactly with a smooth surface in between.
// Both paths render as a non-indexed triangle soup, since raylib's `unsigned short` indices
// overflow past 65536 vertices — plausible at this app's larger cloth sizes — and duplicating
// shared-edge vertices avoids that silently wrapping around.

// Hidden switch: false = the skirt is drawn with the same interpolating bilinear surface as the square
// cloth (geometry passes exactly through every particle). true = Catmull-Clark limit surface, which is
// smoother but only approximates the particles.
constexpr bool kSkirtCatmullClark = false;

Vec3 bilerp(const Vec3& p00, const Vec3& p10, const Vec3& p11, const Vec3& p01, Real u, Real v)
{
    return (1.0 - u) * (1.0 - v) * p00 + u * (1.0 - v) * p10 + u * v * p11 + (1.0 - u) * v * p01;
}

// ----------------------------------------------------------------------------------------------
// Catmull-Clark limit-surface evaluation for the skirt's quad grid. A Catmull-Clark surface's
// limit reduces to an exact bicubic uniform B-spline patch at every regular (valence-4) vertex —
// no recursive face/edge/vertex-point refinement needed. The skirt's `i` axis wraps into a closed
// ring, so every vertex away from the top/bottom boundary rows is valence 4 and has no corners
// (unlike the square cloth, which has real valence-2 corners this scheme doesn't handle), making
// direct per-quad patch evaluation exact there. See `draw_tape_surface`'s `wrap_i` branch for how
// the 4x4 control-point neighborhood is gathered (wrapping in `i`, ghost-reflected in `j`).
void bspline_basis4(Real t, Real out[4])
{
    const Real t2 = t * t, t3 = t2 * t;
    out[0] = (-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0;
    out[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    out[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    out[3] = t3 / 6.0;
}

void bspline_basis4_deriv(Real t, Real out[4])
{
    const Real t2 = t * t;
    out[0] = (-3.0 * t2 + 6.0 * t - 3.0) / 6.0;
    out[1] = (9.0 * t2 - 12.0 * t) / 6.0;
    out[2] = (-9.0 * t2 + 6.0 * t + 3.0) / 6.0;
    out[3] = (3.0 * t2) / 6.0;
}

struct PatchSample { Vec3 pos, normal; };

// Evaluates the bicubic B-spline patch over a 4x4 control-point neighborhood `p[i][j]`
// (i = grid-i offset -1..2, j = grid-j offset -1..2), with the simulated quad face corresponding
// to p[1][1]..p[2][2] and u,v in [0,1] sweeping across it. Normal orientation (tangent_v x
// tangent_u) matches the face-normal convention used by the rest of draw_tape_surface.
PatchSample bicubic_patch(const Vec3 p[4][4], Real u, Real v)
{
    Real bu[4], bv[4], du[4], dv[4];
    bspline_basis4(u, bu);
    bspline_basis4(v, bv);
    bspline_basis4_deriv(u, du);
    bspline_basis4_deriv(v, dv);

    Vec3 pos(0, 0, 0), tangent_u(0, 0, 0), tangent_v(0, 0, 0);
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            pos       += bu[i] * bv[j] * p[i][j];
            tangent_u += du[i] * bv[j] * p[i][j];
            tangent_v += bu[i] * dv[j] * p[i][j];
        }
    }
    const Vec3 n = tangent_v.cross(tangent_u);
    return { pos, n.squaredNorm() > 1e-20 ? n.normalized() : Vec3(0.0, 1.0, 0.0) };
}

// GPU-side state for one cloth's smooth surface (reference or live). Vertex/normal CPU buffers
// double as the staging area written fresh every frame and pushed via UpdateMeshBuffer; the color
// buffer is constant per (width,height,subdiv) and only (re)filled when those change.
struct SurfaceMesh
{
    Mesh                       mesh{};
    std::vector<float>         vertex_buf;
    std::vector<float>         normal_buf;
    std::vector<unsigned char> color_buf;
    Index                      built_width  = -1;
    Index                      built_height = -1;
    int                        built_subdiv = -1;
    bool                       built_wrap_i = false;
    Index                      built_tris   = 0;     // triangle-mesh cloths: triangle count (width = height = 0)
    int                        built_color  = 0;     // ColorToInt of the baked vertex color: a theme switch rebuilds
    bool                       colors_dirty = false; // color_buf overwritten per triangle (stress view): rebuild to re-bake `color`
    bool                       uploaded     = false;
};

// sm.mesh.vertices/normals/colors point into the std::vector-owned buffers below, but UnloadMesh()
// unconditionally RL_FREE()s them assuming it owns a normal raylib mesh. Null the pointers first
// so that free is a no-op — otherwise this is a double free once the vector reallocates or dies.
void unload_surface_mesh(SurfaceMesh& sm)
{
    if (!sm.uploaded) return;
    sm.mesh.vertices = nullptr;
    sm.mesh.normals  = nullptr;
    sm.mesh.colors   = nullptr;
    UnloadMesh(sm.mesh);
    sm.mesh     = Mesh{};
    sm.uploaded = false;
}

// (Re)allocates GPU buffers for `width`x`height` at subdivision `subdiv`, only when those differ
// from what's already built. `color` is baked in once since it's constant per frame. `wrap_i` adds
// one extra ring of quads closing the seam between the last and first column (see SimMesh::wrap_i).
void ensure_surface_mesh(SurfaceMesh& sm, Index width, Index height, int subdiv, Color color, bool wrap_i, Index tri_count)
{
    if (sm.built_width == width && sm.built_height == height && sm.built_subdiv == subdiv
        && sm.built_wrap_i == wrap_i && sm.built_tris == tri_count && sm.built_color == ColorToInt(color) && !sm.colors_dirty)
        return;

    unload_surface_mesh(sm);

    const Index cells_i = wrap_i ? width : width - 1, cells_j = height - 1;
    const Index vertex_count = tri_count > 0 ? tri_count * 3 : cells_i * cells_j * (Index)subdiv * (Index)subdiv * 6;

    sm.vertex_buf.assign((size_t)vertex_count * 3, 0.0f);
    sm.normal_buf.assign((size_t)vertex_count * 3, 0.0f);
    sm.color_buf.assign((size_t)vertex_count * 4, 0);
    for (Index i = 0; i < vertex_count; ++i)
    {
        sm.color_buf[i * 4 + 0] = color.r;
        sm.color_buf[i * 4 + 1] = color.g;
        sm.color_buf[i * 4 + 2] = color.b;
        sm.color_buf[i * 4 + 3] = color.a;
    }

    sm.mesh.vertexCount   = (int)vertex_count;
    sm.mesh.triangleCount = (int)(vertex_count / 3);
    sm.mesh.vertices      = sm.vertex_buf.data();
    sm.mesh.normals       = sm.normal_buf.data();
    sm.mesh.colors        = sm.color_buf.data();
    sm.mesh.indices       = nullptr;

    UploadMesh(&sm.mesh, true); // dynamic = true: vertices/normals are rewritten every frame
    sm.uploaded = true;

    sm.built_width  = width;
    sm.built_height = height;
    sm.built_subdiv = subdiv;
    sm.built_wrap_i = wrap_i;
    sm.built_tris   = tri_count;
    sm.built_color  = ColorToInt(color);
    sm.colors_dirty = false;
}

// Green (0) -> yellow (0.5) -> red (1), the stress view's color scale. Fixed saturated colors, not the theme's
// (muted) accents, so the scale reads the same in every theme.
Color stress_color(float s)
{
    constexpr Color kGreen = { 0, 200, 60, 255 }, kYellow = { 255, 220, 0, 255 }, kRed = { 230, 20, 20, 255 };
    s = std::clamp(s, 0.0f, 1.0f);
    return s < 0.5f ? ColorLerp(kGreen, kYellow, 2.0f * s) : ColorLerp(kYellow, kRed, 2.0f * s - 1.0f);
}

// Regenerates sm.vertex_buf/normal_buf from the current frame's positions and uploads them.
// `tri_shade` (triangle meshes only, one value in [0, 1] per SimMesh::triangles entry): colored by stress_color
// instead of `color`, blended per vertex across neighbouring triangles, same smooth shading.
void draw_tape_surface(const SimMesh& mesh, const PointsX& frame, Color color, int subdiv,
                       SurfaceMesh& sm, Material& material, const std::vector<float>* tri_shade = nullptr)
{
    const Index W = mesh.width, H = mesh.height;
    const bool tri_mesh = !mesh.triangles.empty();
    if (!tri_mesh && (W < 2 || H < 2)) return; // no quads to build a surface from

    const bool wrap_i = mesh.wrap_i;
    ensure_surface_mesh(sm, W, H, subdiv, color, wrap_i, (Index)mesh.triangles.size());
    if (!tri_mesh) tri_shade = nullptr;
    if (tri_shade) sm.colors_dirty = true;

    auto grid_index = [H](Index i, Index j) { return i * H + j; };
    auto pos_at      = [&](Index i, Index j) { return vertex_position(mesh, frame, grid_index(i, j)); };
    // Neighboring column, one step around i — wraps back to 0 past the last column when wrap_i
    // (closing the seam), otherwise just i+1 (never reached when wrap_i is false: the quad loops
    // below stop one short of W in that case).
    auto next_i = [W, wrap_i](Index i) { return wrap_i ? (i + 1) % W : i + 1; };

    const Index cells_i = wrap_i ? W : W - 1;

    Index out = 0;
    const Real inv_s = 1.0 / (Real)subdiv;
    auto emit = [&](const Vec3& p, const Vec3& n)
    {
        sm.vertex_buf[out * 3 + 0] = (float)p.x();
        sm.vertex_buf[out * 3 + 1] = (float)p.y();
        sm.vertex_buf[out * 3 + 2] = (float)p.z();
        sm.normal_buf[out * 3 + 0] = (float)n.x();
        sm.normal_buf[out * 3 + 1] = (float)n.y();
        sm.normal_buf[out * 3 + 2] = (float)n.z();
        ++out;
    };

    if (tri_mesh)
    {
        // Generated triangle mesh: smooth shading from area-weighted vertex normals (the cross product's length is the
        // face area), recomputed every frame from the current positions. `subdiv` does not apply.
        // Stress view: each vertex takes the area-weighted mean of its triangles' values, so the colors blend across triangles.
        std::vector<Vec3> vert_normal(mesh.vertices.size(), Vec3::Zero());
        std::vector<Real> vert_shade(tri_shade ? mesh.vertices.size() : 0, 0.0), vert_area(vert_shade.size(), 0.0);
        for (size_t k = 0; k < mesh.triangles.size(); ++k)
        {
            const auto& t = mesh.triangles[k];
            const Vec3 p0 = vertex_position(mesh, frame, t[0]);
            const Vec3 n = (vertex_position(mesh, frame, t[1]) - p0).cross(vertex_position(mesh, frame, t[2]) - p0);
            for (Index v : t) vert_normal[v] += n;
            if (tri_shade)
                for (Index v : t) { vert_shade[v] += n.norm() * (*tri_shade)[k]; vert_area[v] += n.norm(); }
        }
        for (Vec3& n : vert_normal)
            if (n.squaredNorm() > 1e-20) n.normalize();
        for (size_t v = 0; v < vert_shade.size(); ++v)
            if (vert_area[v] > 1e-20) vert_shade[v] /= vert_area[v];
        for (size_t k = 0; k < mesh.triangles.size(); ++k)
            for (Index v : mesh.triangles[k])
            {
                if (tri_shade)
                {
                    const Color c = stress_color((float)vert_shade[v]);
                    const unsigned char rgba[4] = { c.r, c.g, c.b, color.a };
                    std::copy(rgba, rgba + 4, &sm.color_buf[out * 4]);
                }
                emit(vertex_position(mesh, frame, v), vert_normal[v]);
            }
        if (tri_shade) UpdateMeshBuffer(sm.mesh, 3, sm.color_buf.data(), (int)sm.color_buf.size(), 0);
    }
    else if (wrap_i && kSkirtCatmullClark)
    {
        // Skirt: exact Catmull-Clark limit surface (see the comment above bicubic_patch). Build
        // each quad's 4x4 control-point neighborhood — wrapping around the ring in i, and
        // ghost-reflecting past the top/bottom boundary in j (2*edge - next_in), which
        // approximates the CC boundary curve without a separate boundary-patch formula — then
        // evaluate the bicubic patch directly at each subdivided sample, position and normal both.
        auto wrap_col = [W](Index i) { return ((i % W) + W) % W; };
        auto ctrl = [&](Index i, Index j) -> Vec3
        {
            const Index ii = wrap_col(i);
            if (j < 0)     return 2.0 * pos_at(ii, 0)     - pos_at(ii, 1);
            if (j > H - 1) return 2.0 * pos_at(ii, H - 1) - pos_at(ii, H - 2);
            return pos_at(ii, j);
        };

        for (Index qi = 0; qi < cells_i; ++qi)
        {
            for (Index qj = 0; qj < H - 1; ++qj)
            {
                Vec3 patch[4][4];
                for (int di = -1; di <= 2; ++di)
                    for (int dj = -1; dj <= 2; ++dj)
                        patch[di + 1][dj + 1] = ctrl(qi + di, qj + dj);

                for (int a = 0; a < subdiv; ++a)
                {
                    for (int b = 0; b < subdiv; ++b)
                    {
                        const Real u0 = a * inv_s, u1 = (a + 1) * inv_s;
                        const Real v0 = b * inv_s, v1 = (b + 1) * inv_s;

                        const PatchSample s00 = bicubic_patch(patch, u0, v0);
                        const PatchSample s10 = bicubic_patch(patch, u1, v0);
                        const PatchSample s11 = bicubic_patch(patch, u1, v1);
                        const PatchSample s01 = bicubic_patch(patch, u0, v1);

                        // Same winding as the bilinear branch below (T1 = (s00,s11,s10),
                        // T2 = (s00,s01,s11)); bicubic_patch's normal convention already matches.
                        emit(s00.pos, s00.normal); emit(s11.pos, s11.normal); emit(s10.pos, s10.normal);
                        emit(s00.pos, s00.normal); emit(s01.pos, s01.normal); emit(s11.pos, s11.normal);
                    }
                }
            }
        }
    }
    else
    {
        // Square cloth (has real corners, which the bicubic scheme above doesn't handle), and the
        // skirt unless kSkirtCatmullClark: bilinear/Phong-tessellation smoothing — 2 passes, (1) average each quad's analytic
        // face normal into its corner vertices, (2) bilinearly interpolate position and normal
        // across each coarse quad, reproducing the simulated corners exactly.
        std::vector<Vec3> vert_normal(W * H, Vec3::Zero());
        for (Index qi = 0; qi < cells_i; ++qi)
        {
            const Index qi1 = next_i(qi);
            for (Index qj = 0; qj < H - 1; ++qj)
            {
                const Vec3 p00 = pos_at(qi, qj), p10 = pos_at(qi1, qj);
                const Vec3 p11 = pos_at(qi1, qj + 1), p01 = pos_at(qi, qj + 1);
                const Vec3 n = (p11 - p00).cross(p10 - p00).normalized();
                vert_normal[grid_index(qi, qj)]   += n;
                vert_normal[grid_index(qi1, qj)]   += n;
                vert_normal[grid_index(qi1, qj + 1)] += n;
                vert_normal[grid_index(qi, qj + 1)] += n;
            }
        }
        for (Vec3& n : vert_normal)
            if (n.squaredNorm() > 1e-20) n.normalize();

        for (Index qi = 0; qi < cells_i; ++qi)
        {
            const Index qi1 = next_i(qi);
            for (Index qj = 0; qj < H - 1; ++qj)
            {
                const Vec3 p00 = pos_at(qi, qj), p10 = pos_at(qi1, qj);
                const Vec3 p11 = pos_at(qi1, qj + 1), p01 = pos_at(qi, qj + 1);
                const Vec3 n00 = vert_normal[grid_index(qi, qj)], n10 = vert_normal[grid_index(qi1, qj)];
                const Vec3 n11 = vert_normal[grid_index(qi1, qj + 1)], n01 = vert_normal[grid_index(qi, qj + 1)];

                for (int a = 0; a < subdiv; ++a)
                {
                    for (int b = 0; b < subdiv; ++b)
                    {
                        const Real u0 = a * inv_s, u1 = (a + 1) * inv_s;
                        const Real v0 = b * inv_s, v1 = (b + 1) * inv_s;

                        const Vec3 s00 = bilerp(p00, p10, p11, p01, u0, v0);
                        const Vec3 s10 = bilerp(p00, p10, p11, p01, u1, v0);
                        const Vec3 s11 = bilerp(p00, p10, p11, p01, u1, v1);
                        const Vec3 s01 = bilerp(p00, p10, p11, p01, u0, v1);

                        auto interp_normal = [&](Real u, Real v)
                        {
                            Vec3 n = bilerp(n00, n10, n11, n01, u, v);
                            return n.squaredNorm() > 1e-20 ? n.normalized() : Vec3(0.0, 1.0, 0.0);
                        };
                        const Vec3 sn00 = interp_normal(u0, v0), sn10 = interp_normal(u1, v0);
                        const Vec3 sn11 = interp_normal(u1, v1), sn01 = interp_normal(u0, v1);

                        // T1 = (s00, s11, s10), T2 = (s00, s01, s11) — same winding as pass 1's
                        // (p11-p00) x (p10-p00) face normal, so front-facing matches the normal here.
                        emit(s00, sn00); emit(s11, sn11); emit(s10, sn10);
                        emit(s00, sn00); emit(s01, sn01); emit(s11, sn11);
                    }
                }
            }
        }
    }

    UpdateMeshBuffer(sm.mesh, 0, sm.vertex_buf.data(), (int)(sm.vertex_buf.size() * sizeof(float)), 0);
    UpdateMeshBuffer(sm.mesh, 2, sm.normal_buf.data(), (int)(sm.normal_buf.size() * sizeof(float)), 0);

    rlDisableBackfaceCulling(); // cloth is a single-layer sheet; the fragment shader flips
                                // fragNormal via gl_FrontFacing so both sides light correctly
    DrawMesh(sm.mesh, material, MatrixIdentity());
    rlEnableBackfaceCulling();
}

// How the cloth's particles and edges are drawn. Adjustable live from the playback screen's "Render"
// panel (the sliders there clamp to the kMin/kMax bounds below); the config-screen preview shares it.
struct RenderStyle
{
    float particle_radius = 0.004f;  // disc radius (world units)
    float outline_width   = 0.0f;    // black ring thickness around each particle disc
    int   sides           = 12;      // polygon sides of the disc + ring (geometry detail)
    float edge_width      = 0.0025f; // full width of the edge lines
    bool  auto_smooth     = true;    // skinned body: smooth-shade across edges flatter than smooth_angle
    float smooth_angle    = 60.0f;   // auto-smooth crease angle (degrees), like Blender's Shade Auto Smooth

    static constexpr float kMinSmoothAngle = 0.0f, kMaxSmoothAngle = 180.0f;
    static constexpr float kMinRadius  = 0.001f, kMaxRadius  = 0.04f;
    static constexpr float kMinOutline = 0.0f,   kMaxOutline = 0.01f;
    static constexpr int   kMinSides   = 3,      kMaxSides   = 32;
    static constexpr float kMinEdge    = 0.0005f, kMaxEdge   = 0.02f;
};

RenderStyle g_render_style;

// Edges and particle discs lie in the same surface as the smooth cloth sheet, so without a depth
// bias they z-fight with it (sawtooth edges, discs sliced by the sheet). Both are pulled toward the
// camera along the view ray by these multiples of the particle radius — the disc further than the
// edges so it covers the ribbon ends at each joint.
constexpr float kEdgeDepthBias = 1.0f;
constexpr float kDiscDepthBias = 1.6f;

// `colliding` maps particle dof -> in-contact this frame (empty = nothing highlighted).
// A colliding particle is drawn in `collide_color`, which keeps `color`'s alpha but swaps
// the RGB to flag it (red for target, green for guess — see the color constants below).
//
// Particles are flat, unshaded camera-facing discs (a filled n-gon plus a black ring around it,
// all in one batch, 3*sides triangles each) — visually a solid-color ball with an outline, at a
// fraction of a tessellated sphere's cost. Size/detail come from g_render_style. Must be called
// OUTSIDE the lit sphere shader (raylib's default shader just outputs the vertex color).
void draw_tape_spheres(const SimMesh& mesh, const PointsX& frame, Color color, float particle_radius,
                       const std::vector<bool>& colliding, Color collide_color, const Camera3D& camera)
{
    constexpr float kPinnedRadiusScale = 1.4f;  // slightly bigger, so pinned anchors stand out
    const int   kSides        = std::clamp(g_render_style.sides, RenderStyle::kMinSides, RenderStyle::kMaxSides);
    const float outline_width = std::max(g_render_style.outline_width, 0.0f);

    // Camera right/up axes the disc lies in.
    const Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 right   = Vector3Normalize(Vector3CrossProduct(forward, camera.up));
    const Vector3 up      = Vector3CrossProduct(right, forward);

    float ring_cos[RenderStyle::kMaxSides + 1], ring_sin[RenderStyle::kMaxSides + 1];
    for (int k = 0; k <= kSides; ++k)
    {
        ring_cos[k] = cosf(2.0f * PI * k / kSides);
        ring_sin[k] = sinf(2.0f * PI * k / kSides);
    }

    rlDisableBackfaceCulling(); // discs face the camera; don't depend on triangle winding
    rlBegin(RL_TRIANGLES);
    for (Index vi = 0; vi < (Index)mesh.vertices.size(); ++vi)
    {
        const ParticleId dof = mesh.vertices[vi].dof;
        float radius = particle_radius;
        Color c      = color;
        if (dof < 0) // pinned vertex
        {
            radius *= kPinnedRadiusScale;
            c = theme().yellow;
        }
        else if (dof < (ParticleId)colliding.size() && colliding[dof])
            c = collide_color;

        // Pull the disc toward the camera, along the view ray (so it doesn't move on screen), by
        // more than the edge ribbons are (see draw_tape_edges): it covers the ribbon ends at this
        // particle, and it can't be sliced by the smooth cloth surface that passes through it.
        const Vector3 pos    = to_raylib(vertex_position(mesh, frame, vi));
        const Vector3 center = Vector3Add(pos, Vector3Scale(Vector3Normalize(Vector3Subtract(camera.position, pos)),
                                                             kDiscDepthBias * g_render_style.particle_radius));
        const float   r_out  = radius + outline_width;

        // Point on the circle of radius `rad` at ring step k, in the camera plane.
        auto at = [&](float rad, int k)
        {
            const float x = rad * ring_cos[k], y = rad * ring_sin[k];
            return Vector3{ center.x + right.x * x + up.x * y,
                            center.y + right.y * x + up.y * y,
                            center.z + right.z * x + up.z * y };
        };

        // Filled disc (triangle fan around the center).
        rlColor4ub(c.r, c.g, c.b, c.a);
        for (int k = 0; k < kSides; ++k)
        {
            const Vector3 p0 = at(radius, k), p1 = at(radius, k + 1);
            rlVertex3f(center.x, center.y, center.z);
            rlVertex3f(p0.x, p0.y, p0.z);
            rlVertex3f(p1.x, p1.y, p1.z);
        }

        // Black outline ring (same alpha as the disc, so it fades with a transparent layer).
        rlColor4ub(theme().background.r, theme().background.g, theme().background.b, c.a);
        for (int k = 0; k < kSides; ++k)
        {
            const Vector3 i0 = at(radius, k), i1 = at(radius, k + 1);
            const Vector3 o0 = at(r_out, k),  o1 = at(r_out, k + 1);
            rlVertex3f(i0.x, i0.y, i0.z); rlVertex3f(o0.x, o0.y, o0.z); rlVertex3f(o1.x, o1.y, o1.z);
            rlVertex3f(i0.x, i0.y, i0.z); rlVertex3f(o1.x, o1.y, o1.z); rlVertex3f(i1.x, i1.y, i1.z);
        }
    }
    rlEnd();
    rlEnableBackfaceCulling();
}

// Builds a particle-dof -> in-contact bool mask from an already-fetched Contacts list (null yields
// an all-false mask). Used by the live-scene path (viewer_set_scene), where the caller already has
// the exact Contacts for the frame being shown.
std::vector<bool> mask_from_contacts(const Contacts* contacts, Index num_particles)
{
    std::vector<bool> mask(num_particles, false);
    if (contacts)
        for (const Contact& c : *contacts)
            mask[c.particle] = true;
    return mask;
}

// Same, but pulls the Contacts out of tape.contacts[tape_index] (bounds-checked). Contacts are
// detected against the frame's pre-step positions (see detect_contacts in collision/detect.h), so they line
// up exactly with tape.positions[tape_index]. The final tape frame has no corresponding contacts
// entry (contacts.size() == positions.size() - 1), so it comes back with nothing marked.
std::vector<bool> colliding_mask(const Tape& tape, int tape_index, Index num_particles)
{
    const bool in_range = tape_index >= 0 && tape_index < (int)tape.contacts.size();
    return mask_from_contacts(in_range ? &tape.contacts[tape_index] : nullptr, num_particles);
}

// Draws one axis as a thin, semi-transparent line through the origin, spanning `half_length` in
// both the positive and negative direction (rather than a short arrow pointing only one way).
static void draw_axis_line(Vector3 dir, float half_length, Color color)
{
    constexpr float       kLineRadius = 0.004f;
    constexpr unsigned char kAlpha    = 90; // faded so it doesn't compete with the actual scene

    const Color   faded = { color.r, color.g, color.b, kAlpha };
    const Vector3 neg    = { -dir.x * half_length, -dir.y * half_length, -dir.z * half_length };
    const Vector3 pos    = {  dir.x * half_length,  dir.y * half_length,  dir.z * half_length };

    DrawCylinderEx(neg, pos, kLineRadius, kLineRadius, 8, faded);
}

// Blender-style floor grid on the XZ plane (y = 0): a fine 0.1 m grid (fades out when the camera is far) and a
// 1 m grid, both fading with distance from the orbit target. The coordinate-0 lines are left to the axes.
// Lines are cut into short segments because the alpha is only interpolated between a line's two vertices.
void draw_floor_grid(const Camera3D& camera)
{
    struct Level { float step, radius; int segments; Color color; float alpha; bool skip_decade; };
    const float cam_dist = Vector3Distance(camera.position, camera.target);
    const Level levels[2] = {
        { 0.1f,  3.0f, 24, theme().border,   100.0f * Clamp(1.0f - (cam_dist - 4.0f) / 6.0f, 0.0f, 1.0f), true  },
        { 1.0f, 15.0f, 48, theme().text_dim,  90.0f,                                                       false },
    };

    rlDisableDepthMask(); // translucent lines must not hide each other or the plane colliders at y = 0
    rlBegin(RL_LINES);
    for (const Level& lv : levels)
    {
        if (lv.alpha <= 0.0f) continue;
        const int   kx = (int)lroundf(camera.target.x / lv.step), kz = (int)lroundf(camera.target.z / lv.step); // snapped: the grid does not swim
        const int   half = (int)(lv.radius / lv.step);
        const float cx = kx * lv.step, cz = kz * lv.step;
        auto vertex = [&](float x, float z)
        {
            const float t = Clamp(sqrtf((x - cx) * (x - cx) + (z - cz) * (z - cz)) / lv.radius, 0.0f, 1.0f);
            rlColor4ub(lv.color.r, lv.color.g, lv.color.b, (unsigned char)(lv.alpha * (1.0f - t) * (1.0f - t)));
            rlVertex3f(x, 0.0f, z);
        };
        for (int along_x = 0; along_x < 2; ++along_x) // 1: lines parallel to X (constant z), 0: parallel to Z
            for (int j = -half; j <= half; ++j)
            {
                const int k = (along_x ? kz : kx) + j;
                if (k == 0 || (lv.skip_decade && k % 10 == 0)) continue;
                const float c = k * lv.step, s0 = (along_x ? cx : cz) - lv.radius, ds = 2.0f * lv.radius / lv.segments;
                for (int i = 0; i < lv.segments; ++i)
                {
                    const float a = s0 + i * ds, b = a + ds;
                    if (along_x) { vertex(a, c); vertex(b, c); }
                    else         { vertex(c, a); vertex(c, b); }
                }
            }
    }
    rlEnd();
    rlEnableDepthMask();
}

void draw_axes(float half_length, const Camera3D& camera)
{
    draw_floor_grid(camera);
    draw_axis_line({ 1, 0, 0 }, half_length, theme().red);
    draw_axis_line({ 0, 1, 0 }, half_length, theme().green);
    draw_axis_line({ 0, 0, 1 }, half_length, theme().blue);
}

// ----------------------------------------------------------------------------------------------
// Translate gizmo, modelled on three.js TransformControls (clothcreate/lib/TransformControls.js):
// thin axis lines with a cone at BOTH ends, three plane squares (XY / YZ / XZ), and a translucent
// octahedron in the middle that moves the point in the plane facing the camera. Everything is
// sized in "gizmo units" (S, see gizmo_length_for) so it keeps a constant on-screen size.
// Sphere/Cylinder/Plane/Arc have one point; Capsule has two (p0, p1), each independently draggable.
// Config-screen only.
//
// A handle is a bitmask of the axes it moves (X=1, Y=2, Z=4): 1/2/4 = axis, 3/5/6 = plane
// (XY / XZ / YZ), 7 = free move in the view plane, 0 = none.
// ----------------------------------------------------------------------------------------------

constexpr Vec3  kGizmoAxisDirs[3]   = { Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1) };
constexpr int   kHandleFree         = 7;

// Geometry in gizmo units (numbers copied from TransformControls translate mode).
constexpr float kAxisHalf     = 0.5f;    // line spans -0.5..0.5
constexpr float kConeLen      = 0.1f;    // cone from 0.5 to 0.6 at each end
constexpr float kConeRadius   = 0.04f;
constexpr float kLineRadius   = 0.0075f;
constexpr float kPlaneLo      = 0.075f;  // plane square spans 0.075..0.225 along both of its axes
constexpr float kPlaneHi      = 0.225f;
constexpr float kCenterRadius = 0.1f;    // octahedron
constexpr float kPickAxisLen  = 0.6f;    // axis pick: cone of radius kPickAxisR at |s| = kPickAxisLen
constexpr float kPickAxisR    = 0.2f;
constexpr float kPickPlaneLo  = 0.05f, kPickPlaneHi = 0.25f;
constexpr float kPickCenter   = 0.12f;   // decisive, so the plane squares next to it stay reachable

// Gizmo drags snap to a 0.1-unit grid (typed text-box values stay exact, no snapping there).
constexpr Real kGizmoSnapStep = 0.1;

Real snap_to_grid(Real value, Real step)
{
    return std::round(value / step) * step;
}

bool handle_is_axis(int mask) { return (mask & (mask - 1)) == 0; }            // single bit
int  handle_axis(int mask)    { return mask == 1 ? 0 : mask == 2 ? 1 : 2; }   // index of a single-bit mask

// Closest-point-between-two-lines: the axis line P(s) = origin + s*axis_dir (axis_dir unit-length)
// against the mouse ray Q(t) = ray.position + t*ray.direction, treated as an infinite line for
// numerical stability. Returns the axis parameter `s` and the perpendicular distance between the
// two closest points; `valid = false` when the ray is nearly parallel to the axis (camera looking
// straight down it), where the closest point is ill-conditioned.
struct AxisPick
{
    Real s;
    Real dist;
    bool valid;
};

AxisPick closest_axis_ray(const Vec3& origin, const Vec3& axis_dir, const Ray& ray)
{
    const Vec3 ray_pos = from_raylib(ray.position);
    const Vec3 ray_dir = from_raylib(ray.direction).normalized();
    const Vec3 r        = origin - ray_pos;
    const Real b         = axis_dir.dot(ray_dir);
    const Real c         = axis_dir.dot(r);
    const Real f         = ray_dir.dot(r);
    const Real denom     = 1.0 - b * b;

    if (std::abs(denom) < 1e-6) return { 0.0, 0.0, false };

    const Real s = (b * f - c) / denom;
    const Real t = (f - b * c) / denom;
    const Vec3 p_axis = origin + s * axis_dir;
    const Vec3 p_ray  = ray_pos + t * ray_dir;
    return { s, (p_axis - p_ray).norm(), true };
}

// Perpendicular distance from `point` to the mouse ray (treated as an infinite line): the pick
// test for the center handle, which has no direction to project onto, just a position.
Real dist_point_to_ray(const Vec3& point, const Ray& ray)
{
    const Vec3 ray_pos = from_raylib(ray.position);
    const Vec3 ray_dir = from_raylib(ray.direction).normalized();
    const Real t = (point - ray_pos).dot(ray_dir);
    return (ray_pos + t * ray_dir - point).norm();
}

// Ray/plane intersection, plane given by a point on it and its (unit) normal. `valid = false` when
// the ray is (near-)parallel to the plane, or the hit is behind the ray origin.
struct PlaneHit
{
    Vec3 point;
    bool valid;
};

PlaneHit ray_plane_hit(const Vec3& plane_point, const Vec3& plane_normal, const Ray& ray)
{
    const Vec3 ray_pos = from_raylib(ray.position);
    const Vec3 ray_dir = from_raylib(ray.direction).normalized();
    const Real denom    = plane_normal.dot(ray_dir);
    if (std::abs(denom) < 1e-6) return { Vec3::Zero(), false };

    const Real t = plane_normal.dot(plane_point - ray_pos) / denom;
    if (t < 0.0) return { Vec3::Zero(), false };
    return { ray_pos + t * ray_dir, true };
}

// Unit vector from `origin` toward the camera (constant for an orthographic camera).
Vec3 gizmo_eye(const Camera3D& camera, const Vec3& origin)
{
    const Vector3 from = camera.projection == CAMERA_ORTHOGRAPHIC ? camera.target : to_raylib(origin);
    return from_raylib(Vector3Normalize(Vector3Subtract(camera.position, from)));
}

// Axes pointing at the camera and planes seen edge-on are hidden (and not pickable), as in TransformControls.
bool gizmo_handle_visible(int mask, const Vec3& eye)
{
    if (mask == kHandleFree) return true;
    if (handle_is_axis(mask)) return std::abs(eye[handle_axis(mask)]) <= 0.99;
    return std::abs(eye[handle_axis(kHandleFree ^ mask)]) >= 0.2;
}

// The plane a drag moves the point in: the view plane for the free handle, the plane handle's own
// plane otherwise (an axis drag does not use a plane, it projects onto the axis line).
// The view plane is recomputed every frame from the live camera, which cannot move mid-drag
// anyway (grabbing a handle suppresses orbit for that press, see viewer_show_config_screen).
Vec3 drag_plane_normal(int mask, const Camera3D& camera)
{
    if (mask == kHandleFree) return from_raylib(Vector3Normalize(Vector3Subtract(camera.target, camera.position)));
    return kGizmoAxisDirs[handle_axis(kHandleFree ^ mask)];
}

// Picks the handle of up to `n` gizmo points (`origins`/`lengths` parallel arrays) the mouse ray
// hits first. The center handle wins inside its own radius; otherwise the smallest ray distance
// decides. `point == -1` if none picked.
struct GizmoPick
{
    int point = -1;
    int mask  = 0;
};

GizmoPick pick_gizmo_multi(const Vec3 origins[], const float lengths[], int n, const Ray& ray, const Camera3D& camera)
{
    const Vec3 ray_pos = from_raylib(ray.position);
    const Vec3 ray_dir = from_raylib(ray.direction).normalized();

    GizmoPick best;
    Real      best_t = 1e30;
    for (int p = 0; p < n; ++p)
    {
        const Vec3& o = origins[p];
        const Real  S = (Real)lengths[p];
        const Vec3  eye = gizmo_eye(camera, o);

        if (dist_point_to_ray(o, ray) < kPickCenter * S) return { p, kHandleFree };

        for (int mask = 1; mask < kHandleFree; ++mask)
        {
            if (!gizmo_handle_visible(mask, eye)) continue;

            Real t;
            if (handle_is_axis(mask))
            {
                const Vec3&    dir  = kGizmoAxisDirs[handle_axis(mask)];
                const AxisPick pick = closest_axis_ray(o, dir, ray);
                if (!pick.valid || std::abs(pick.s) > kPickAxisLen * S) continue;
                if (pick.dist > kPickAxisR * std::abs(pick.s) / kPickAxisLen) continue; // cone: thin at the origin
                t = (o + pick.s * dir - ray_pos).dot(ray_dir);
            }
            else
            {
                const int      k   = handle_axis(kHandleFree ^ mask); // the plane's normal axis
                const PlaneHit hit = ray_plane_hit(o, kGizmoAxisDirs[k], ray);
                if (!hit.valid) continue;
                const Vec3 d = (hit.point - o) / S;
                const Real a = d[(k + 1) % 3], b = d[(k + 2) % 3];
                if (a < kPickPlaneLo || a > kPickPlaneHi || b < kPickPlaneLo || b > kPickPlaneHi) continue;
                t = (hit.point - ray_pos).dot(ray_dir);
            }
            if (t < best_t) { best_t = t; best = { p, mask }; }
        }
    }
    return best;
}

// Drawn with depth testing/writing off so the handles always render fully on top of the collider
// (and everything else in the scene), like every 3D editor's gizmo: one anchored at a solid
// object's center would otherwise be occluded by that object's own geometry.
// `hover`/`drag` are handle masks (0 = none); `drag_start` is where the dragged point was when the
// drag began (the axis helper line stays there while the point moves).
void draw_translate_gizmo(const Vec3& origin, float S, int hover, int drag, const Vec3& drag_start, const Camera3D& camera)
{
    const Vec3 eye    = gizmo_eye(camera, origin);
    const int  active = drag ? drag : hover;

    // Active handle: yellow, opaque; hovering a plane or the center also lights its component axes.
    const auto color = [&](int mask, Color base, unsigned char alpha) {
        const bool lit = mask == active || (handle_is_axis(mask) && (active & mask));
        Color c = lit ? theme().yellow : base;
        c.a = lit ? 255 : alpha;
        return c;
    };
    const auto at = [&](const Vec3& local) { return to_raylib(origin + local * (Real)S); };

    rlDisableDepthTest();
    rlDisableDepthMask();
    rlDisableBackfaceCulling(); // flat squares and cones: do not depend on triangle winding

    // Infinite helper line through the point (or its drag start) for every active axis.
    for (int i = 0; i < 3; ++i)
    {
        if (!(active & (1 << i)) || std::abs(eye[i]) > 0.9) continue;
        const Vec3    c    = drag ? drag_start : origin;
        const Vector3 a    = to_raylib(c - kGizmoAxisDirs[i] * 1000.0 * S);
        const Vector3 b    = to_raylib(c + kGizmoAxisDirs[i] * 1000.0 * S);
        Color         col  = theme().axis[i];
        col.a = 128;
        DrawCylinderEx(a, b, S * kLineRadius, S * kLineRadius, 6, col);
    }

    // Plane squares, in the +/+ quadrant of their two axes, colored like their normal axis.
    for (int k = 0; k < 3; ++k)
    {
        const int mask = kHandleFree ^ (1 << k);
        if (!gizmo_handle_visible(mask, eye)) continue;
        Vec3 u = Vec3::Zero(), v = Vec3::Zero();
        u[(k + 1) % 3] = 1;
        v[(k + 2) % 3] = 1;
        const Color   col = color(mask, theme().axis[k], 127);
        const Vector3 p00 = at(u * kPlaneLo + v * kPlaneLo), p10 = at(u * kPlaneHi + v * kPlaneLo);
        const Vector3 p11 = at(u * kPlaneHi + v * kPlaneHi), p01 = at(u * kPlaneLo + v * kPlaneHi);
        DrawTriangle3D(p00, p10, p11, col);
        DrawTriangle3D(p00, p11, p01, col);
    }

    // Axes: thin line plus a cone at each end, pointing outward.
    for (int i = 0; i < 3; ++i)
    {
        const int mask = 1 << i;
        if (!gizmo_handle_visible(mask, eye)) continue;
        const Color col = color(mask, theme().axis[i], 255);
        const Vec3& d   = kGizmoAxisDirs[i];
        DrawCylinderEx(at(Vec3::Zero()), at(d * kAxisHalf), S * kLineRadius, S * kLineRadius, 6, col); // bar on the + side only, as in the reference
        DrawCylinderEx(at(d * kAxisHalf), at(d * (kAxisHalf + kConeLen)), S * kConeRadius, 0.0f, 12, col);
        DrawCylinderEx(at(-d * kAxisHalf), at(-d * (kAxisHalf + kConeLen)), S * kConeRadius, 0.0f, 12, col);
    }

    // Center octahedron: only the 4 faces turned toward the camera, so the translucent faces do not stack.
    const Color center = color(kHandleFree, theme().text, 64);
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2)
            {
                if (sx * eye.x() + sy * eye.y() + sz * eye.z() <= 0.0) continue;
                const Vector3 vx = at(Vec3(sx * kCenterRadius, 0, 0));
                const Vector3 vy = at(Vec3(0, sy * kCenterRadius, 0));
                const Vector3 vz = at(Vec3(0, 0, sz * kCenterRadius));
                if (sx * sy * sz > 0) DrawTriangle3D(vx, vy, vz, center);
                else                  DrawTriangle3D(vx, vz, vy, center);
            }

    // rlgl batches vertices and only actually issues the GL draw call at a flush; the depth
    // state in effect at *that* moment is what applies (not at rlVertex3f time). Force the flush
    // here, while depth test/write are still off, before restoring them for whatever draws next.
    rlDrawRenderBatchActive();

    rlEnableBackfaceCulling();
    rlEnableDepthMask();
    rlEnableDepthTest();
}

// Thin line through rotation_origin along the world axis the collider spins about — longer than
// the translate-gizmo handles but much thinner, so it reads as an axis indicator rather than another
// draggable handle. Colored the same as the matching gizmo axis (theme().axis) for consistency.
void draw_rotation_axis_indicator(const Vec3& origin, RotationAxis axis, float gizmo_length, Color color)
{
    if (axis == RotationAxis::None) return;

    constexpr float kHalfLengthFactor = 1.6f;   // longer (each way) than the gizmo axes
    constexpr float kRadiusFrac       = 0.008f; // thinner than the gizmo axes

    const Vec3   dir      = rotation_axis_vector(axis);
    const float  half_len = gizmo_length * kHalfLengthFactor;
    const Vector3 p0 = to_raylib(origin - dir * half_len);
    const Vector3 p1 = to_raylib(origin + dir * half_len);

    rlDisableDepthTest();
    rlDisableDepthMask();
    DrawCylinderEx(p0, p1, gizmo_length * kRadiusFrac, gizmo_length * kRadiusFrac, 10, color);
    rlDrawRenderBatchActive();
    rlEnableDepthMask();
    rlEnableDepthTest();
}

// Blender-style world-axis widget (2D overlay): +X/+Y/+Z as labelled discs joined to the center,
// -X/-Y/-Z as small dim dots, drawn far to near so the nearer ones cover the others.
void draw_view_axes_gizmo(const Camera3D& camera, Vector2 center)
{
    constexpr float kLen = 30.0f, kDisc = 9.0f, kDot = 4.5f;
    const Vector3 fwd   = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, camera.up));
    const Vector3 up    = Vector3CrossProduct(right, fwd);

    struct Item { int axis; bool pos; Vector2 p; float depth; };
    Item items[6];
    for (int i = 0; i < 6; ++i)
    {
        Vector3 d = { 0, 0, 0 };
        (&d.x)[i % 3] = i < 3 ? 1.0f : -1.0f;
        items[i] = { i % 3, i < 3, { center.x + kLen * Vector3DotProduct(d, right), center.y - kLen * Vector3DotProduct(d, up) },
                     Vector3DotProduct(d, fwd) };
    }
    std::sort(items, items + 6, [](const Item& a, const Item& b) { return a.depth > b.depth; });

    for (const Item& it : items)
    {
        const Color c = theme().axis[it.axis];
        if (!it.pos) { DrawCircleV(it.p, kDot, ColorLerp(theme().background, c, 0.4f)); continue; }
        DrawLineEx(center, it.p, 2.0f, c);
        DrawCircleV(it.p, kDisc, c);
        const char label[2] = { "XYZ"[it.axis], 0 };
        DrawText(label, (int)(it.p.x - MeasureText(label, 12) / 2), (int)(it.p.y - 6), 12, theme().background);
    }
}

// Persistent (across a single viewer_show_config_screen call) drag state for the translate gizmo.
// `point` identifies which of the collider's (up to 3, including rotation_origin) editable points
// is being dragged.
struct GizmoDragState
{
    int  point = -1;
    int  drag_mask = 0;                   // handle being dragged (0 = none)
    Real drag_t_start = 0.0;              // axis drag only
    Vec3 drag_anchor_start = Vec3::Zero();
    Vec3 drag_plane_hit_start = Vec3::Zero(); // plane / free drag only
};

// Which point(s) of the current collider shape get a gizmo, and pointers to them (so dragging can
// write straight back into `c`). Returns the count (0-3) and fills `out[0..count-1]`. When rotation
// is enabled, rotation_origin is appended as an extra draggable point after the shape's own.
int collider_gizmo_anchors(Collider& c, Vec3* out[3])
{
    int n = 0;
    switch (c.type)
    {
        case ColliderType::Sphere:   out[0] = &c.sphere_center;   n = 1; break;
        case ColliderType::Cylinder: out[0] = &c.cylinder_origin; n = 1; break;
        case ColliderType::Plane:    out[0] = &c.plane_origin;    n = 1; break;
        case ColliderType::Capsule:  out[0] = &c.capsule_p0; out[1] = &c.capsule_p1; n = 2; break;
        case ColliderType::Arc:      out[0] = &c.rigid_pose.position; n = 1; break;
        case ColliderType::None:
        case ColliderType::Mesh:
        case ColliderType::Skinned:  n = 0; break; // Mesh/Skinned are animation-driven, not draggable
    }
    if (c.rotation_axis != RotationAxis::None) out[n++] = &c.rotation_origin;
    return n;
}

// Gizmo screen-size tuning: the gizmo unit S is this fraction of the camera distance (constant
// on-screen size; the axis cone tips sit at 0.6 S), floored at kGizmoMinLength so it never
// collapses when the camera sits right on a point.
constexpr float kGizmoScreenScale = 0.25f;
constexpr float kGizmoMinLength   = 0.05f;

float gizmo_length_for(const Vec3& origin, const Camera3D& camera)
{
    const float dist = Vector3Distance(camera.position, to_raylib(origin));
    return std::max(kGizmoMinLength, dist * kGizmoScreenScale);
}

// Per-frame result of updating the collider gizmos: where to draw each editable point's handles and
// which (if any) handle is hovered. Drag state persists separately in the caller's GizmoDragState.
struct GizmoFrame
{
    int   n_points   = 0;
    Vec3  origins[3];
    float lengths[3] = { 0.0f, 0.0f, 0.0f };
    int   hover_point = -1;
    int   hover_mask  = 0;
};

// Runs one frame of the collider-gizmo interaction: computes each editable point's origin and
// on-screen-constant size, hover-picks (only when not already dragging and the mouse is over the
// 3D viewport), and processes press/drag/release — writing dragged positions straight back into
// `collider` via collider_gizmo_anchors. Returns what draw_translate_gizmo needs for this frame.
GizmoFrame update_collider_gizmos(Collider& collider, GizmoDragState& state,
                                  const Camera3D& camera, const Ray& mouse_ray, bool over_viewport)
{
    GizmoFrame frame;

    Vec3* anchor_ptrs[3] = { nullptr, nullptr, nullptr };
    frame.n_points = collider_gizmo_anchors(collider, anchor_ptrs);

    // Collider shape changed under us (now has fewer points than the one being dragged): drop drag.
    if (state.point >= frame.n_points) { state.point = -1; state.drag_mask = 0; }

    for (int p = 0; p < frame.n_points; ++p)
    {
        frame.origins[p] = *anchor_ptrs[p];
        frame.lengths[p] = gizmo_length_for(frame.origins[p], camera);
    }

    if (state.point == -1 && over_viewport && frame.n_points > 0)
    {
        const GizmoPick pick = pick_gizmo_multi(frame.origins, frame.lengths, frame.n_points, mouse_ray, camera);
        frame.hover_point = pick.point;
        frame.hover_mask  = pick.mask;
    }

    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && frame.hover_mask != 0)
    {
        state.point             = frame.hover_point;
        state.drag_mask         = frame.hover_mask;
        state.drag_anchor_start = frame.origins[frame.hover_point];
        if (handle_is_axis(state.drag_mask))
        {
            state.drag_t_start = closest_axis_ray(state.drag_anchor_start,
                                                    kGizmoAxisDirs[handle_axis(state.drag_mask)], mouse_ray).s;
        }
        else
        {
            const PlaneHit hit = ray_plane_hit(state.drag_anchor_start, drag_plane_normal(state.drag_mask, camera), mouse_ray);
            state.drag_plane_hit_start = hit.valid ? hit.point : state.drag_anchor_start;
        }
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT))
    {
        state.point     = -1;
        state.drag_mask = 0;
    }

    if (state.point != -1 && IsMouseButtonDown(MOUSE_BUTTON_LEFT))
    {
        Vec3 delta = Vec3::Zero();
        bool ok;
        if (handle_is_axis(state.drag_mask))
        {
            const Vec3&    axis_dir = kGizmoAxisDirs[handle_axis(state.drag_mask)];
            const AxisPick pick     = closest_axis_ray(state.drag_anchor_start, axis_dir, mouse_ray);
            ok    = pick.valid;
            delta = axis_dir * (pick.s - state.drag_t_start);
        }
        else
        {
            const PlaneHit hit = ray_plane_hit(state.drag_anchor_start, drag_plane_normal(state.drag_mask, camera), mouse_ray);
            ok    = hit.valid;
            delta = hit.point - state.drag_plane_hit_start;
        }
        if (ok)
        {
            // Only the axes the handle moves are snapped; the others keep their (possibly typed) value.
            Vec3 p = state.drag_anchor_start;
            for (int c = 0; c < 3; ++c)
                if (state.drag_mask & (1 << c)) p[c] = snap_to_grid(p[c] + delta[c], kGizmoSnapStep);
            *anchor_ptrs[state.point] = p;
        }

        // origins/lengths were captured before this update; resync the dragged point so the handles
        // drawn this frame track the mouse instead of lagging by one.
        frame.origins[state.point] = *anchor_ptrs[state.point];
        frame.lengths[state.point] = gizmo_length_for(frame.origins[state.point], camera);
    }

    return frame;
}

// Top-right "Shortcuts" panel of one-line control hints: collapsed to just its header by default, a click on the
// header (chevron down = closed, up = open) toggles it. Returns its bottom edge's y so callers can stack further
// panels directly underneath.
int draw_help_box(int screen_width, bool has_target, bool has_stress, bool has_body)
{
    static bool open = false;
    std::vector<const char*> lines = {
        "Space: play/pause",
        "L/R arrow: step frame (Shift: x10)",
        has_target ? "T / G: toggle target / guess" : "G: toggle cloth",
        "E: toggle edges",
        "P: toggle particles",
        "S: toggle smooth surface",
        "R: cycle forward residual metric (~error / rel / vmax)",
        "C: highlight colliding particles",
        "H: hide/show colliders",
        "Drag: orbit  |  Shift+drag / RMB: pan",
        "Scroll: zoom",
    };
    if (has_stress) lines.insert(lines.begin() + 9, "F: stress view (ARAP strain, green -> red)");
    if (has_body)   lines.insert(lines.end() - 2, "K: camera follows the body");
    constexpr int   kFontSize   = 16;
    constexpr int   kLineHeight = 20;
    constexpr int   kPadding    = 10;
    constexpr int   kHeaderH    = 28;
    constexpr int   kChevronW   = 12;
    const char*     kTitle      = "Shortcuts";

    const int header_w = MeasureText(kTitle, kFontSize) + 12 + kChevronW + 2 * kPadding;
    int open_w = header_w;
    for (const char* line : lines)
        open_w = std::max(open_w, MeasureText(line, kFontSize) + 2 * kPadding);

    const int box_y = 10;
    const auto box_x = [&] { return screen_width - (open ? open_w : header_w) - 10; };
    const Rectangle header = { (float)box_x(), (float)box_y, (float)(open ? open_w : header_w), (float)kHeaderH };
    const bool hovered = CheckCollisionPointRec(GetMousePosition(), header);
    if (hovered && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) open = !open;

    const int box_w = open ? open_w : header_w;
    const int box_h = kHeaderH + (open ? (int)lines.size() * kLineHeight + kPadding - 4 : 0);
    const int bx    = box_x();

    DrawRectangle(bx, box_y, box_w, box_h, theme().panel_fill);
    DrawRectangleLines(bx, box_y, box_w, box_h, hovered ? theme().blue : theme().border);
    DrawText(kTitle, bx + kPadding, box_y + (kHeaderH - kFontSize) / 2, kFontSize, theme().yellow);

    // Chevron: V pointing down when closed, ^ pointing up when open.
    const float cx = (float)(bx + box_w - kPadding - kChevronW), cy = (float)box_y + kHeaderH * 0.5f;
    const float tip = open ? -3.0f : 3.0f;
    DrawLineEx({ cx, cy - tip }, { cx + kChevronW * 0.5f, cy + tip }, 2.0f, theme().text);
    DrawLineEx({ cx + kChevronW * 0.5f, cy + tip }, { cx + kChevronW, cy - tip }, 2.0f, theme().text);

    if (open)
        for (int i = 0; i < (int)lines.size(); ++i)
            DrawText(lines[i], bx + kPadding, box_y + kHeaderH + i * kLineHeight, kFontSize, theme().text);

    return box_y + box_h;
}

// Top-right table of this experiment's FD-check results (one row per checked epsilon, largest
// first), right-aligned with the help box at `screen_y`. Draws nothing until an epsilon was checked.
void draw_fd_results_panel(int screen_width, int screen_y, const FDCheckCache& results,
                           const std::string& label, Real analytic)
{
    constexpr int kFontSize   = 16;
    constexpr int kLineHeight = 20;
    constexpr int kPadding    = 10;
    constexpr int kTitleGap   = 4;
    constexpr int kColGap     = 18;
    constexpr int kCols       = 3;
    char title[64];
    std::snprintf(title, sizeof(title), "FD Check Results (%s)", label.c_str());
    const char* kHeaders[kCols] = { "eps", "fd", "rel_err" };

    struct Row { char cols[kCols][32]; Color err_color; };
    std::vector<Row> rows;
    for (int i = 0; i < 9; ++i)
    {
        if (!results[i]) continue;
        Row row;
        std::snprintf(row.cols[0], sizeof(row.cols[0]), "%.0e", (double)kFDEpsilonValues[i]);
        std::snprintf(row.cols[1], sizeof(row.cols[1]), "% .6g", (double)results[i]->fd);
        std::snprintf(row.cols[2], sizeof(row.cols[2]), "%.3e", (double)results[i]->rel_err);
        row.err_color = results[i]->rel_err < 1e-3 ? theme().green : results[i]->rel_err < 1e-1 ? theme().orange_text : theme().red_text;
        rows.push_back(row);
    }
    if (rows.empty()) return;

    char analytic_line[64];
    std::snprintf(analytic_line, sizeof(analytic_line), "analytic = % .6g", (double)analytic);

    int col_w[kCols];
    for (int c = 0; c < kCols; ++c)
    {
        col_w[c] = MeasureText(kHeaders[c], kFontSize);
        for (const Row& row : rows) col_w[c] = std::max(col_w[c], MeasureText(row.cols[c], kFontSize));
    }
    const int table_w   = col_w[0] + col_w[1] + col_w[2] + (kCols - 1) * kColGap;
    const int content_w = std::max({ MeasureText(title, kFontSize), MeasureText(analytic_line, kFontSize), table_w });

    const int box_w = content_w + 2 * kPadding;
    const int box_h = 2 * kPadding + kTitleGap + (3 + (int)rows.size()) * kLineHeight; // title, analytic, header, rows
    const int box_x = screen_width - box_w - 10;

    DrawRectangle(box_x, screen_y, box_w, box_h, theme().panel_fill);
    DrawRectangleLines(box_x, screen_y, box_w, box_h, theme().border);

    const int x = box_x + kPadding;
    int y = screen_y + kPadding;
    DrawText(title, x, y, kFontSize, theme().yellow);
    y += kLineHeight + kTitleGap;
    DrawText(analytic_line, x, y, kFontSize, theme().text);
    y += kLineHeight;

    auto draw_row = [&](const char* const* cols, Color text_color, Color err_color)
    {
        int cx = x;
        for (int c = 0; c < kCols; ++c)
        {
            DrawText(cols[c], cx, y, kFontSize, c == kCols - 1 ? err_color : text_color);
            cx += col_w[c] + kColGap;
        }
        y += kLineHeight;
    };
    draw_row(kHeaders, theme().text_dim, theme().text_dim);
    for (const Row& row : rows)
    {
        const char* cols[kCols] = { row.cols[0], row.cols[1], row.cols[2] };
        draw_row(cols, theme().text, row.err_color);
    }
}

// Small translucent panel showing the run's result (loss, dphi/dx0, dphi/dv0, dphi/dk), static for
// the whole playback. Returns its height so callers can stack further panels directly underneath.
int draw_gradient_panel(int screen_x, int screen_y, const GradientSummary& grad)
{
    char line_loss[64], line_x[96], line_v[96], line_k[3][64], line_mu[64];
    std::snprintf(line_loss, sizeof(line_loss), "loss     =  % .6g", grad.loss);
    std::snprintf(line_x, sizeof(line_x), "dphi/dx0 = (% .6g, % .6g, % .6g)",
                  grad.dphi_dx0.x(), grad.dphi_dx0.y(), grad.dphi_dx0.z());
    std::snprintf(line_v, sizeof(line_v), "dphi/dv0 = (% .6g, % .6g, % .6g)",
                  grad.dphi_dv0.x(), grad.dphi_dv0.y(), grad.dphi_dv0.z());
    const int n_k = std::min((int)grad.dphi_dk.size(), 3); // unified: 1 line, per-type: up to 3
    for (int i = 0; i < n_k; ++i)
        std::snprintf(line_k[i], sizeof(line_k[i]), "%s = % .6g", grad.dphi_dk[i].first.c_str(), grad.dphi_dk[i].second);

    const char* kTitle = "Loss / Gradients";

    constexpr int kFontSize          = 16;
    constexpr int kTitleSize         = 16;
    constexpr int kLineHeight        = 20;
    constexpr int kPadding           = 10;
    constexpr int kTitleGap          = 4;  // extra space between the title and the first data line
    constexpr int kHighlightSize     = 24; // dphi/dk is the optimized quantity, drawn bigger + yellow
    constexpr int kHighlightLineHeight = 30;

    struct Line { const char* text; int font_size; int line_height; Color color; };
    std::vector<Line> lines = {
        { line_loss, kFontSize, kLineHeight, theme().text },
        { line_x,    kFontSize, kLineHeight, theme().text },
        { line_v,    kFontSize, kLineHeight, theme().text },
    };
    for (int i = 0; i < n_k; ++i)
        lines.push_back({ line_k[i], kHighlightSize, kHighlightLineHeight, theme().yellow });
    if (grad.dphi_dmu)
    {
        std::snprintf(line_mu, sizeof(line_mu), "dphi/dmu = % .6g", *grad.dphi_dmu);
        lines.push_back({ line_mu, kFontSize, kLineHeight, theme().text });
    }

    int max_width = MeasureText(kTitle, kTitleSize);
    int content_h = 0;
    for (const Line& l : lines)
    {
        max_width  = std::max(max_width, MeasureText(l.text, l.font_size));
        content_h += l.line_height;
    }

    const int box_w = max_width + 2 * kPadding;
    const int box_h = kLineHeight + kTitleGap + content_h + 2 * kPadding;

    DrawRectangle(screen_x, screen_y, box_w, box_h, theme().panel_fill);
    DrawRectangleLines(screen_x, screen_y, box_w, box_h, theme().border);

    int y = screen_y + kPadding;
    DrawText(kTitle, screen_x + kPadding, y, kTitleSize, theme().yellow);
    y += kLineHeight + kTitleGap;
    for (const Line& l : lines)
    {
        DrawText(l.text, screen_x + kPadding, y, l.font_size, l.color);
        y += l.line_height;
    }

    return box_h;
}

// Small readout of where the guess forward pass spent its time: one row per stage (name, bar, %),
// anchored by its bottom-right corner. Bar and percentage run green (cheapest row) to red (costliest
// row), scaled between the min and max of the rows shown.
void draw_timing_panel(int right_x, int bottom_y, const std::vector<StageShare>& shares)
{
    if (shares.empty()) return;

    constexpr int kTextSize = 12, kRowH = 15, kPadding = 8, kLabelW = 46, kBarW = 56, kPctW = 40;
    const char* kTitle = "Forward time (Guess)";

    const int box_w = std::max(kLabelW + kBarW + kPctW, MeasureText(kTitle, kTextSize)) + 2 * kPadding;
    const int box_h = (int)(shares.size() + 1) * kRowH + 2 * kPadding;
    const int x0    = right_x - box_w;
    const int y0    = bottom_y - box_h;

    double lo = shares[0].fraction, hi = shares[0].fraction;
    for (const StageShare& s : shares) { lo = std::min(lo, s.fraction); hi = std::max(hi, s.fraction); }

    DrawRectangle(x0, y0, box_w, box_h, theme().panel_fill);
    DrawRectangleLines(x0, y0, box_w, box_h, theme().border);

    int y = y0 + kPadding;
    DrawText(kTitle, x0 + kPadding, y, kTextSize, theme().yellow);
    for (const StageShare& s : shares)
    {
        y += kRowH;
        const float t     = hi > lo ? (float)((s.fraction - lo) / (hi - lo)) : 0.0f;
        const Color color = t < 0.5f ? ColorLerp(theme().green, theme().yellow, 2.0f * t)           // green -> yellow -> red
                                     : ColorLerp(theme().yellow, theme().red_text, 2.0f * t - 1.0f);
        const int   bar_x = x0 + kPadding + kLabelW;

        DrawText(s.name.c_str(), x0 + kPadding, y, kTextSize, theme().text);
        DrawRectangle(bar_x, y + 2, std::max(1, (int)(kBarW * s.fraction / hi)), kTextSize - 4, color);
        DrawText(TextFormat("%.1f%%", 100.0 * s.fraction), bar_x + kBarW + 6, y, kTextSize, color);
    }
}

// Two-column contact-count readout for the current playback frame: how many particles were
// detected colliding this step (pre-solve, against x_tilde) vs. how many are still penetrating
// after that step's iterations converged (unresolved — see Tape::unresolved_contacts). Same visual
// language as draw_gradient_panel (dark box, yellow title), with the two counts drawn oversized
// side by side so they read at a glance; unresolved turns red when nonzero to flag it.
int draw_contact_stats_panel(int screen_x, int screen_y, int contacts, int unresolved)
{
    constexpr int kTitleSize  = 16;
    constexpr int kLabelSize  = 16;
    constexpr int kNumberSize = 40;
    constexpr int kPadding    = 10;
    constexpr int kTitleGap   = 6;
    constexpr int kLabelGap   = 2;
    constexpr int kColumnGap  = 28;

    const char* kTitle      = "Contacts (Guess, this frame)";
    const char* kLabelLeft  = "Detected";
    const char* kLabelRight = "Unresolved";

    char num_left[16], num_right[16];
    std::snprintf(num_left,  sizeof(num_left),  "%d", contacts);
    std::snprintf(num_right, sizeof(num_right), "%d", unresolved);

    const int col_left_w  = std::max(MeasureText(kLabelLeft,  kLabelSize), MeasureText(num_left,  kNumberSize));
    const int col_right_w = std::max(MeasureText(kLabelRight, kLabelSize), MeasureText(num_right, kNumberSize));

    const int content_w = col_left_w + kColumnGap + col_right_w;
    const int box_w     = std::max(content_w, MeasureText(kTitle, kTitleSize)) + 2 * kPadding;
    const int box_h     = kTitleSize + kTitleGap + kLabelSize + kLabelGap + kNumberSize + 2 * kPadding;

    DrawRectangle(screen_x, screen_y, box_w, box_h, theme().panel_fill);
    DrawRectangleLines(screen_x, screen_y, box_w, box_h, theme().border);

    int y = screen_y + kPadding;
    DrawText(kTitle, screen_x + kPadding, y, kTitleSize, theme().yellow);
    y += kTitleSize + kTitleGap;

    const int left_x  = screen_x + kPadding;
    const int right_x = screen_x + kPadding + col_left_w + kColumnGap;

    DrawText(kLabelLeft,  left_x,  y, kLabelSize, theme().text);
    DrawText(kLabelRight, right_x, y, kLabelSize, theme().text);
    y += kLabelSize + kLabelGap;

    const Color unresolved_color = (unresolved > 0) ? theme().red_text : theme().text;
    DrawText(num_left,  left_x,  y, kNumberSize, theme().text);
    DrawText(num_right, right_x, y, kNumberSize, unresolved_color);

    return box_h;
}

// Mean of the worst `fraction` of `data` (at least one value) — the headline convergence number: unlike the
// plain mean it isn't diluted by easy steps (cloth at rest, no contacts).
Real tail_mean(std::vector<Real> data, Real fraction)
{
    if (data.empty()) return 0.0;
    const size_t k = std::max<size_t>(1, (size_t)std::ceil(fraction * (Real)data.size()));
    std::partial_sort(data.begin(), data.begin() + k, data.end(), std::greater<Real>());
    return std::accumulate(data.begin(), data.begin() + k, Real(0)) / (Real)k;
}

// Which StepResidual field the forward-residual graphs plot (cycled with R during playback).
enum class ResidualMetric { EstRel, Rel, VMax };
const char* residual_metric_name(ResidualMetric m)
{
    return m == ResidualMetric::EstRel ? "~error" : m == ResidualMetric::Rel ? "rel" : "vmax m/s";
}

std::vector<Real> residual_series(const std::vector<StepResidual>& steps, ResidualMetric m)
{
    std::vector<Real> out;
    out.reserve(steps.size());
    for (const StepResidual& s : steps)
        out.push_back(m == ResidualMetric::EstRel ? s.est_rel : m == ResidualMetric::Rel ? s.rel : s.vmax);
    return out;
}

// Mean contraction ratio rho over the worst 10% of steps (ranked by `rel`; steps without a defined rho
// skipped): ~0 = fast convergence, near 1 = the hard steps barely contract. NaN if none is defined.
Real tail_rho(const std::vector<StepResidual>& steps)
{
    std::vector<StepResidual> worst = steps;
    const size_t k = std::max<size_t>(1, (size_t)std::ceil(0.10 * (Real)worst.size()));
    if (worst.size() < k) return std::numeric_limits<Real>::quiet_NaN();
    std::partial_sort(worst.begin(), worst.begin() + k, worst.end(),
                      [](const StepResidual& a, const StepResidual& b) { return a.rel > b.rel; });
    Real sum = 0.0;
    int  n   = 0;
    for (size_t i = 0; i < k; ++i)
        if (!std::isnan(worst[i].rho)) { sum += worst[i].rho; ++n; }
    return n > 0 ? sum / n : std::numeric_limits<Real>::quiet_NaN();
}

// Simple line-graph panel: a title with the "tail10" convergence value (mean of the worst 10% of steps,
// red if above kConvergenceTol) and, if finite, the tail contraction ratio `rho`; a plain white L-axis,
// a colored polyline through `data` (hand-rolled DrawLineEx segments, no charting library), a green
// horizontal line at kConvergenceTol, and a red vertical marker at `progress_fraction` (0..1) showing
// where the current playback frame sits.
void draw_residual_graph(Rectangle bounds, const char* title, const std::vector<Real>& data,
                          Color line_color, double progress_fraction,
                          Real rho = std::numeric_limits<Real>::quiet_NaN())
{
    constexpr int   kTitleSize   = 16;
    constexpr int   kAxisSize    = 12; // y-axis order-of-magnitude labels
    constexpr float kPadding     = 8.0f;
    constexpr float kTickGap     = 3.0f; // tick mark length, left of the axis line
    constexpr Real  kEpsFloor    = 1e-12; // residuals are norms (>= 0); floors log10(0) to a finite value
    constexpr int   kMaxTicks    = 4;     // caps label crowding in this small a panel

    DrawRectangle((int)bounds.x, (int)bounds.y, (int)bounds.width, (int)bounds.height, theme().panel_fill);
    DrawRectangleLines((int)bounds.x, (int)bounds.y, (int)bounds.width, (int)bounds.height, theme().border);
    DrawText(title, (int)(bounds.x + kPadding), (int)(bounds.y + kPadding - 2.0f), kTitleSize, theme().yellow);

    const Real  tail10 = tail_mean(data, 0.10);
    const char* tail_text = std::isnan(rho) ? TextFormat("tail10 %.1e", tail10)
                                            : TextFormat("tail10 %.1e  rho %.2f", tail10, rho);
    DrawText(tail_text, (int)(bounds.x + bounds.width - kPadding) - MeasureText(tail_text, kAxisSize),
             (int)(bounds.y + kPadding), kAxisSize, tail10 > kConvergenceTol ? theme().red_text : theme().text);

    // Residuals span several decades, so the y-axis is log10-scaled rather than linear. Reserve a
    // left margin for "1eN" labels; "1e-10" is the widest case this app's thresholds produce.
    const float y_label_w = (float)MeasureText("1e-10", kAxisSize) + kTickGap;

    const float plot_x = bounds.x + kPadding + y_label_w;
    const float plot_y = bounds.y + kPadding + (float)kTitleSize + 4.0f;
    const float plot_w = bounds.x + bounds.width - kPadding - plot_x;
    const float plot_h = bounds.y + bounds.height - kPadding - plot_y;
    if (plot_w <= 0.0f || plot_h <= 0.0f) return;

    // Axes: a plain L, like the reference sketch, plus the order-of-magnitude tick labels below.
    DrawLine((int)plot_x, (int)plot_y, (int)plot_x, (int)(plot_y + plot_h), theme().text);
    DrawLine((int)plot_x, (int)(plot_y + plot_h), (int)(plot_x + plot_w), (int)(plot_y + plot_h), theme().text);

    if (data.size() >= 2)
    {
        // log10 domain, rounded out to whole decades so tick labels land on round exponents; always
        // spans the convergence threshold so its line is on screen.
        Real lo_log = std::log10(kConvergenceTol), hi_log = lo_log;
        for (Real v : data)
        {
            const Real log_v = std::log10(std::max(v, kEpsFloor));
            lo_log = std::min(lo_log, log_v);
            hi_log = std::max(hi_log, log_v);
        }
        int lo_exp = (int)std::floor(lo_log);
        int hi_exp = (int)std::ceil(hi_log);
        if (hi_exp <= lo_exp) hi_exp = lo_exp + 1; // degenerate case: every value the same order of magnitude
        const Real exp_range = (Real)(hi_exp - lo_exp);

        auto frac_for_exp = [&](int e) { return (float)((e - lo_exp) / exp_range); };

        auto point_at = [&](size_t i) -> Vector2
        {
            const float fx = (float)i / (float)(data.size() - 1);
            const Real log_v = std::log10(std::max(data[i], kEpsFloor));
            const float fv = (float)((log_v - lo_exp) / exp_range); // 0 at lo_exp, 1 at hi_exp
            return { plot_x + fx * plot_w, plot_y + plot_h - fv * plot_h };
        };

        for (size_t i = 0; i + 1 < data.size(); ++i)
            DrawLineEx(point_at(i), point_at(i + 1), 2.0f, line_color);

        const float tol_y = plot_y + plot_h - (float)((std::log10(kConvergenceTol) - lo_exp) / exp_range) * plot_h;
        DrawLine((int)plot_x, (int)tol_y, (int)(plot_x + plot_w), (int)tol_y, Fade(theme().green, 0.8f));

        const int step = std::max(1, (int)std::ceil((double)(hi_exp - lo_exp) / kMaxTicks));
        for (int e = lo_exp; e <= hi_exp; e += step)
        {
            const float ty = plot_y + plot_h - frac_for_exp(e) * plot_h;
            char label[16];
            std::snprintf(label, sizeof(label), "1e%d", e);
            DrawLine((int)(plot_x - kTickGap), (int)ty, (int)plot_x, (int)ty, theme().text);
            DrawText(label, (int)(bounds.x + kPadding), (int)(ty - kAxisSize * 0.5f), kAxisSize, theme().text_dim);
        }
    }

    const float marker_x = plot_x + (float)std::clamp(progress_fraction, 0.0, 1.0) * plot_w;
    DrawLine((int)marker_x, (int)plot_y, (int)marker_x, (int)(plot_y + plot_h), theme().red);
}

// ----------------------------------------------------------------------------------------------
// Screen recorder: an always-on-screen Record button + filename box (bottom-right corner, drawn on
// every screen) that captures the whole window to a video.
//
// While recording, every frame is grabbed via LoadImageFromScreen() and its raw RGBA bytes are
// appended uncompressed to a flat binary file — PNG-compressing each frame (an earlier approach)
// visibly tanked the frame rate. At Stop, ffmpeg reads the raw file back as `rawvideo` and encodes
// the .mp4, then the raw file is deleted. Needs ffmpeg.exe on PATH; if missing, encoding fails but
// the raw file survives (see the WARNING below for where).
// ----------------------------------------------------------------------------------------------

namespace fs = std::filesystem;

// Injected by CMake as an absolute path so recordings land in the same place regardless of the
// executable's working directory; falls back to a relative path if built outside that target.
#ifndef RECORDINGS_DIR_DEFAULT
#define RECORDINGS_DIR_DEFAULT "../recordings"
#endif
constexpr const char* kRecordingsDir = RECORDINGS_DIR_DEFAULT;

struct Recorder
{
    bool          recording   = false;
    char          name_buf[128] = "recording";
    bool          name_edit   = false;
    int           frame_index = 0;
    double        start_time  = 0.0;
    int           width       = 0;    // capture resolution, locked in at record-start
    int           height      = 0;
    bool          warned_resize = false; // only warn once per recording if the window resizes mid-capture
    std::ofstream raw_stream;          // append-only sink for raw RGBA frames
    fs::path      raw_path;
    std::string   output_name;        // sanitized name captured at record-start
};

Recorder g_recorder;
bool g_screenshot_pending = false; // set by the SHOT button, served by capture_recording_frame

// Replaces anything that isn't alnum/-/_ with '_' so the name is always a valid filename
// component; falls back to "recording" if that leaves nothing.
std::string sanitize_recording_name(const char* raw)
{
    std::string s(raw);
    for (char& c : s)
        if (!std::isalnum((unsigned char)c) && c != '-' && c != '_') c = '_';
    while (!s.empty() && s.front() == '_') s.erase(s.begin());
    while (!s.empty() && s.back()  == '_') s.pop_back();
    return s.empty() ? "recording" : s;
}

void start_recording(Recorder& rec)
{
    rec.output_name = sanitize_recording_name(rec.name_buf);

    std::error_code ec;
    fs::create_directories(kRecordingsDir, ec);

    rec.raw_path = fs::path(kRecordingsDir) / (rec.output_name + "_raw_tmp.rgba");
    rec.raw_stream.open(rec.raw_path, std::ios::binary | std::ios::trunc);

    // Must match LoadImageFromScreen()'s actual output (the framebuffer size), not
    // GetScreenWidth/Height which differ under DPI scaling — otherwise frames look "resized" and drop.
    rec.width         = GetRenderWidth();
    rec.height        = GetRenderHeight();
    rec.frame_index   = 0;
    rec.start_time    = GetTime();
    rec.warned_resize = false;
    rec.recording     = true;
}

// Called every frame after the overlay is drawn: serves a pending screenshot and, if recording, grabs a frame.
void capture_recording_frame(Recorder& rec)
{
    if (!rec.recording && !g_screenshot_pending) return;

    // LoadImageFromScreen() calls glReadPixels directly without flushing raylib's batched 2D draw
    // queue, and this capture runs before EndDrawing()'s own flush — force one here so anything
    // drawn since (help box, panels, buttons, this overlay) is actually rasterized before readback.
    rlDrawRenderBatchActive();
    Image img = LoadImageFromScreen();

    if (g_screenshot_pending)
    {
        g_screenshot_pending = false;
        char stamp[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
        std::error_code ec;
        fs::create_directories(kRecordingsDir, ec);
        const fs::path path = fs::path(kRecordingsDir) / (std::string("screenshot_") + stamp + ".png");
        ExportImage(img, path.string().c_str());
        if (!rec.recording) { UnloadImage(img); return; }
    }

    // rawvideo has no per-frame header, so every frame must match the resolution ffmpeg is told
    // to expect — skip (rather than corrupt the whole stream) if the window was resized mid-capture.
    if (img.width != rec.width || img.height != rec.height)
    {
        if (!rec.warned_resize)
        {
            WARNING("capture_recording_frame: window resized mid-recording ("
                     << rec.width << "x" << rec.height << " -> " << img.width << "x" << img.height
                     << ") — dropping frames until it matches again");
            rec.warned_resize = true;
        }
        UnloadImage(img);
        return;
    }

    const int data_size = GetPixelDataSize(img.width, img.height, img.format);
    rec.raw_stream.write(reinterpret_cast<const char*>(img.data), data_size);
    UnloadImage(img);
    ++rec.frame_index;
}

// Picks a destination path that doesn't clobber an existing file: name.mp4, name_1.mp4, name_2.mp4, ...
fs::path unique_output_path(const std::string& stem)
{
    fs::path candidate = fs::path(kRecordingsDir) / (stem + ".mp4");
    for (int suffix = 1; fs::exists(candidate); ++suffix)
        candidate = fs::path(kRecordingsDir) / (stem + "_" + std::to_string(suffix) + ".mp4");
    return candidate;
}

void stop_recording(Recorder& rec)
{
    rec.recording = false;
    rec.raw_stream.close();

    std::error_code ec;
    if (rec.frame_index == 0) { fs::remove(rec.raw_path, ec); return; }

    // Encode at the actual observed capture rate (not SetTargetFPS's cap), so playback speed
    // matches real elapsed time even if the app dipped below 60fps while recording.
    const double elapsed = GetTime() - rec.start_time;
    const int    fps     = (elapsed > 0.0) ? std::clamp((int)std::lround(rec.frame_index / elapsed), 1, 240) : 60;

    const fs::path out_path = unique_output_path(rec.output_name);

    // LoadImageFromScreen's format (RGBA, 4 bytes/pixel) matches ffmpeg's "rgba" pix_fmt directly.
    // CRF 16/slow: source is a lossless raw capture and this is a one-time non-realtime encode, so
    // trading encode time for near-lossless quality (vs. the default CRF 23) is free.
    char cmd[2048];
    std::snprintf(cmd, sizeof(cmd),
                  "ffmpeg -y -f rawvideo -pix_fmt rgba -s %dx%d -framerate %d -i \"%s\" "
                  "-c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p \"%s\" >NUL 2>NUL",
                  rec.width, rec.height, fps, rec.raw_path.string().c_str(), out_path.string().c_str());

    const int result = std::system(cmd);

    if (result == 0)
    {
        fs::remove(rec.raw_path, ec);
    }
    else
    {
        WARNING("stop_recording: ffmpeg encode failed (is ffmpeg.exe on PATH?) — raw frames kept at "
                 << rec.raw_path.string());
    }
}

// Fixed bottom-right panel: filename box + Record/Stop button. Drawn (and interacted with) every
// frame on every screen so it's always available, regardless of what else is on screen.
void draw_recorder_overlay(int screen_width, int screen_height)
{
    constexpr float kBoxW = kRecBoxW, kBoxH = kRecBoxH, kBtnW = kRecBtnW, kShotW = kRecShotW, kPad = kRecPad;
    const Rectangle panel = recorder_panel_rect(screen_width, screen_height);
    const float x = panel.x, y = panel.y, panel_w = panel.width, panel_h = panel.height;

    DrawRectangle((int)x, (int)y, (int)panel_w, (int)panel_h, theme().panel_fill);
    DrawRectangleLines((int)x, (int)y, (int)panel_w, (int)panel_h, theme().border);

    const Rectangle box_rect = { x + kPad, y + kPad, kBoxW, kBoxH };
    const Rectangle btn_rect = { x + 2.0f * kPad + kBoxW, y + kPad, kBtnW, kBoxH };

    if (g_recorder.recording) GuiDisable(); // can't rename mid-recording
    if (GuiTextBox(box_rect, g_recorder.name_buf, (int)sizeof(g_recorder.name_buf), g_recorder.name_edit))
        g_recorder.name_edit = !g_recorder.name_edit;
    if (g_recorder.recording) GuiEnable();

    // Snapshot once: GuiButton's click handler below can flip g_recorder.recording (Stop -> false)
    // mid-function, so read it before the click rather than after to know which state to restore.
    const bool was_recording = g_recorder.recording;

    // Idle: red record button. Recording: white square, conventional "stop" iconography.
    const Color btn_color  = was_recording ? theme().text_hi : theme().red;
    const Color text_color = was_recording ? theme().background : theme().text_hi; // on the red / stop button

    const int prev_base_normal    = GuiGetStyle(BUTTON, BASE_COLOR_NORMAL);
    const int prev_base_focused   = GuiGetStyle(BUTTON, BASE_COLOR_FOCUSED);
    const int prev_base_pressed   = GuiGetStyle(BUTTON, BASE_COLOR_PRESSED);
    const int prev_border_normal  = GuiGetStyle(BUTTON, BORDER_COLOR_NORMAL);
    const int prev_border_focused = GuiGetStyle(BUTTON, BORDER_COLOR_FOCUSED);
    const int prev_border_pressed = GuiGetStyle(BUTTON, BORDER_COLOR_PRESSED);
    const int prev_text_normal    = GuiGetStyle(BUTTON, TEXT_COLOR_NORMAL);
    const int prev_text_focused   = GuiGetStyle(BUTTON, TEXT_COLOR_FOCUSED);
    const int prev_text_pressed   = GuiGetStyle(BUTTON, TEXT_COLOR_PRESSED);
    const int prev_text_size      = GuiGetStyle(DEFAULT, TEXT_SIZE);

    const Color focused_color = ColorBrightness(btn_color, was_recording ? -0.15f : 0.2f);
    const Color pressed_color = ColorBrightness(btn_color, was_recording ? -0.3f  : -0.2f);
    GuiSetStyle(BUTTON, BASE_COLOR_NORMAL,    ColorToInt(btn_color));
    GuiSetStyle(BUTTON, BASE_COLOR_FOCUSED,   ColorToInt(focused_color));
    GuiSetStyle(BUTTON, BASE_COLOR_PRESSED,   ColorToInt(pressed_color));
    GuiSetStyle(BUTTON, BORDER_COLOR_NORMAL,  ColorToInt(btn_color));
    GuiSetStyle(BUTTON, BORDER_COLOR_FOCUSED, ColorToInt(focused_color));
    GuiSetStyle(BUTTON, BORDER_COLOR_PRESSED, ColorToInt(pressed_color));
    GuiSetStyle(BUTTON, TEXT_COLOR_NORMAL,    ColorToInt(text_color));
    GuiSetStyle(BUTTON, TEXT_COLOR_FOCUSED,   ColorToInt(text_color));
    GuiSetStyle(BUTTON, TEXT_COLOR_PRESSED,   ColorToInt(text_color));
    GuiSetStyle(DEFAULT, TEXT_SIZE, 20);

    // Plain ASCII labels: raylib's default font doesn't cover the Unicode glyphs an earlier
    // version used here (rendered as "?").
    if (GuiButton(btn_rect, was_recording ? "STOP" : "REC"))
    {
        if (was_recording) stop_recording(g_recorder);
        else                start_recording(g_recorder);
    }

    GuiSetStyle(BUTTON, BASE_COLOR_NORMAL,    prev_base_normal);
    GuiSetStyle(BUTTON, BASE_COLOR_FOCUSED,   prev_base_focused);
    GuiSetStyle(BUTTON, BASE_COLOR_PRESSED,   prev_base_pressed);
    GuiSetStyle(BUTTON, BORDER_COLOR_NORMAL,  prev_border_normal);
    GuiSetStyle(BUTTON, BORDER_COLOR_FOCUSED, prev_border_focused);
    GuiSetStyle(BUTTON, BORDER_COLOR_PRESSED, prev_border_pressed);
    GuiSetStyle(BUTTON, TEXT_COLOR_NORMAL,    prev_text_normal);
    GuiSetStyle(BUTTON, TEXT_COLOR_FOCUSED,   prev_text_focused);
    GuiSetStyle(BUTTON, TEXT_COLOR_PRESSED,   prev_text_pressed);
    GuiSetStyle(DEFAULT, TEXT_SIZE, prev_text_size);

    if (GuiButton({ x + 3.0f * kPad + kBoxW + kBtnW, y + kPad, kShotW, kBoxH }, "SHOT"))
        g_screenshot_pending = true;
}

// Draws a horizontal (XZ, normal +Y) quad in model space, rotated onto an arbitrary plane normal
// via the world matrix. Rendered as a checkerboard of `square_size`-unit cells alternating between
// `color` and a darker shade (winding matches raylib's own DrawPlane, which this replaces).
void draw_plane_oriented(Vector3 center, Vector2 size, Vector3 normal, Color color, float square_size = 1.5f)
{
    normal = Vector3Normalize(normal);

    Vector3 axis;
    float   angle;
    QuaternionToAxisAngle(QuaternionFromVector3ToVector3({ 0.0f, 1.0f, 0.0f }, normal), &axis, &angle);

    const Color dark = { (unsigned char)(color.r * 3 / 4), (unsigned char)(color.g * 3 / 4),
                          (unsigned char)(color.b * 3 / 4), color.a };

    const int   cols   = std::max(1, (int)std::round(size.x / square_size));
    const int   rows   = std::max(1, (int)std::round(size.y / square_size));
    const float cell_x = size.x / cols;
    const float cell_z = size.y / rows;
    const float x0     = -0.5f * size.x;
    const float z0     = -0.5f * size.y;

    rlPushMatrix();
    rlTranslatef(center.x, center.y, center.z);
    if (angle != 0.0f) rlRotatef(angle * RAD2DEG, axis.x, axis.y, axis.z);

    rlBegin(RL_QUADS);
    rlNormal3f(0.0f, 1.0f, 0.0f);
    for (int i = 0; i < cols; ++i)
    {
        for (int j = 0; j < rows; ++j)
        {
            const Color c = ((i + j) % 2 == 0) ? color : dark;
            rlColor4ub(c.r, c.g, c.b, c.a);
            const float x1 = x0 + i * cell_x, x2 = x1 + cell_x;
            const float z1 = z0 + j * cell_z, z2 = z1 + cell_z;
            rlVertex3f(x1, 0.0f, z1);
            rlVertex3f(x1, 0.0f, z2);
            rlVertex3f(x2, 0.0f, z2);
            rlVertex3f(x2, 0.0f, z1);
        }
    }
    rlEnd();

    rlPopMatrix();
}

// Same tube+end-cap shape as DrawCylinderEx, but with correct per-vertex normals (radial on the
// tube, axis-aligned on the caps): raylib's own DrawCylinderEx/DrawCapsule never call rlNormal3f,
// so under our shaded material they'd render as one flat, unlit-looking tone (unlike DrawSphereEx,
// which already emits normals). Winding mirrors DrawCylinderEx so backface culling still agrees.
void draw_cylinder_shaded(Vector3 p0, Vector3 p1, float radius, int sides, Color color)
{
    const Vector3 direction = Vector3Subtract(p1, p0);
    const Vector3 axis      = Vector3Normalize(direction);
    const Vector3 b1        = Vector3Normalize(Vector3Perpendicular(direction));
    const Vector3 b2        = Vector3Normalize(Vector3CrossProduct(b1, direction));
    const float   step      = (2.0f * PI) / sides;

    rlBegin(RL_TRIANGLES);
    rlColor4ub(color.r, color.g, color.b, color.a);
    for (int i = 0; i < sides; ++i)
    {
        const Vector3 n1 = Vector3Add(Vector3Scale(b1, sinf(step * i)),       Vector3Scale(b2, cosf(step * i)));
        const Vector3 n2 = Vector3Add(Vector3Scale(b1, sinf(step * (i + 1))), Vector3Scale(b2, cosf(step * (i + 1))));
        const Vector3 w1 = Vector3Add(p0, Vector3Scale(n1, radius));
        const Vector3 w2 = Vector3Add(p0, Vector3Scale(n2, radius));
        const Vector3 w3 = Vector3Add(p1, Vector3Scale(n1, radius));
        const Vector3 w4 = Vector3Add(p1, Vector3Scale(n2, radius));

        // start cap fan
        rlNormal3f(-axis.x, -axis.y, -axis.z);
        rlVertex3f(p0.x, p0.y, p0.z);
        rlVertex3f(w2.x, w2.y, w2.z);
        rlVertex3f(w1.x, w1.y, w1.z);

        // side quad (two triangles), radial normal per vertex
        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w1.x, w1.y, w1.z);
        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w2.x, w2.y, w2.z);
        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w3.x, w3.y, w3.z);

        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w2.x, w2.y, w2.z);
        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w4.x, w4.y, w4.z);
        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w3.x, w3.y, w3.z);

        // end cap fan
        rlNormal3f(axis.x, axis.y, axis.z);
        rlVertex3f(p1.x, p1.y, p1.z);
        rlVertex3f(w3.x, w3.y, w3.z);
        rlVertex3f(w4.x, w4.y, w4.z);
    }
    rlEnd();
}

// Cloth edges as thick flat-colored lines: one camera-facing quad (2 triangles) per edge, all in a
// single batch. No shading, no outline. Must be called OUTSIDE the lit sphere shader (raylib's
// default shader just outputs the vertex color). `edges` = vertex pairs of `mesh` (its edges, or its seams).
void draw_tape_edges(const SimMesh& mesh, const std::vector<std::pair<Index,Index>>& edges, const PointsX& frame, Color color, Vector3 cam_pos)
{
    const float kEdgeHalfWidth = 0.5f * g_render_style.edge_width;

    rlDisableBackfaceCulling(); // ribbons always face the camera; don't depend on triangle winding
    rlBegin(RL_TRIANGLES);
    rlColor4ub(color.r, color.g, color.b, color.a);
    for (const auto& e : edges)
    {
        Vector3 a         = to_raylib(vertex_position(mesh, frame, e.first));
        Vector3 b         = to_raylib(vertex_position(mesh, frame, e.second));
        const Vector3 dir = Vector3Subtract(b, a);
        if (Vector3LengthSqr(dir) < 1e-12f)
            continue; // degenerate edge
        const Vector3 mid = Vector3Scale(Vector3Add(a, b), 0.5f);
        const Vector3 tc  = Vector3Normalize(Vector3Subtract(cam_pos, mid));

        // Depth bias toward the camera so the ribbon never z-fights with the cloth surface.
        const Vector3 bias = Vector3Scale(tc, kEdgeDepthBias * g_render_style.particle_radius);
        a = Vector3Add(a, bias);
        b = Vector3Add(b, bias);
        Vector3 side      = Vector3CrossProduct(dir, tc);
        if (Vector3LengthSqr(side) < 1e-12f)
            continue; // edge pointing straight at the camera: zero visible width
        side = Vector3Normalize(side);

        const Vector3 s  = Vector3Scale(side, kEdgeHalfWidth);
        const Vector3 al = Vector3Subtract(a, s), ar = Vector3Add(a, s);
        const Vector3 bl = Vector3Subtract(b, s), br = Vector3Add(b, s);

        rlVertex3f(al.x, al.y, al.z); rlVertex3f(br.x, br.y, br.z); rlVertex3f(bl.x, bl.y, bl.z);
        rlVertex3f(al.x, al.y, al.z); rlVertex3f(ar.x, ar.y, ar.z); rlVertex3f(br.x, br.y, br.z);
    }
    rlEnd();
    rlEnableBackfaceCulling();
}

// Same two-hemisphere-cap + cylindrical-body shape as DrawCapsule, but with correct per-vertex
// normals (see draw_cylinder_shaded above for why). Each surface point lies at `radius` along a
// unit direction vector from its cap center or the axis — that same vector is its outward normal.
void draw_capsule_shaded(Vector3 p0, Vector3 p1, float radius, int slices, int rings, Color color)
{
    const Vector3 direction = Vector3Subtract(p1, p0);
    Vector3       b0        = (Vector3LengthSqr(direction) > 1e-12f) ? Vector3Normalize(direction) : Vector3{ 0.0f, 1.0f, 0.0f };
    const Vector3 b1        = Vector3Normalize(Vector3Perpendicular(direction));
    const Vector3 b2        = Vector3Normalize(Vector3CrossProduct(b1, direction));

    const float sliceStep = (2.0f * PI) / slices;
    const float ringStep  = (PI * 0.5f) / rings;

    // Direction (== outward normal) of the hemisphere-cap vertex at ring `i` (0=equator, rings=pole),
    // slice `j`, relative to whichever end's axis (+b0/-b0, see the flip below).
    auto cap_dir = [&](const Vector3& axis, int i, int j)
    {
        const float ring_s = sinf(ringStep * i), ring_c = cosf(ringStep * i);
        const float sl_s   = sinf(sliceStep * j), sl_c  = cosf(sliceStep * j);
        return Vector3Add(Vector3Scale(axis, ring_s),
               Vector3Add(Vector3Scale(b1, sl_s * ring_c), Vector3Scale(b2, sl_c * ring_c)));
    };

    rlBegin(RL_TRIANGLES);
    rlColor4ub(color.r, color.g, color.b, color.a);

    Vector3 capCenter = p1;
    Vector3 axis      = b0;
    for (int c = 0; c < 2; ++c)
    {
        for (int i = 0; i < rings; ++i)
        {
            for (int j = 0; j < slices; ++j)
            {
                const Vector3 d1 = cap_dir(axis, i,     j), d2 = cap_dir(axis, i,     j + 1);
                const Vector3 d3 = cap_dir(axis, i + 1, j), d4 = cap_dir(axis, i + 1, j + 1);
                const Vector3 w1 = Vector3Add(capCenter, Vector3Scale(d1, radius));
                const Vector3 w2 = Vector3Add(capCenter, Vector3Scale(d2, radius));
                const Vector3 w3 = Vector3Add(capCenter, Vector3Scale(d3, radius));
                const Vector3 w4 = Vector3Add(capCenter, Vector3Scale(d4, radius));

                if (c == 0)
                {
                    rlNormal3f(d1.x, d1.y, d1.z); rlVertex3f(w1.x, w1.y, w1.z);
                    rlNormal3f(d2.x, d2.y, d2.z); rlVertex3f(w2.x, w2.y, w2.z);
                    rlNormal3f(d3.x, d3.y, d3.z); rlVertex3f(w3.x, w3.y, w3.z);

                    rlNormal3f(d2.x, d2.y, d2.z); rlVertex3f(w2.x, w2.y, w2.z);
                    rlNormal3f(d4.x, d4.y, d4.z); rlVertex3f(w4.x, w4.y, w4.z);
                    rlNormal3f(d3.x, d3.y, d3.z); rlVertex3f(w3.x, w3.y, w3.z);
                }
                else
                {
                    rlNormal3f(d1.x, d1.y, d1.z); rlVertex3f(w1.x, w1.y, w1.z);
                    rlNormal3f(d3.x, d3.y, d3.z); rlVertex3f(w3.x, w3.y, w3.z);
                    rlNormal3f(d2.x, d2.y, d2.z); rlVertex3f(w2.x, w2.y, w2.z);

                    rlNormal3f(d2.x, d2.y, d2.z); rlVertex3f(w2.x, w2.y, w2.z);
                    rlNormal3f(d3.x, d3.y, d3.z); rlVertex3f(w3.x, w3.y, w3.z);
                    rlNormal3f(d4.x, d4.y, d4.z); rlVertex3f(w4.x, w4.y, w4.z);
                }
            }
        }
        capCenter = p0;
        axis      = Vector3Scale(b0, -1.0f);
    }

    // cylindrical middle
    for (int j = 0; j < slices; ++j)
    {
        const Vector3 n1 = Vector3Add(Vector3Scale(b1, sinf(sliceStep * j)),       Vector3Scale(b2, cosf(sliceStep * j)));
        const Vector3 n2 = Vector3Add(Vector3Scale(b1, sinf(sliceStep * (j + 1))), Vector3Scale(b2, cosf(sliceStep * (j + 1))));
        const Vector3 w1 = Vector3Add(p0, Vector3Scale(n1, radius));
        const Vector3 w2 = Vector3Add(p0, Vector3Scale(n2, radius));
        const Vector3 w3 = Vector3Add(p1, Vector3Scale(n1, radius));
        const Vector3 w4 = Vector3Add(p1, Vector3Scale(n2, radius));

        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w1.x, w1.y, w1.z);
        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w2.x, w2.y, w2.z);
        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w3.x, w3.y, w3.z);

        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w2.x, w2.y, w2.z);
        rlNormal3f(n2.x, n2.y, n2.z); rlVertex3f(w4.x, w4.y, w4.z);
        rlNormal3f(n1.x, n1.y, n1.z); rlVertex3f(w3.x, w3.y, w3.z);
    }

    rlEnd();
}

// Per-corner "auto smooth" normals (Blender's Shade Auto Smooth): each corner's normal is the
// angle-weighted average of the face normals around its vertex that lie within `angle_deg` of the
// corner's own face, so edges sharper than the angle stay creased and everything flatter shades smooth.
std::vector<std::array<Vec3, 3>> auto_smooth_corner_normals(const std::vector<Vec3>& vertices,
                                                            const std::vector<std::array<int, 3>>& triangles,
                                                            const std::vector<Vec3>& face_normals, float angle_deg)
{
    const Real cos_limit = std::cos((Real)angle_deg * DEG2RAD);

    // CSR vertex -> incident (triangle, corner) lists.
    std::vector<int> start(vertices.size() + 1, 0);
    for (const auto& tri : triangles)
        for (int k = 0; k < 3; ++k) ++start[tri[k] + 1];
    for (size_t v = 0; v < vertices.size(); ++v) start[v + 1] += start[v];
    std::vector<std::pair<int, int>> incident(start.back());
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (size_t t = 0; t < triangles.size(); ++t)
        for (int k = 0; k < 3; ++k) incident[fill[triangles[t][k]]++] = { (int)t, k };

    // Interior angle of triangle t at corner k (the weight of its face normal at that vertex).
    const auto corner_angle = [&](int t, int k)
    {
        const auto& tri = triangles[t];
        const Vec3 a = (vertices[tri[(k + 1) % 3]] - vertices[tri[k]]).normalized();
        const Vec3 b = (vertices[tri[(k + 2) % 3]] - vertices[tri[k]]).normalized();
        return std::acos(std::clamp(a.dot(b), (Real)-1, (Real)1));
    };

    std::vector<std::array<Vec3, 3>> out(triangles.size());
    for (size_t t = 0; t < triangles.size(); ++t)
        for (int k = 0; k < 3; ++k)
        {
            const int v = triangles[t][k];
            Vec3 sum = Vec3::Zero();
            for (int i = start[v]; i < start[v + 1]; ++i)
            {
                const auto [u, uk] = incident[i];
                if (face_normals[u].dot(face_normals[t]) >= cos_limit)
                    sum += corner_angle(u, uk) * face_normals[u];
            }
            out[t][k] = sum.squaredNorm() > 1e-24 ? Vec3(sum.normalized()) : face_normals[t];
        }
    return out;
}

// World-space triangles, flat-shaded with one normal each (`face_normals`, one unit normal per
// triangle; when null each normal is taken from the triangle's own winding) — or, if
// `smooth_angle_deg >= 0`, auto-smoothed with per-corner normals (needs `face_normals`).
void draw_triangle_mesh(const std::vector<Vec3>& vertices, const std::vector<std::array<int, 3>>& triangles,
                        const std::vector<Vec3>* face_normals, Color color, float smooth_angle_deg = -1.0f)
{
    std::vector<std::array<Vec3, 3>> corner_normals;
    if (smooth_angle_deg >= 0.0f && face_normals)
        corner_normals = auto_smooth_corner_normals(vertices, triangles, *face_normals, smooth_angle_deg);

    rlBegin(RL_TRIANGLES);
    rlColor4ub(color.r, color.g, color.b, color.a);
    for (size_t t = 0; t < triangles.size(); ++t)
    {
        const auto& tri = triangles[t];
        const Vec3  normal = face_normals
            ? (*face_normals)[t]
            : (vertices[tri[1]] - vertices[tri[0]]).cross(vertices[tri[2]] - vertices[tri[0]]).normalized();
        if (corner_normals.empty())
        {
            const Vector3 n = to_raylib(normal);
            rlNormal3f(n.x, n.y, n.z);
        }
        for (int k = 0; k < 3; ++k)
        {
            if (!corner_normals.empty())
            {
                const Vector3 n = to_raylib(corner_normals[t][k]);
                rlNormal3f(n.x, n.y, n.z);
            }
            const Vector3 p = to_raylib(vertices[tri[k]]);
            rlVertex3f(p.x, p.y, p.z);
        }
    }
    rlEnd();
}

// Flat-shaded mesh collider: one normal per triangle; vertices and normals are posed on the CPU.
// Vertices are pulled `inset` inward along their pseudo-normals, like the shrunk sphere/capsule radius.
void draw_trimesh(const TriMesh& mesh, const RigidPose& pose, float inset, Color color)
{
    std::vector<Vec3> world(mesh.vertices.size());
    for (size_t v = 0; v < world.size(); ++v)
        world[v] = pose.position + pose.rotation * (mesh.vertices[v] - inset * mesh.vertex_pseudo_normal[v]);
    std::vector<Vec3> normals(mesh.triangles.size());
    for (size_t t = 0; t < normals.size(); ++t)
        normals[t] = pose.rotation * mesh.face_normal[t];
    draw_triangle_mesh(world, mesh.triangles, &normals, color);
}

// Collider geometry is unbounded for Cylinder (infinite radius line) and Plane (infinite
// sheet); both are drawn with a fixed finite visual extent purely for display.
void draw_collider(const CollisionWorld& world, const Collider& collider, float time, Color color)
{
    constexpr float kCylinderHalfLength = 10.0f;
    constexpr float kPlaneHalfExtent    = 25.0f;
    constexpr float kRadiusReduction    = 0.05f;

    const ColliderPose pose = collider_pose_at(collider, (Real)time);

    switch (collider.type)
    {
        case ColliderType::Sphere:
        {
            const float radius = (float)(collider.sphere_radius * (1.0 - kRadiusReduction));
            DrawSphereEx(to_raylib(pose.sphere_center), radius, 24, 24, color);
            break;
        }
        case ColliderType::Cylinder:
        {
            const Vec3 axis    = pose.cylinder_axis.normalized();
            const Vec3 p0      = pose.cylinder_origin - axis * kCylinderHalfLength;
            const Vec3 p1      = pose.cylinder_origin + axis * kCylinderHalfLength;
            const float radius = (float)(collider.cylinder_radius * (1.0 - kRadiusReduction));
            draw_cylinder_shaded(to_raylib(p0), to_raylib(p1), radius, 24, color);
            break;
        }
        case ColliderType::Plane:
        {
            draw_plane_oriented(to_raylib(pose.plane_origin), { 2.0f * kPlaneHalfExtent, 2.0f * kPlaneHalfExtent },
                                 to_raylib(pose.plane_normal), color);
            break;
        }
        case ColliderType::Capsule:
        {
            const float radius = (float)(collider.capsule_radius * (1.0 - kRadiusReduction));
            draw_capsule_shaded(to_raylib(pose.capsule_p0), to_raylib(pose.capsule_p1), radius, 24, 16, color);
            break;
        }
        case ColliderType::None:
            break; // no collider active — nothing to draw
        case ColliderType::Mesh:
            if (collider.mesh_id >= 0 && collider.mesh_id < (int)world.trimeshes.size())
            {
                // Same 5% shrink as the radii above, relative to the mesh's thinnest half-extent.
                const TriMesh& mesh  = world.trimeshes[collider.mesh_id];
                const float    inset = kRadiusReduction * 0.5f * (float)(mesh.aabb_max - mesh.aabb_min).minCoeff();
                draw_trimesh(mesh, collider.rigid_pose, inset, color);
            }
            break;
        case ColliderType::Arc:
        {
            const RigidPose& mp     = collider.rigid_pose;
            const float      radius = (float)(collider.tube_radius * (1.0 - kRadiusReduction));
            constexpr int    n      = 32; // shortcut: a chain of spheres along the centreline, enough for a tube a few cm thick
            for (int k = 0; k < n; ++k)
            {
                const Real phi = collider.arc_angle * (Real(k) / (n - 1) - 0.5);
                const Vec3 local(collider.arc_radius * std::cos(phi), 0.0, collider.arc_radius * std::sin(phi));
                DrawSphereEx(to_raylib(pose.arc_origin + mp.rotation * local), radius, 12, 12, color);
            }
            break;
        }
        case ColliderType::Skinned:
            if (collider.skinned_id >= 0 && collider.skinned_id < (int)world.skinned_states.size()
                && world.skinned_states[collider.skinned_id].bracket >= 0)
            {
                // The body as last stamped (see stamp_skinned_body), drawn at its true size (no inset).
                const SkinnedState& st = world.skinned_states[collider.skinned_id];
                draw_triangle_mesh(st.x, world.skinned_meshes[collider.skinned_id].rest.triangles, &st.normals.face_normal, color,
                                   g_render_style.auto_smooth ? g_render_style.smooth_angle : -1.0f);
            }
            break;
    }
}

// Points the orbit camera at the skinned body among `colliders` (frame-0 pose) and backs off to fit it;
// the default camera looks at the cloth region around y = -1, which would leave a body at y = 0.2..1 m
// mostly out of frame. No-op without a skinned body.
void frame_orbit_on_skinned(OrbitCamera& orbit, const CollisionWorld& world)
{
    bool              found = false;
    Vec3              lo = Vec3::Zero(), hi = Vec3::Zero();
    std::vector<Vec3> posed;
    for (const Collider& c : world.colliders)
    {
        if (c.type != ColliderType::Skinned || c.skinned_id < 0 || c.skinned_id >= (int)world.skinned_meshes.size()) continue;
        skin_vertices(world.skinned_meshes[c.skinned_id], 0, posed);
        for (const Vec3& p : posed)
        {
            lo    = found ? Vec3(lo.cwiseMin(p)) : p;
            hi    = found ? Vec3(hi.cwiseMax(p)) : p;
            found = true;
        }
    }
    if (!found) return;
    orbit.target   = to_raylib(0.5 * (lo + hi));
    orbit.distance = 1.6f * (float)(hi - lo).maxCoeff() / tanf(kPerspectiveFovY * DEG2RAD * 0.5f) * 0.5f;
}

// Colors: see viewer_theme.h. Target = theme().orange, guess = theme().guess; a colliding target particle is
// magenta (orange and red are too close in hue), a colliding guess particle is lime.
constexpr float kAxisLength          = 25.0f; // half-length of the axis lines drawn by draw_axes
constexpr int   kSurfaceSubdiv       = 1; // sub-quads per coarse cell edge for the smooth surface

// Persistent viewer state: window/shader/camera survive across every phase of a run (target sim,
// guess sim, backward pass, FD check, final playback), so the camera pose carries forward and the
// window is only opened/closed once by main().
struct ViewerState
{
    bool        open = false;
    OrbitCamera orbit;
    Camera3D    camera = { 0 };
    Shader      sphere_shader{};  // particles + colliders
    Shader      surface_shader{}; // cloth surface only — key+fill/rim/specular, see kSurfaceFS

    // Material wrapping surface_shader for DrawMesh (the smooth surface). DrawMesh binds
    // material.shader explicitly regardless of any BeginShaderMode/EndShaderMode block, so the
    // surface can be drawn outside the spheres' shader-mode scope with no state interference.
    Material    surface_material{};
    SurfaceMesh reference_surface;
    SurfaceMesh live_surface;

    const SimMesh* mesh = nullptr;
    bool           has_reference = false;
    PointsX        reference_frame;
    Contacts       reference_contacts;
    bool           has_live = false;
    PointsX        live_frame;
    Contacts       live_contacts;
    std::vector<Collider> colliders;
    const CollisionWorld* assets = nullptr; // meshes / skinned bodies the colliders index; owned by the caller of viewer_set_scene
    Real           collider_time = 0.0;
    std::string    status_text;
    std::string    status_text_right; // right-aligned to the window edge (e.g. FD-check timing)
};

ViewerState g_viewer;

// One cloth trajectory's render inputs for draw_scene_layers.
struct SceneLayer
{
    const SimMesh*    mesh  = nullptr;
    const PointsX*    frame = nullptr;
    Color             color;
    Color             collide_color;
    std::vector<bool> mask;              // dof -> in-contact; empty = nothing highlighted
    SurfaceMesh*      surface = nullptr; // non-null AND show_surface -> draw the smooth surface
    bool              show_surface   = false;
    bool              show_edges     = true;
    bool              show_particles = true;
    bool              show_pulls     = false; // arrows along SimMesh::pulls (config preview only: the pulls act in "Settle cloth")
    const std::vector<float>* tri_shade = nullptr; // stress view: per-triangle value in [0, 1] (see draw_tape_surface)
};

// Draws up to two trajectory layers plus the colliders in a fixed order for correct transparency:
// smooth surfaces first, then edges and particles (both flat, unshaded), then colliders
// (lit shader). Caller must already be inside BeginMode3D/EndMode3D; the shader is entered/exited
// internally.
void draw_scene_layers(const SceneLayer* layers, int n, const std::vector<Collider>& colliders,
                       const CollisionWorld& assets, float collider_time, int highlight_index = -1)
{
    for (int i = 0; i < n; ++i)
        if (layers[i].show_surface && layers[i].surface)
            draw_tape_surface(*layers[i].mesh, *layers[i].frame, layers[i].color, kSurfaceSubdiv,
                              *layers[i].surface, g_viewer.surface_material, layers[i].tri_shade);

    // Edges and particles are flat unlit geometry, so they're drawn with the default (unshaded) shader.
    for (int i = 0; i < n; ++i)
    {
        if (layers[i].show_edges)
            draw_tape_edges(*layers[i].mesh, layers[i].mesh->edges, *layers[i].frame, layers[i].color, g_viewer.camera.position);
        const SimMesh& m = *layers[i].mesh;
        for (int level = 1; level <= 4 && !m.seams.empty(); ++level) // sewn vertex pairs, always shown, one colour per level
        {
            std::vector<std::pair<Index, Index>> links;
            for (size_t s = 0; s < m.seams.size(); ++s)
                if ((s < m.seam_levels.size() ? m.seam_levels[s] : 1) == level) links.push_back(m.seams[s]);
            if (!links.empty()) draw_tape_edges(m, links, *layers[i].frame, theme().seam[level - 1], g_viewer.camera.position);
        }
        if (layers[i].show_pulls)
            for (const auto& [v, dir] : m.pulls) // arrow from the pulled vertex along the pull direction: shaft + cone, sized from the particle radius
            {
                const float r = g_render_style.particle_radius;
                const Vector3 d = to_raylib(dir), a = to_raylib(vertex_position(m, *layers[i].frame, v));
                const Vector3 neck = Vector3Add(a, Vector3Scale(d, 6.0f * r)), tip = Vector3Add(neck, Vector3Scale(d, 3.0f * r));
                DrawCylinderEx(a, neck, 0.3f * r, 0.3f * r, 6, theme().red);
                DrawCylinderEx(neck, tip, 1.0f * r, 0.0f, 8, theme().red);
            }
    }
    for (int i = 0; i < n; ++i)
        if (layers[i].show_particles)
            draw_tape_spheres(*layers[i].mesh, *layers[i].frame, layers[i].color, g_render_style.particle_radius,
                              layers[i].mask, layers[i].collide_color, g_viewer.camera);

    BeginShaderMode(g_viewer.sphere_shader);
    for (int i = 0; i < (int)colliders.size(); ++i)
        draw_collider(assets, colliders[i], collider_time, i == highlight_index ? theme().collider_hi : theme().collider);
    EndShaderMode();
}

void draw_live_scene()
{
    BeginMode3D(g_viewer.camera);
    draw_axes(kAxisLength, g_viewer.camera);

    if (g_viewer.mesh)
    {
        SceneLayer layers[2];
        int n = 0;
        if (g_viewer.has_reference)
            layers[n++] = { g_viewer.mesh, &g_viewer.reference_frame, theme().orange, theme().magenta,
                            mask_from_contacts(&g_viewer.reference_contacts, g_viewer.reference_frame.rows()) };
        if (g_viewer.has_live)
            layers[n++] = { g_viewer.mesh, &g_viewer.live_frame, theme().guess, theme().lime,
                            mask_from_contacts(&g_viewer.live_contacts, g_viewer.live_frame.rows()) };

        static const CollisionWorld kNoAssets; // before the first viewer_set_scene, or after the config screen forgot the world
        draw_scene_layers(layers, n, g_viewer.colliders, g_viewer.assets ? *g_viewer.assets : kNoAssets,
                          (float)g_viewer.collider_time);
    }

    EndMode3D();

    DrawText(g_viewer.status_text.c_str(), 10, 10, 20, theme().text_hi);
    if (!g_viewer.status_text_right.empty())
    {
        const char* right = g_viewer.status_text_right.c_str();
        DrawText(right, GetScreenWidth() - 10 - MeasureText(right, 20), 10, 20, theme().text_hi);
    }
    DrawFPS(10, 40);
}

// ----------------------------------------------------------------------------------------------
// Config-screen panel: a small immediate-mode row layout cursor over raygui widgets.
//
// Content height (needed by GuiScrollPanel before any row is drawn) comes from running the same
// field-drawing sequence twice per frame: once with `measuring = true` (advances `y`, skips the
// actual Gui*() calls) to get the final height, then once for real. Avoids hand-maintained row-
// count constants drifting out of sync with the field list.
// ----------------------------------------------------------------------------------------------

// Persistent text-box state for a single scalar Real field — same rationale as Vec3TextState below.
struct FloatTextState
{
    char buf[32];
    bool edit = false;

    explicit FloatTextState(Real initial, int decimals = 2) { std::snprintf(buf, sizeof(buf), "%.*f", decimals, (double)initial); }
};

// Free-typed float box with a real text cursor, centered text and fixed-format editing: left/right/
// home/end move the cursor, click places it, Delete/Backspace erase at it, Enter/Escape/click-away
// leave. GuiValueBoxFloat only appends/removes at the end, and GuiTextBox can't center its text while
// drawing the cursor correctly, so this draws and handles input itself (with raygui's TEXTBOX styling).
// The decimal point is protected: Backspace/Delete skip over it to erase the neighbouring digit instead,
// and typing '.' while one exists just hops the cursor past it. '-' toggles the sign. `*value` is only
// rewritten when the text actually changed, so clicking into a box and leaving never rounds the stored
// value to the displayed `decimals`; an unparsable/empty string reads back as 0.0. Returns true when
// editing should toggle (clicked in, or left), like the other raygui edit-mode widgets. The cursor is a
// function-local static since only one box is ever being edited at a time.
bool GuiFloatEditBox(Rectangle bounds, Real* value, char* buf, bool edit_mode, int decimals)
{
    constexpr int kCap = 32; // buf capacity, including the terminator
    static int cursor = 0;

    if (!edit_mode)
    {
        // Adaptive idle text: up to max(decimals, 5) digits, trailing zeros stripped (0.1, 0.001, 2.0).
        std::snprintf(buf, kCap, "%.*f", std::max(decimals, 5), (double)*value);
        char* end = buf + std::strlen(buf);
        while (end[-1] == '0' && end[-2] != '.') *--end = '\0';
    }

    const Font  font    = GuiGetFont();
    const float font_sz = (float)GuiGetStyle(DEFAULT, TEXT_SIZE);
    const float spacing = (float)GuiGetStyle(DEFAULT, TEXT_SPACING);
    const auto  prefix_width = [&](int n)
    {
        char tmp[kCap];
        std::memcpy(tmp, buf, n);
        tmp[n] = '\0';
        return MeasureTextEx(font, tmp, font_sz, spacing).x;
    };

    int len = (int)std::strlen(buf);
    const float text_w  = prefix_width(len);
    const float start_x = bounds.x + (bounds.width - text_w) * 0.5f;

    // Nearest character boundary to the mouse x.
    const auto boundary_at_mouse = [&]
    {
        const float mx = GetMousePosition().x;
        int best = 0;
        float best_d = 1e30f;
        for (int i = 0; i <= len; ++i)
        {
            const float d = std::fabs(mx - (start_x + prefix_width(i)));
            if (d < best_d) { best_d = d; best = i; }
        }
        return best;
    };

    const bool interactive = GuiGetState() != STATE_DISABLED && !GuiIsLocked() && !guiControlExclusiveMode;
    const bool hover       = CheckCollisionPointRec(GetMousePosition(), bounds);
    bool toggle  = false;
    bool changed = false;

    if (interactive)
    {
        if (!edit_mode)
        {
            if (hover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT))
            {
                cursor = boundary_at_mouse();
                toggle = true;
            }
        }
        else
        {
            cursor = std::clamp(cursor, 0, len);
            const auto pressed = [](int key) { return IsKeyPressed(key) || IsKeyPressedRepeat(key); };
            const auto erase_at = [&](int idx) { std::memmove(buf + idx, buf + idx + 1, len - idx); --len; changed = true; };

            for (int c = GetCharPressed(); c != 0; c = GetCharPressed())
            {
                if (c >= '0' && c <= '9')
                {
                    if (len >= kCap - 1) continue;
                    std::memmove(buf + cursor + 1, buf + cursor, len - cursor + 1);
                    buf[cursor++] = (char)c;
                    ++len;
                    changed = true;
                }
                else if (c == '.')
                {
                    if (const char* dot = std::strchr(buf, '.')) cursor = (int)(dot - buf) + 1;
                    else if (len < kCap - 1)
                    {
                        std::memmove(buf + cursor + 1, buf + cursor, len - cursor + 1);
                        buf[cursor++] = '.';
                        ++len;
                        changed = true;
                    }
                }
                else if (c == '-')
                {
                    if (buf[0] == '-') { erase_at(0); if (cursor > 0) --cursor; }
                    else if (len < kCap - 1)
                    {
                        std::memmove(buf + 1, buf, len + 1);
                        buf[0] = '-';
                        ++len;
                        ++cursor;
                        changed = true;
                    }
                }
            }

            if (pressed(KEY_LEFT))  cursor = std::max(cursor - 1, 0);
            if (pressed(KEY_RIGHT)) cursor = std::min(cursor + 1, len);
            if (IsKeyPressed(KEY_HOME)) cursor = 0;
            if (IsKeyPressed(KEY_END))  cursor = len;

            if (pressed(KEY_BACKSPACE) && cursor > 0)
            {
                int idx = cursor - 1;
                if (buf[idx] == '.') --idx; // skip the point, erase the digit before it
                if (idx >= 0 && buf[idx] != '.') { erase_at(idx); cursor = idx; }
            }
            if (pressed(KEY_DELETE) && cursor < len)
            {
                int idx = cursor;
                if (buf[idx] == '.') ++idx; // skip the point, erase the digit after it
                if (idx < len) erase_at(idx);
            }

            if (hover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) cursor = boundary_at_mouse();
            if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER) || IsKeyPressed(KEY_ESCAPE)
                || (!hover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)))
                toggle = true;
        }
    }

    if (changed) *value = (Real)std::strtod(buf, nullptr);

    // Draw with the TEXTBOX look: pressed (editing) / focused (hover) / normal / disabled.
    const int state = !interactive ? GuiGetState() : edit_mode ? STATE_PRESSED : hover ? STATE_FOCUSED : STATE_NORMAL;
    const Color fill = state == STATE_PRESSED ? GetColor(GuiGetStyle(TEXTBOX, BASE_COLOR_PRESSED))
                     : state == STATE_DISABLED ? GetColor(GuiGetStyle(TEXTBOX, BASE_COLOR_DISABLED)) : BLANK;
    GuiDrawRectangle(bounds, GuiGetStyle(TEXTBOX, BORDER_WIDTH), GetColor(GuiGetStyle(TEXTBOX, BORDER + state * 3)), fill);

    const float text_x = bounds.x + (bounds.width - prefix_width((int)std::strlen(buf))) * 0.5f;
    const float text_y = bounds.y + (bounds.height - font_sz) * 0.5f;
    DrawTextEx(font, buf, { text_x, text_y }, font_sz, spacing, GetColor(GuiGetStyle(TEXTBOX, TEXT + state * 3)));

    if (edit_mode && interactive)
    {
        const float cx = text_x + prefix_width(std::clamp(cursor, 0, (int)std::strlen(buf)));
        DrawRectangleRec({ cx, bounds.y + 3.0f, 2.0f, bounds.height - 6.0f },
                         GetColor(GuiGetStyle(TEXTBOX, BORDER_COLOR_PRESSED)));
    }
    return toggle;
}

// Persistent per-field text-box state for a Vec3 (one text buffer + edit-mode flag per
// component). GuiValueBoxFloat only mutates `textValue` while `editMode` is true, so the buffer
// must be pre-seeded from the field's actual starting value once, at construction — done here
// via the constructor argument, evaluated the first time each particular static instance (see
// call sites below) is initialized.
struct Vec3TextState
{
    char buf[3][32];
    bool edit[3] = { false, false, false };

    explicit Vec3TextState(const Vec3& initial)
    {
        std::snprintf(buf[0], sizeof(buf[0]), "%.2f", (double)initial.x());
        std::snprintf(buf[1], sizeof(buf[1]), "%.2f", (double)initial.y());
        std::snprintf(buf[2], sizeof(buf[2]), "%.2f", (double)initial.z());
    }
};

// Row of 9 (label above checkbox) FD-epsilon-order-of-magnitude toggles within `r`. Shared between
// the config screen's PanelCursor::fd_epsilon_row_field (below) and the on-demand FD-check panel
// offered during playback (see viewer_interactive_playback) — same widget, two different host
// screens, so the drawing itself is factored out here rather than duplicated.
void draw_fd_epsilon_row(Rectangle r, bool* selected)
{
    static const char* kNames[9] = { "1e-2", "1e-3", "1e-4", "1e-5", "1e-6", "1e-7", "1e-8", "1e-9", "1e-10" };
    constexpr int   kCount   = 9;
    constexpr float kBoxSize = 16.0f;
    const float colW = r.width / (float)kCount;

    const int prev_align = GuiGetStyle(LABEL, TEXT_ALIGNMENT);
    GuiSetStyle(LABEL, TEXT_ALIGNMENT, TEXT_ALIGN_CENTER);
    for (int i = 0; i < kCount; ++i)
    {
        const Rectangle label_rect = { r.x + i * colW, r.y, colW, 14.0f };
        const Rectangle box_rect   = { r.x + i * colW + (colW - kBoxSize) * 0.5f, r.y + 16.0f, kBoxSize, kBoxSize };
        GuiLabel(label_rect, kNames[i]);
        GuiCheckBox(box_rect, nullptr, &selected[i]);
    }
    GuiSetStyle(LABEL, TEXT_ALIGNMENT, prev_align);
}

// A GuiDropdownBox that's open must be drawn last (or later rows paint over its popup) and
// unclipped (or the scroll panel's scissor cuts off a tall popup). PanelCursor::dropdown_field
// skips drawing when open and fills this out instead; the caller redraws it unclipped, last.
struct PendingDropdown
{
    bool        active = false;
    Rectangle   rect{};
    std::string items;
};

// State of the config screen's "Animation" dropdown. Index 0 is "None" (cfg.world.animation_file empty);
// index i >= 1 is files[i-1]. `preview` is the selected animation, reloaded whenever the index changes.
struct AnimationUi
{
    std::vector<std::string> files;
    std::vector<std::string> pattern_files; // *.json in diffpd/patterns, rescanned when the screen opens (Pattern cloth)
    std::string              items; // ';'-joined dropdown labels: "None" + each filename without ".json"
    int                      index         = 0;
    bool                     dropdown_edit = false;
    PendingDropdown          pending;
    AnimationPreview         preview;
    int                      cloth_inside_free   = 0; // preview cloth particles inside a skinned body (see
    int                      cloth_inside_pinned = 0; // count_cloth_inside_skinned), refreshed every frame
    std::optional<SettlePhase> settle_clicked; // settle button pressed this frame (read by the screen loop)
};

struct PanelCursor
{
    Rectangle view   = { 0, 0, 0, 0 }; // visible sub-rect returned by GuiScrollPanel (screen space)
    Vector2   scroll = { 0, 0 };       // current scroll offset (raygui convention: <=0, more negative = scrolled down)
    float     y      = 0.0f;           // running content-space Y cursor
    bool      measuring = false;       // true: advance y only, draw/interact with nothing
    float     indent = 0.0f;           // rows start this far right (and are this much narrower)

    static constexpr float kRowH   = 24.0f;
    static constexpr float kGap    = 6.0f;
    static constexpr float kPadX   = 8.0f;
    static constexpr float kWidth  = 328.0f; // panel content width, excluding padding/scrollbar
    static constexpr float kLabelW = 130.0f; // label sub-column width for slider/spinner/checkbox rows

    Rectangle row(float height = kRowH)
    {
        const Rectangle r{ view.x + scroll.x + kPadX + indent, view.y + scroll.y + y, kWidth - indent, height };
        y += height + kGap;
        return r;
    }

    void section(const char* title) { const Rectangle r = row(); if (!measuring) GuiLine(r, title); }
    // A titled group inside a section: a blank gap, the title, then indented rows until end_step().
    void step(const char* title) { y += kRowH / 2; label(title); indent = 16.0f; }
    void end_step()               { indent = 0.0f; }
    void label(const char* text)    { const Rectangle r = row(); if (!measuring) GuiLabel(r, text);  }

    // A label drawn in red, for config combinations the run will refuse.
    void warning(const char* text)
    {
        const Rectangle r = row();
        if (measuring) return;
        const int prev_color = GuiGetStyle(LABEL, TEXT_COLOR_NORMAL);
        GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, ColorToInt(theme().red_text));
        GuiLabel(r, text);
        GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, prev_color);
    }

    // GuiSpinner/GuiCheckBox draw their `text` label outside the bounds rect, which got clipped by
    // the scroll panel's scissor when bounds spanned the full row width — so never pass text to
    // those controls; use a separate GuiLabel sub-column instead.
    //
    // Free-typed float box (not a slider); an unparsable/empty string reads back as 0.0. `decimals`
    // is how many digits the idle (not-editing) text shows, e.g. 5 for the damping coefficients.
    void float_box(const char* name, Real* value, char* buf, bool& edit_mode, int decimals = 2)
    {
        const Rectangle r = row();
        if (measuring) return;
        const Rectangle label_rect = { r.x, r.y, kLabelW, r.height };
        const Rectangle box_rect   = { r.x + kLabelW + kGap, r.y, r.width - kLabelW - kGap, r.height };
        GuiLabel(label_rect, name);
        value_box(box_rect, value, buf, edit_mode, decimals);
    }

    // The bare box behind float_box, drawn into an explicit rect.
    static void value_box(Rectangle box_rect, Real* value, char* buf, bool& edit_mode, int decimals = 2)
    {
        // GuiFloatEditBox resyncs `buf` to *value whenever the user isn't typing (e.g. a value dragged
        // in the 3D view), so the displayed text never goes stale.
        if (GuiFloatEditBox(box_rect, value, buf, edit_mode, decimals)) edit_mode = !edit_mode;
    }

    // Table row: a label, then two float boxes side by side (left column / right column).
    void float_box_pair(const char* name, Real* left, FloatTextState& left_state, Real* right, FloatTextState& right_state)
    {
        const Rectangle r = row();
        if (measuring) return;
        const float w = (r.width - kLabelW - 2 * kGap) / 2.0f;
        GuiLabel({ r.x, r.y, kLabelW, r.height }, name);
        value_box({ r.x + kLabelW + kGap,         r.y, w, r.height }, left,  left_state.buf,  left_state.edit);
        value_box({ r.x + kLabelW + 2 * kGap + w, r.y, w, r.height }, right, right_state.buf, right_state.edit);
    }

    // Column headers aligned over float_box_pair's two boxes.
    void column_headers(const char* left, const char* right)
    {
        const Rectangle r = row();
        if (measuring) return;
        const float w = (r.width - kLabelW - 2 * kGap) / 2.0f;
        const int prev_alignment = GuiGetStyle(LABEL, TEXT_ALIGNMENT);
        GuiSetStyle(LABEL, TEXT_ALIGNMENT, TEXT_ALIGN_CENTER);
        GuiLabel({ r.x + kLabelW + kGap,         r.y, w, r.height }, left);
        GuiLabel({ r.x + kLabelW + 2 * kGap + w, r.y, w, r.height }, right);
        GuiSetStyle(LABEL, TEXT_ALIGNMENT, prev_alignment);
    }

    // All three components of a Vec3 on a single row: one label on the left, then three boxes
    // side by side, each bordered in its axis color (matching the gizmo/axis arrow RED/GREEN/BLUE
    // convention).
    void vec3_field_inline(const char* name, Vec3* value, Vec3TextState& state)
    {
        const Rectangle r = row();
        if (measuring) return;
        const Rectangle label_rect = { r.x, r.y, kLabelW, r.height };
        GuiLabel(label_rect, name);

        constexpr float kBoxGap = 4.0f;
        const float boxes_x = r.x + kLabelW + kGap;
        const float boxes_w = r.width - kLabelW - kGap;
        const float box_w   = (boxes_w - 2.0f * kBoxGap) / 3.0f;

        const Color axis_color[3] = { theme().red, theme().green, theme().blue };
        Real* const comp[3]       = { &value->x(), &value->y(), &value->z() };

        for (int i = 0; i < 3; ++i)
        {
            const Rectangle box_rect = { boxes_x + i * (box_w + kBoxGap), r.y, box_w, r.height };

            const int prev_normal  = GuiGetStyle(TEXTBOX, BORDER_COLOR_NORMAL);
            const int prev_focused = GuiGetStyle(TEXTBOX, BORDER_COLOR_FOCUSED);
            const int prev_pressed = GuiGetStyle(TEXTBOX, BORDER_COLOR_PRESSED);
            const int c = ColorToInt(axis_color[i]);
            GuiSetStyle(TEXTBOX, BORDER_COLOR_NORMAL,  c);
            GuiSetStyle(TEXTBOX, BORDER_COLOR_FOCUSED, c);
            GuiSetStyle(TEXTBOX, BORDER_COLOR_PRESSED, c);

            value_box(box_rect, comp[i], state.buf[i], state.edit[i]);

            GuiSetStyle(TEXTBOX, BORDER_COLOR_NORMAL,  prev_normal);
            GuiSetStyle(TEXTBOX, BORDER_COLOR_FOCUSED, prev_focused);
            GuiSetStyle(TEXTBOX, BORDER_COLOR_PRESSED, prev_pressed);
        }
    }

    void int_spinner(const char* name, int* value, int lo, int hi, bool* edit_mode)
    {
        const Rectangle r = row();
        if (measuring) return;
        const Rectangle label_rect   = { r.x, r.y, kLabelW, r.height };
        const Rectangle spinner_rect = { r.x + kLabelW + kGap, r.y, r.width - kLabelW - kGap, r.height };
        GuiLabel(label_rect, name);
        if (GuiSpinner(spinner_rect, nullptr, value, lo, hi, *edit_mode)) *edit_mode = !*edit_mode;
    }

    // `enabled = false` greys the row out and ignores clicks, leaving *value untouched.
    void checkbox_field(const char* name, bool* value, bool enabled = true)
    {
        const Rectangle r = row();
        if (measuring) return;
        constexpr float kBoxSize = 18.0f;
        const Rectangle box_rect   = { r.x, r.y + (r.height - kBoxSize) * 0.5f, kBoxSize, kBoxSize };
        const Rectangle label_rect = { r.x + kBoxSize + kGap, r.y, r.width - kBoxSize - kGap, r.height };
        if (!enabled) GuiDisable();
        GuiCheckBox(box_rect, nullptr, value);
        GuiLabel(label_rect, name);
        if (!enabled) GuiEnable();
    }

    // Dropdown listing `items` (a ';'-joined label string, e.g. "sphere1;capsule1;ground1") with
    // `active` as the in/out selected index. `edit_mode` is caller-owned, toggled the same way as
    // GuiValueBoxFloat/GuiSpinner elsewhere in this file (flip it whenever the widget reports a
    // click that should open/close the popup). While open, drawing is deferred to `pending` (see
    // its comment) instead of happening here in-place.
    void dropdown_field(const char* name, const std::string& items, int& active, bool& edit_mode, PendingDropdown& pending)
    {
        label(name);
        const Rectangle r = row();
        if (measuring) return;
        if (edit_mode)
        {
            pending.active = true;
            pending.rect   = r;
            pending.items  = items;
            return;
        }
        if (GuiDropdownBox(r, items.c_str(), &active, edit_mode)) edit_mode = !edit_mode;
    }

    bool button(const char* text, bool enabled = true) // one full-width button
    {
        const Rectangle r = row();
        if (measuring) return false;
        if (!enabled) GuiDisable();
        const bool clicked = GuiButton(r, text);
        if (!enabled) GuiEnable();
        return clicked && enabled;
    }

    // Two buttons side by side on one row (used for the collider list's "+"/"-" controls).
    void button_pair(const char* left_text, const char* right_text, bool& left_clicked, bool& right_clicked)
    {
        const Rectangle r = row();
        left_clicked  = false;
        right_clicked = false;
        if (measuring) return;
        const float w = (r.width - kGap) / 2.0f;
        const Rectangle left_rect  = { r.x, r.y, w, r.height };
        const Rectangle right_rect = { r.x + w + kGap, r.y, w, r.height };
        left_clicked  = GuiButton(left_rect, left_text);
        right_clicked = GuiButton(right_rect, right_text);
    }

    // Left/right switch: thumb on the left = GTB (guess + target + backward), on the right = F
    // (forward only). A grey caption underneath spells out the current mode.
    // `locked` (NCP has no backward pass): shown greyed on forward-only, *mode left untouched.
    void run_mode_field(RunMode& mode, bool locked = false)
    {
        const Rectangle r = row();
        const Rectangle caption = row();
        if (measuring) return;
        int active = locked ? (int)RunMode::ForwardOnly : (int)mode;
        if (locked) GuiDisable();
        GuiToggleSlider(r, " ; ", &active); // raygui only draws the active item's text, so both labels are drawn below
        if (locked) GuiEnable();
        else mode = (RunMode)active;
        const RunMode shown = (RunMode)active;

        // Selected half sits on the light thumb (dark text), the other on the dark track (light text).
        const int prev_align = GuiGetStyle(LABEL, TEXT_ALIGNMENT);
        const int prev_text  = GuiGetStyle(LABEL, TEXT_COLOR_NORMAL);
        GuiSetStyle(LABEL, TEXT_ALIGNMENT, TEXT_ALIGN_CENTER);
        const char* names[2] = { "GTB", "F" };
        for (int i = 0; i < 2; ++i)
        {
            GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, ColorToInt(i == (int)shown ? theme().background : theme().text));
            GuiLabel(Rectangle{ r.x + i * r.width / 2, r.y, r.width / 2, r.height }, names[i]);
        }
        GuiSetStyle(LABEL, TEXT_ALIGNMENT, prev_align);
        GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, prev_text);

        const int prev_color = GuiGetStyle(LABEL, TEXT_COLOR_NORMAL);
        GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, ColorToInt(theme().text_dim));
        GuiLabel(caption, locked ? "Forward only (NCP has no backward pass)"
                                 : shown == RunMode::GuessTargetBackward ? "Guess + Target + Backward"
                                                                         : "Forward only (single simulation)");
        GuiSetStyle(LABEL, TEXT_COLOR_NORMAL, prev_color);
    }

    // One-off enum<->int shims — not worth a generic templated helper.
    void cloth_type_field(ClothType& type)
    {
        label("Cloth Type");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)type;
        GuiToggleGroup(r, "Square;Skirt;Pattern", &active);
        type = (ClothType)active;
    }

    void mesh_gen_field(MeshGen& gen)
    {
        label("Mesh");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)gen;
        GuiToggleGroup(r, "Quad;Tri", &active);
        gen = (MeshGen)active;
    }

    void tri_energy_field(TriEnergy& e)
    {
        label("Energy");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)e;
        GuiToggleGroup(r, "Spring + CotBend;ARAP + CotBend", &active);
        e = (TriEnergy)active;
    }

    void pin_mode_field(PinMode& mode)
    {
        label("Pin Mode");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)mode;
        GuiToggleGroup(r, "None;Corners;Row;Rail", &active);
        mode = (PinMode)active;
    }

    void hanging_mode_field(HangingMode& mode)
    {
        label("Hanging Mode");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)mode;
        GuiToggleGroup(r, "Horizontal;Vertical", &active);
        mode = (HangingMode)active;
    }

    void contact_model_field(ContactModel& model)
    {
        label("Contact Model");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)model;
        GuiToggleGroup(r, "Rel. Velocity;Gap", &active);
        model = (ContactModel)active;
    }

    void contact_recheck_mode_field(ContactRecheckMode& mode)
    {
        label("Contact Recheck");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)mode;
        GuiToggleGroup(r, "Once;Every Iter;N Times", &active);
        mode = (ContactRecheckMode)active;
    }

    void contact_method_field(ContactMethod& method)
    {
        label("Contact Method");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)method;
        GuiToggleGroup(r, "Impulse (Ly);NCP (Zeng)", &active);
        method = (ContactMethod)active;
    }

    void global_solve_field(GlobalSolve& solve)
    {
        static constexpr GlobalSolve kOrder[3] = { GlobalSolve::Full, GlobalSolve::Scalar, GlobalSolve::ScalarAvx2 }; // the saved numbers are not in this order
        label("Global Solve");
        const Rectangle r = row();
        if (measuring) return;
        int active = 0;
        for (int i = 0; i < 3; ++i) if (kOrder[i] == solve) active = i;
        GuiToggleGroup(r, "Full 3N;Scalar Nx3;Scalar AVX2", &active);
        solve = kOrder[active];
    }

    void ncp_schur_field(NcpSchur& schur)
    {
        label("NCP Schur");
        const Rectangle r = row();
        if (measuring) return;
        int active = (int)schur;
        GuiToggleGroup(r, "Dense;Mass split", &active);
        schur = (NcpSchur)active;
    }

    // Fixed choice of decades for the post-solve "unresolved contacts" penetration threshold
    // (AppConfig::unresolved_contact_threshold) — a free-typed box invites values so small that
    // ordinary solver-precision penetration reads as "unresolved", so this offers only round decades.
    void unresolved_threshold_field(Real& value)
    {
        static constexpr Real kOptions[4] = { 1e-1, 1e-2, 1e-3, 1e-4 };
        label("Unresolved Threshold");
        const Rectangle r = row();
        if (measuring) return;
        int active = 1; // falls back to the 1e-2 default if value doesn't exactly match an option
        for (int i = 0; i < 4; ++i)
            if (value == kOptions[i]) { active = i; break; }
        GuiToggleGroup(r, "1e-1;1e-2;1e-3;1e-4", &active);
        value = kOptions[active];
    }

    void collider_type_field(ColliderType& type)
    {
        label("Collider Shape");
        const Rectangle r = row();
        if (measuring) return;
        // Sphere/Capsule/Plane("Ground")/None/Arc are selectable (Cylinder exists but isn't reachable
        // here); map the toggle index to its ColliderType ordinal explicitly since they're not contiguous.
        static constexpr ColliderType kSelectable[5] = { ColliderType::Sphere, ColliderType::Capsule,
                                                           ColliderType::Plane, ColliderType::None, ColliderType::Arc };
        int active = -1; // -1: a shape the picker cannot select (Arc, Cylinder, ...) shows no button and is left alone until a button is clicked
        for (int i = 0; i < 5; ++i)
            if (kSelectable[i] == type) active = i;
        const int shown = active;
        GuiToggleGroup(r, "Sphere;Capsule;Ground;None;Arc", &active);
        if (active != shown) type = kSelectable[active];
    }

    // One checkbox per order of magnitude (1e-2 .. 1e-10), label drawn above each box. `selected`
    // must point at an array of (at least) 9 bools, indexed the same way as kFDEpsilonValues.
    void fd_epsilon_row_field(bool* selected)
    {
        label("FD Epsilon (order of magnitude)");
        const Rectangle r = row(32.0f);
        if (measuring) return;
        draw_fd_epsilon_row(r, selected);
    }
};

// Builds a ';'-joined GuiDropdownBox item list naming every collider by shape with a per-shape
// running count over list order (e.g. "sphere1;capsule1;ground1;sphere2") — matches the name a
// collider would get if added one at a time via "+".
std::string collider_dropdown_items(const std::vector<Collider>& colliders)
{
    int n_sphere = 0, n_capsule = 0, n_ground = 0, n_cylinder = 0, n_none = 0, n_mesh = 0, n_skinned = 0, n_arc = 0;
    std::string items;
    for (size_t i = 0; i < colliders.size(); ++i)
    {
        if (i > 0) items += ';';
        switch (colliders[i].type)
        {
            case ColliderType::Sphere:   items += "sphere"   + std::to_string(++n_sphere);   break;
            case ColliderType::Capsule:  items += "capsule"  + std::to_string(++n_capsule);  break;
            case ColliderType::Plane:    items += "ground"   + std::to_string(++n_ground);   break;
            case ColliderType::Cylinder: items += "cylinder" + std::to_string(++n_cylinder); break;
            case ColliderType::None:     items += "none"     + std::to_string(++n_none);     break;
            case ColliderType::Mesh:     items += "mesh"     + std::to_string(++n_mesh);     break;
            case ColliderType::Skinned:  items += "skinned"  + std::to_string(++n_skinned);  break;
            case ColliderType::Arc:      items += "arc"      + std::to_string(++n_arc);      break;
        }
    }
    return items;
}

// Draws only the fields for whichever collider shape is currently active. Each shape's
// Vec3TextState statics are seeded from Collider's defaults the first time that case actually
// runs. `force_reseed`: the selected collider (not just its shape) changed, so drop any
// in-progress edit-mode/text left over from whichever other collider last used the shared state.
void collider_shape_fields(PanelCursor& cur, Collider& c, bool force_reseed)
{
    switch (c.type)
    {
        case ColliderType::Sphere:
        {
            static Vec3TextState center_state(c.sphere_center);
            static FloatTextState radius_state(c.sphere_radius);
            if (force_reseed) { center_state.edit[0] = center_state.edit[1] = center_state.edit[2] = false; radius_state.edit = false; }
            cur.vec3_field_inline("Sphere Center", &c.sphere_center, center_state);
            cur.float_box("Sphere Radius", &c.sphere_radius, radius_state.buf, radius_state.edit);
            break;
        }
        case ColliderType::Cylinder:
        {
            static Vec3TextState origin_state(c.cylinder_origin);
            static Vec3TextState axis_state(c.cylinder_axis);
            static FloatTextState radius_state(c.cylinder_radius);
            if (force_reseed) { origin_state.edit[0] = origin_state.edit[1] = origin_state.edit[2] = false;
                                 axis_state.edit[0]   = axis_state.edit[1]   = axis_state.edit[2]   = false;
                                 radius_state.edit = false; }
            cur.vec3_field_inline("Cylinder Origin", &c.cylinder_origin, origin_state);
            cur.vec3_field_inline("Cylinder Axis", &c.cylinder_axis, axis_state);
            cur.float_box("Cylinder Radius", &c.cylinder_radius, radius_state.buf, radius_state.edit);
            break;
        }
        case ColliderType::Plane:
        {
            static Vec3TextState origin_state(c.plane_origin);
            static Vec3TextState normal_state(c.plane_normal);
            if (force_reseed) { origin_state.edit[0] = origin_state.edit[1] = origin_state.edit[2] = false;
                                 normal_state.edit[0] = normal_state.edit[1] = normal_state.edit[2] = false; }
            cur.vec3_field_inline("Plane Origin", &c.plane_origin, origin_state);
            cur.vec3_field_inline("Plane Normal", &c.plane_normal, normal_state);
            break;
        }
        case ColliderType::Capsule:
        {
            static Vec3TextState p0_state(c.capsule_p0);
            static Vec3TextState p1_state(c.capsule_p1);
            static FloatTextState radius_state(c.capsule_radius);
            if (force_reseed) { p0_state.edit[0] = p0_state.edit[1] = p0_state.edit[2] = false;
                                 p1_state.edit[0] = p1_state.edit[1] = p1_state.edit[2] = false;
                                 radius_state.edit = false; }
            cur.vec3_field_inline("Capsule P0", &c.capsule_p0, p0_state);
            cur.vec3_field_inline("Capsule P1", &c.capsule_p1, p1_state);
            cur.float_box("Capsule Radius", &c.capsule_radius, radius_state.buf, radius_state.edit);
            break;
        }
        case ColliderType::None:
            cur.label("No collider active — contact disabled");
            break;
        case ColliderType::Mesh:
            cur.label("Mesh collider (animation-driven)");
            break;
        case ColliderType::Skinned:
            cur.label("Skinned body (animation-driven)");
            break;
        case ColliderType::Arc: // a half torus by default; fixed orientation (ring parallel to the ground, opening towards -x), moves with the Velocity field
        {
            static Vec3TextState center_state(c.rigid_pose.position);
            static FloatTextState arc_r_state(c.arc_radius, 3), tube_r_state(c.tube_radius, 3), angle_state(c.arc_angle, 3);
            if (force_reseed) { center_state.edit[0] = center_state.edit[1] = center_state.edit[2] = false;
                                 arc_r_state.edit = tube_r_state.edit = angle_state.edit = false; }
            cur.vec3_field_inline("Arc Center", &c.rigid_pose.position, center_state);
            cur.float_box("Arc Radius", &c.arc_radius, arc_r_state.buf, arc_r_state.edit, 3);
            cur.float_box("Tube Radius", &c.tube_radius, tube_r_state.buf, tube_r_state.edit, 3); // keep below Arc Radius
            cur.float_box("Arc Angle (rad)", &c.arc_angle, angle_state.buf, angle_state.edit, 3); // 3.142 = half torus
            break;
        }
    }
}

// Rotation is orthogonal to which shape is active, so it's drawn once here rather than per shape.
// `enabled`/`last_axis` are static so toggling the checkbox off and back on restores the last-used
// axis (RotationAxis::None on the Collider itself is the real "disabled" state read elsewhere).
// `force_reseed`: like collider_shape_fields, the selected collider changed, so these statics
// (which have no automatic resync path) must be re-derived from this collider's actual state.
void collider_rotation_fields(PanelCursor& cur, Collider& c, bool force_reseed)
{
    static bool         enabled   = (c.rotation_axis != RotationAxis::None);
    static RotationAxis last_axis = (c.rotation_axis != RotationAxis::None) ? c.rotation_axis : RotationAxis::X;
    if (force_reseed)
    {
        enabled   = (c.rotation_axis != RotationAxis::None);
        last_axis = (c.rotation_axis != RotationAxis::None) ? c.rotation_axis : RotationAxis::X;
    }

    cur.checkbox_field("Enable Rotation", &enabled);
    // Never write back during the measuring pass: `enabled`/`last_axis` reflect whichever collider
    // was last really drawn, which may not be `c` (e.g. right after the dropdown switches to a
    // collider not yet visited this frame) — writing back unconditionally would stamp stale state onto `c`.
    if (!cur.measuring) c.rotation_axis = enabled ? last_axis : RotationAxis::None;

    if (!enabled) return;

    cur.label("Rotation Axis");
    const Rectangle r = cur.row();
    if (!cur.measuring)
    {
        // Manual re-implementation of GuiToggleGroup's layout, so each button's text can be tinted
        // to match its gizmo-arrow color — GuiToggleGroup itself has no per-item style.
        static const char* kNames[3] = { "X", "Y", "Z" };
        const float pad  = (float)GuiGetStyle(TOGGLE, GROUP_PADDING);
        const float colW = r.width / 3.0f;

        const int prev_normal  = GuiGetStyle(TOGGLE, TEXT_COLOR_NORMAL);
        const int prev_pressed = GuiGetStyle(TOGGLE, TEXT_COLOR_PRESSED);

        int active = (int)c.rotation_axis; // X=0, Y=1, Z=2 — matches RotationAxis's declaration order
        for (int i = 0; i < 3; ++i)
        {
            const Rectangle br = { r.x + i * (colW + pad), r.y, colW, r.height };
            GuiSetStyle(TOGGLE, TEXT_COLOR_NORMAL,  ColorToInt(theme().axis[i]));
            GuiSetStyle(TOGGLE, TEXT_COLOR_PRESSED, ColorToInt(theme().axis[i]));
            bool toggle = (active == i);
            GuiToggle(br, kNames[i], &toggle);
            if (toggle) active = i;
        }

        GuiSetStyle(TOGGLE, TEXT_COLOR_NORMAL,  prev_normal);
        GuiSetStyle(TOGGLE, TEXT_COLOR_PRESSED, prev_pressed);

        c.rotation_axis = (RotationAxis)active;
        last_axis       = c.rotation_axis;
    }
    // else (measuring pass): row() above already advanced the cursor by this row's height.

    static Vec3TextState  origin_state(c.rotation_origin);
    static FloatTextState omega_state(c.omega);
    if (force_reseed) { origin_state.edit[0] = origin_state.edit[1] = origin_state.edit[2] = false; omega_state.edit = false; }
    cur.vec3_field_inline("Rotation Origin",  &c.rotation_origin, origin_state);
    cur.float_box("Angular Velocity", &c.omega, omega_state.buf, omega_state.edit);
}

// Full field list for the config screen, in display order. Run identically for the measuring and
// real draw passes (see PanelCursor above). `selected_collider` is the index into cfg.world.colliders
// currently shown (mutated by the dropdown/"+"/"-" in the Collision section); `dropdown_pending`
// receives the deferred-draw request when the dropdown is open (see PendingDropdown); `animation_ui`
// is the same for the animation dropdown (its pending request, open state and selected index).
void draw_config_fields(PanelCursor& cur, AppConfig& cfg, int& selected_collider, bool& collider_dropdown_edit,
                        PendingDropdown& dropdown_pending, AnimationUi& animation_ui)
{
    static bool edit_width = false, edit_height = false, edit_fps = false,
                edit_frame_substeps = false, edit_secs = false,
                edit_n_iters = false, edit_n_iters_adjoint = false, edit_anderson_m = false,
                edit_particles_per_ring = false, edit_num_rings = false, edit_recheck_count = false,
                edit_tri_smooth_iters = false, edit_tri_seed = false;
    static Vec3TextState origin_state(cfg.cloth.origin), pattern_offset_state(cfg.cloth.pattern_offset);
    static Vec3TextState velocity_state(Vec3::Zero()); // reseeded below once a collider is selected
    static Vec3TextState gravity_state(cfg.solver.gravity);
    static FloatTextState stiffness_state(cfg.stiffness);
    static FloatTextState target_stiffness_state(cfg.target_stiffness);
    // per-type stiffness boxes, indexed stretch/shear/bend (text is resynced from cfg while not editing)
    static FloatTextState k_state[3]        = { FloatTextState(0.0), FloatTextState(0.0), FloatTextState(0.0) };
    static FloatTextState target_k_state[3] = { FloatTextState(0.0), FloatTextState(0.0), FloatTextState(0.0) };
    static FloatTextState m_tot_state(cfg.cloth.m_tot);
    static FloatTextState radius_top_state(cfg.cloth.radius_top);
    static FloatTextState radius_bottom_state(cfg.cloth.radius_bottom);
    static FloatTextState skirt_height_state(cfg.cloth.skirt_height);
    static FloatTextState tri_h_state(cfg.cloth.tri_h);
    static FloatTextState pattern_size_state(cfg.cloth.pattern_size, 3);
    static FloatTextState seam_k_state(cfg.cloth.seam_stiffness);
    static FloatTextState rail_k_state(cfg.cloth.rail_k), rail_spacer_k_state(cfg.cloth.rail_spacer_k);
    static bool edit_rail_stride = false;
    static bool edit_cpu_threads = false;
    static FloatTextState size_x_state(cfg.cloth.size_x), size_y_state(cfg.cloth.size_y);
    static FloatTextState arap_k_state(cfg.arap_stiffness), target_arap_k_state(cfg.target_arap_stiffness);
    static FloatTextState arap_bend_state(cfg.arap_bend_stiffness), target_arap_bend_state(cfg.target_arap_bend_stiffness);
    static FloatTextState tri_beta_state(cfg.cloth.tri_beta);
    static FloatTextState damping_alpha_state(cfg.solver.damping_alpha, 5);
    static FloatTextState damping_beta_state(cfg.solver.damping_beta, 5);
    static FloatTextState settle_seconds_state(cfg.settle_seconds, 2);
    static bool edit_settle_substeps = false, edit_settle_iters = false;
    static FloatTextState seam_settle_seconds_state(cfg.seam_settle_seconds, 2);
    static FloatTextState settle_friction_state(cfg.settle_friction, 3);
    static FloatTextState pull_accel_state(cfg.pull_accel, 2);

    const bool ncp = cfg.solver.contact_method == ContactMethod::Ncp; // forward only; ignores the impulse method's recheck, margin and iteration rows
    cur.section("Mode");
    cur.run_mode_field(cfg.run_mode, ncp);
    const bool backward = cfg.backward_enabled();

    cur.section("Cloth");
    cur.cloth_type_field(cfg.cloth.cloth_type);
    if (cfg.cloth.cloth_type != ClothType::Pattern) cur.mesh_gen_field(cfg.cloth.mesh_gen); // a pattern is always a Tri mesh
    const bool square = cfg.cloth.cloth_type == ClothType::Square;
    char particle_count_buf[64];
    if (square)
    {
        cur.float_box("Size X", &cfg.cloth.size_x, size_x_state.buf, size_x_state.edit);
        cur.float_box("Size Y", &cfg.cloth.size_y, size_y_state.buf, size_y_state.edit);
        if (!cfg.cloth.use_tri()) // a Tri mesh is sized by h instead
        {
            cur.int_spinner("Particles X", &cfg.cloth.width,  2, 200, &edit_width);
            cur.int_spinner("Particles Y", &cfg.cloth.height, 2, 200, &edit_height);
        }
        cur.pin_mode_field(cfg.cloth.pin_mode);
        if (cfg.cloth.pin_mode == PinMode::RAIL)
        {
            cur.int_spinner("Rail Stride", &cfg.cloth.rail_stride, 1, 50, &edit_rail_stride);
            cur.float_box("Rail k", &cfg.cloth.rail_k, rail_k_state.buf, rail_k_state.edit);
            cur.float_box("Spacer k", &cfg.cloth.rail_spacer_k, rail_spacer_k_state.buf, rail_spacer_k_state.edit); // 0 = no spacers
        }
        cur.hanging_mode_field(cfg.cloth.hang_mode);
    }
    else if (!cfg.cloth.use_tri())
    {
        cur.int_spinner("Particles per Ring", &cfg.cloth.particles_per_ring, 3, 200, &edit_particles_per_ring);
        cur.int_spinner("Num Rings",          &cfg.cloth.num_rings,          2, 200, &edit_num_rings);
    }
    if (cfg.cloth.cloth_type == ClothType::Pattern)
    {
        // every shape of the file is loaded, side by side as in the file; step through the files of diffpd/patterns
        const std::vector<std::string>& files = animation_ui.pattern_files;
        cur.label(cfg.cloth.pattern_file.empty() ? "Pattern: (none)" : TextFormat("Pattern: %s", cfg.cloth.pattern_file.c_str()));
        bool prev = false, next = false;
        cur.button_pair("< Prev", "Next >", prev, next);
        if ((prev || next) && !files.empty())
        {
            const auto it = std::find(files.begin(), files.end(), cfg.cloth.pattern_file);
            const int i = it == files.end() ? 0 : (int)(it - files.begin()), n = (int)files.size();
            cfg.cloth.pattern_file = files[(i + (next ? 1 : n - 1)) % n];
        }
        cur.float_box("Scale", &cfg.cloth.pattern_size, pattern_size_state.buf, pattern_size_state.edit, 3); // 1 = the size drawn in the cloth tool
        if (!tri_surface_for(cfg.cloth).surface.seams.empty()) cur.float_box("Seam k", &cfg.cloth.seam_stiffness, seam_k_state.buf, seam_k_state.edit);
    }
    if (cfg.cloth.use_tri())
    {
        cur.float_box("Edge Length h", &cfg.cloth.tri_h, tri_h_state.buf, tri_h_state.edit);
        cur.float_box("Poisson r/h",   &cfg.cloth.tri_beta, tri_beta_state.buf, tri_beta_state.edit);
        cur.int_spinner("Smooth Iters", &cfg.cloth.tri_smooth_iters, 0, 30,   &edit_tri_smooth_iters);
        cur.int_spinner("Seed",         &cfg.cloth.tri_seed,         0, 9999, &edit_tri_seed);
        cur.tri_energy_field(cfg.cloth.tri_energy);
    }
    if (cfg.cloth.cloth_type == ClothType::Skirt)
    {
        cur.float_box("Radius Top",    &cfg.cloth.radius_top,    radius_top_state.buf,    radius_top_state.edit);
        cur.float_box("Radius Bottom", &cfg.cloth.radius_bottom, radius_bottom_state.buf, radius_bottom_state.edit);
        cur.float_box("Skirt Height",  &cfg.cloth.skirt_height,  skirt_height_state.buf,  skirt_height_state.edit);
    }
    if (!cfg.cloth.tri_ok())
    {
        cur.warning(cfg.cloth.cloth_type == ClothType::Pattern ? tri_surface_for(cfg.cloth).error.c_str()
                    : square ? "Tri: both sizes must be >= 2.5 h" : "Tri: radii must differ, be >= 0.02; h <= 2pi*r/6");
        std::snprintf(particle_count_buf, sizeof(particle_count_buf), "Total particles: n/a");
    }
    else if (cfg.cloth.use_tri())
    {
        const meshgen::Report& r = tri_surface_for(cfg.cloth).report;
        std::snprintf(particle_count_buf, sizeof(particle_count_buf), "V %d  F %d  min angle %.0f  mean edge %.2f h",
                      (int)r.vertices, (int)r.triangles, r.min_angle_deg, r.edge_mean);
    }
    else
        std::snprintf(particle_count_buf, sizeof(particle_count_buf), "Total particles: %d",
                      square ? cfg.cloth.width * cfg.cloth.height : cfg.cloth.particles_per_ring * cfg.cloth.num_rings);
    cur.label(particle_count_buf);
    if (cfg.cloth.cloth_type == ClothType::Pattern) cur.vec3_field_inline("Position", &cfg.cloth.pattern_offset, pattern_offset_state); // on top of the file's own placement
    else                                             cur.vec3_field_inline("Origin", &cfg.cloth.origin, origin_state);
    cur.float_box("Total Mass", &cfg.cloth.m_tot, m_tot_state.buf, m_tot_state.edit);

    // Constraint types and the unified/per-type switch are shared by target and guess; only the
    // values differ. Per-type shows one field per enabled constraint type.
    cur.section("Stiffness");
    if (cfg.cloth.use_tri())
    {
        const bool arap = cfg.cloth.use_arap();
        const char* kname = arap ? "ARAP k" : "Spring k";
        Real& gk = arap ? cfg.arap_stiffness : cfg.stiffness_per_type.stretch;
        Real& tk = arap ? cfg.target_arap_stiffness : cfg.target_stiffness_per_type.stretch;
        FloatTextState& gs = arap ? arap_k_state : k_state[0];
        FloatTextState& ts = arap ? target_arap_k_state : target_k_state[0];
        cur.label(arap ? "ARAP + CotBend (forward only)" : "Spring + CotBend");
        if (backward)
        {
            cur.column_headers("Guess", "Target");
            cur.float_box_pair(kname, &gk, gs, &tk, ts);
            cur.float_box_pair("Bend k", &cfg.arap_bend_stiffness, arap_bend_state, &cfg.target_arap_bend_stiffness, target_arap_bend_state);
        }
        else
        {
            cur.float_box(kname, &gk, gs.buf, gs.edit);
            cur.float_box("Bend k", &cfg.arap_bend_stiffness, arap_bend_state.buf, arap_bend_state.edit);
        }
        cur.checkbox_field("Flat bend rest (l0 = 0)", &cfg.cloth.arap_flat_rest);
    }
    else
    {
    cur.label("Stretch constraints: always on");
    if (!cfg.cloth.use_tri()) // the triangle mesh has stretch springs only
    {
        cur.checkbox_field("Shear constraints",   &cfg.cloth.flag_shear);
        cur.checkbox_field("Bending constraints", &cfg.cloth.flag_bending);
    }
    cur.checkbox_field("Per-type stiffness",  &cfg.per_type_stiffness);
    // Table: one row per constraint type (or a single row when unified), guess | target columns.
    // Forward-only has no target, so the table collapses to plain single-value rows.
    if (backward) cur.column_headers("Guess", "Target");
    if (!cfg.per_type_stiffness)
    {
        if (backward)
            cur.float_box_pair("Stiffness", &cfg.stiffness, stiffness_state, &cfg.target_stiffness, target_stiffness_state);
        else
            cur.float_box("Stiffness", &cfg.stiffness, stiffness_state.buf, stiffness_state.edit);
    }
    else
    {
        Stiffness& k        = cfg.stiffness_per_type;
        Stiffness& target_k = cfg.target_stiffness_per_type;
        if (backward)
        {
            cur.float_box_pair("Stretch", &k.stretch, k_state[0], &target_k.stretch, target_k_state[0]);
            if (cfg.cloth.shear_on())   cur.float_box_pair("Shear", &k.shear, k_state[1], &target_k.shear, target_k_state[1]);
            if (cfg.cloth.bending_on()) cur.float_box_pair("Bend",  &k.bend,  k_state[2], &target_k.bend,  target_k_state[2]);
        }
        else
        {
            cur.float_box("Stretch", &k.stretch, k_state[0].buf, k_state[0].edit);
            if (cfg.cloth.shear_on())   cur.float_box("Shear", &k.shear, k_state[1].buf, k_state[1].edit);
            if (cfg.cloth.bending_on()) cur.float_box("Bend",  &k.bend,  k_state[2].buf, k_state[2].edit);
        }
    }
    }

    cur.section("Collision");

    cur.dropdown_field("Animation", animation_ui.items, animation_ui.index, animation_ui.dropdown_edit, animation_ui.pending);

    // Clamp into range: the list may have shrunk (via "-") or started empty.
    if (selected_collider >= (int)cfg.world.colliders.size()) selected_collider = (int)cfg.world.colliders.size() - 1;
    if (selected_collider < 0 && !cfg.world.colliders.empty()) selected_collider = 0;

    if (!cfg.world.colliders.empty())
        cur.dropdown_field("Collider", collider_dropdown_items(cfg.world.colliders), selected_collider, collider_dropdown_edit, dropdown_pending);

    // The selected collider may have changed this frame (dropdown or "+"/"-"), in which case every
    // field's shared static state must drop what it showed for the previous collider. Tracked only
    // on the real pass, compared against last frame's value.
    static int last_selected_shown = -2; // sentinel: forces a reseed on the very first real draw
    const bool force_reseed = !cur.measuring && selected_collider != last_selected_shown;

    if (!cfg.world.colliders.empty())
    {
        Collider& c = cfg.world.colliders[selected_collider];
        cur.collider_type_field(c.type);
        collider_shape_fields(cur, c, force_reseed);
        if (force_reseed) velocity_state.edit[0] = velocity_state.edit[1] = velocity_state.edit[2] = false;
        cur.vec3_field_inline("Collider Velocity", &c.velocity, velocity_state);
        collider_rotation_fields(cur, c, force_reseed);
    }
    else
    {
        cur.label("No colliders");
    }

    if (!cur.measuring) last_selected_shown = selected_collider;

    bool add_clicked = false, remove_clicked = false;
    cur.button_pair("+", "-", add_clicked, remove_clicked);
    if (add_clicked)
    {
        cfg.world.colliders.push_back(default_config_collider());
        selected_collider = (int)cfg.world.colliders.size() - 1;
    }
    if (remove_clicked && !cfg.world.colliders.empty())
    {
        cfg.world.colliders.erase(cfg.world.colliders.begin() + selected_collider);
        if (selected_collider >= (int)cfg.world.colliders.size()) selected_collider = (int)cfg.world.colliders.size() - 1;
    }

    cur.contact_model_field(cfg.world.contact.model);
    static FloatTextState margin_state(cfg.world.contact.margin);
    if (ncp) GuiDisable(); // NCP has its own margin and never rechecks
    static FloatTextState thickness_state(cfg.world.contact.thickness);
    if (cfg.world.contact.gap()) // never rechecks
    {
        cur.float_box("Contact Margin", &cfg.world.contact.margin, margin_state.buf, margin_state.edit, 3);
        cur.float_box("Contact Thickness", &cfg.world.contact.thickness, thickness_state.buf, thickness_state.edit, 3);
        cfg.world.contact.thickness = std::max<Real>(cfg.world.contact.thickness, 0.0);
    }
    else
    {
        cur.contact_recheck_mode_field(cfg.world.contact.recheck);
        if (cfg.world.contact.recheck == ContactRecheckMode::NTimes)
            cur.int_spinner("Recheck Count", &cfg.world.contact.recheck_count, 2, 1000, &edit_recheck_count);
    }
    static FloatTextState friction_state(cfg.world.contact.friction, 3);
    cur.float_box("Friction", &cfg.world.contact.friction, friction_state.buf, friction_state.edit, 3); // impulse method; NCP has its own below
    cfg.world.contact.friction = std::max<Real>(cfg.world.contact.friction, 0.0);
    if (ncp) GuiEnable();
    const bool waist_attach_was_enabled = cfg.world.waist_attach_enabled;
    cur.checkbox_field(animation_ui.preview.has_waist ? "Waist Attachment" : "Waist Attachment (n/a: no hip/pelvis)",
                       &cfg.world.waist_attach_enabled, animation_ui.preview.has_waist);
    // Skinned body: the cloth is placed by hand, so show how many particles start inside the body (contact
    // has no push-out, so those would stay stuck). Counts come from the previous frame's preview cloth.
    if (animation_ui.preview.has_skinned)
    {
        const int n_in = animation_ui.cloth_inside_free + animation_ui.cloth_inside_pinned;
        if (n_in == 0)
            cur.label("Cloth inside the body: none");
        else
            cur.warning(TextFormat("Cloth inside the body: %d free, %d pinned",
                                   animation_ui.cloth_inside_free, animation_ui.cloth_inside_pinned));
    }
    // Snap the cloth's spawn origin to the hip collider's own position the moment this is switched
    // on, so it doesn't need to be set by hand to line up with where the waistband will be pinned.
    // Guarded to the real (non-measuring) pass so the dry run measure_content_height does can't
    // itself trigger this by re-drawing the checkbox against a stale cfg copy. (The default-enabled
    // case is handled once at startup in main(), before the config screen is ever shown.)
    if (!cur.measuring && cfg.world.waist_attach_enabled && !waist_attach_was_enabled && animation_ui.preview.has_waist
        && animation_ui.preview.waist_snaps_origin)
        cfg.cloth.origin = animation_ui.preview.waist_default_origin;

    cur.section("Settle"); // the phases in order, each from the result of the one before (driver/settle.h)
    cur.int_spinner("Substeps",   &cfg.settle_substeps, 1, 100,  &edit_settle_substeps);
    cur.int_spinner("Iterations", &cfg.settle_iters,    1, 1000, &edit_settle_iters);
    cur.float_box("Friction", &cfg.settle_friction, settle_friction_state.buf, settle_friction_state.edit, 3); // cloth and pose; the seams have none
    cfg.settle_friction = std::max<Real>(cfg.settle_friction, 0.0);
    const bool can_settle = cfg.cloth.tri_ok() && cfg.cloth.m_tot > 0.0, seams = has_seams(cfg.cloth);
    if (seams)
    {   // no gravity: the sewn links close smoothly over this time, per seam level
        cur.step("1. Seams (no gravity, no friction)");
        cur.float_box("Sew Time (s)", &cfg.seam_settle_seconds, seam_settle_seconds_state.buf, seam_settle_seconds_state.edit, 2);
        if (cur.button("Settle seams", can_settle)) animation_ui.settle_clicked = SettlePhase::Seams;
        cur.label(cfg.sewn.valid ? TextFormat("Sewn: %d levels, longest link %.4f m", cfg.sewn.seam_levels, cfg.sewn.seam_gap) : "Not sewn");
        cur.end_step();
    }
    cur.step(seams ? "2. Cloth" : "1. Cloth");
    if (cfg.cloth.cloth_type == ClothType::Pattern && !tri_surface_for(cfg.cloth).surface.pulls.empty()) // the pulls fade in and out over the whole settle
        cur.float_box("Pull Accel (m/s2)", &cfg.pull_accel, pull_accel_state.buf, pull_accel_state.edit, 2);
    cur.float_box("Settle Time (s)", &cfg.settle_seconds, settle_seconds_state.buf, settle_seconds_state.edit, 2);
    if (cur.button("Settle cloth", can_settle && (!seams || cfg.sewn.valid))) animation_ui.settle_clicked = SettlePhase::Cloth;
    cur.label(cfg.settled.valid ? TextFormat("Settled: %d steps, max speed %.3f m/s", cfg.settled.steps, cfg.settled.max_speed) : "Not settled");
    cur.end_step();
    const int clip_start = animation_ui.preview.has_skinned ? animation_ui.preview.world.skinned_meshes[0].clip_start : 0;
    if (clip_start > 0) // annotated animation: play its lead-in, so the run starts at the real motion
    {
        cur.step(seams ? "3. Pose" : "2. Pose");
        if (cur.button("Settle pose", can_settle && cfg.settled.valid)) animation_ui.settle_clicked = SettlePhase::Pose;
        cur.label(cfg.posed.valid ? TextFormat("Posed: %d steps, max speed %.3f m/s", cfg.posed.steps, cfg.posed.max_speed) : "Not posed");
        if (cfg.posed.valid) cur.label(TextFormat("Run starts at frame %d (%.2f s of animation left)", cfg.posed.first_frame,
                                                  (animation_ui.preview.world.skinned_meshes[0].n_frames - 1 - cfg.posed.first_frame) / kColliderAnimFPS));
        cur.end_step();
    }
    cur.row(cur.kRowH / 2 - cur.kGap); // gap
    cur.label(cfg.posed.valid ? "Run starts from: posed cloth" : cfg.settled.valid ? "Run starts from: settled cloth" : cfg.sewn.valid ? "Run starts from: sewn cloth" : "Run starts from: procedural mesh");
    bool all_clicked = false, clear_clicked = false;
    cur.button_pair("Run all", "Clear all", all_clicked, clear_clicked);
    if (all_clicked && can_settle) animation_ui.settle_clicked = SettlePhase::All;
    if (clear_clicked) cfg.sewn = cfg.settled = cfg.posed = SettledStart{};

    cur.section("Physics");
    cur.vec3_field_inline("Gravity", &cfg.solver.gravity, gravity_state);

    cur.section("Damping");
    cur.checkbox_field("Laplacian damping", &cfg.solver.damping_enabled);
    if (cfg.solver.damping_enabled)
    {
        cur.float_box("Alpha (1/s)", &cfg.solver.damping_alpha, damping_alpha_state.buf, damping_alpha_state.edit, 5);
        cur.float_box("Beta (s)",    &cfg.solver.damping_beta,  damping_beta_state.buf,  damping_beta_state.edit,  5);
        cfg.solver.damping_alpha = std::max<Real>(cfg.solver.damping_alpha, 0.0); // D must stay PSD
        cfg.solver.damping_beta  = std::max<Real>(cfg.solver.damping_beta,  0.0);
    }

    cur.section("Simulation / Solver");
    cur.contact_method_field(cfg.solver.contact_method);
    if (ncp)
    {
        static FloatTextState ncp_friction_state(cfg.solver.ncp.friction, 3), ncp_margin_state(cfg.solver.ncp.margin, 4), ncp_tol_state(cfg.solver.ncp.tol, 6);
        static bool edit_ncp_iters = false;
        cur.ncp_schur_field(cfg.solver.ncp.schur);
        cur.float_box("Friction",  &cfg.solver.ncp.friction, ncp_friction_state.buf, ncp_friction_state.edit, 3);
        cur.float_box("Margin (m)", &cfg.solver.ncp.margin,   ncp_margin_state.buf,   ncp_margin_state.edit,   4);
        cur.int_spinner("NCP Iters",  &cfg.solver.ncp.n_iters, 1, 1000, &edit_ncp_iters);
        cur.float_box("Tolerance",  &cfg.solver.ncp.tol,      ncp_tol_state.buf,      ncp_tol_state.edit,      6);
        cfg.solver.ncp.friction = std::max<Real>(cfg.solver.ncp.friction, 0.0);
        cfg.solver.ncp.margin   = std::max<Real>(cfg.solver.ncp.margin,   0.0);
    }
    if (*cfg.method_error()) cur.warning(cfg.method_error());
    cur.int_spinner("FPS",             &cfg.solver.FPS,             1, 240,  &edit_fps);
    cur.int_spinner("Frame Substeps",  &cfg.solver.frame_substeps,  1, 64,   &edit_frame_substeps);
    if (!cfg.world.animation_file.empty() && cfg.solver.FPS != (int)kColliderAnimFPS)
        cur.warning(TextFormat("Animation needs FPS = %d (use substeps)", (int)kColliderAnimFPS));
    cur.int_spinner("Seconds",         &cfg.solver.secs,            1, 120,  &edit_secs);
    if (!ncp) cur.int_spinner("Solver Iters",    &cfg.solver.n_iters,          1, 1000, &edit_n_iters);
    if (backward) cur.int_spinner("Adjoint Iters", &cfg.solver.n_iters_adjoint, 1, 1000, &edit_n_iters_adjoint);
    if (!ncp) cur.int_spinner("Anderson m (0 off)", &cfg.solver.anderson_m, 0, 10, &edit_anderson_m);
    cur.int_spinner("CPU Threads (0 auto)", &cfg.solver.cpu_threads, 0, 64, &edit_cpu_threads);
    cur.global_solve_field(cfg.solver.global_solve);

    cur.section("Extra Data");
    cur.checkbox_field("Compute Unresolved Contacts", &cfg.world.compute_unresolved); // a second contact detection per step
    if (cfg.world.compute_unresolved) cur.unresolved_threshold_field(cfg.world.unresolved_contact_threshold);

    cur.section("Output");
    cur.checkbox_field("Record on Run", &cfg.record_on_run);
    cur.checkbox_field("Export cloth animation (.obj + .pc2)", &cfg.export_anim);
    if (cfg.export_anim)
    {
        static char name_buf[128] = "output";
        static bool name_edit = false;
        cur.label("Export name");
        const Rectangle r = cur.row();
        if (!cur.measuring)
        {
            if (!name_edit) std::snprintf(name_buf, sizeof(name_buf), "%s", cfg.export_name.c_str()); // follows Load
            if (GuiTextBox(r, name_buf, (int)sizeof(name_buf), name_edit)) name_edit = !name_edit;
            cfg.export_name = name_buf[0] ? name_buf : "output";
        }
    }

    if (backward)
    {
        cur.section("Gradient Check");
        cur.checkbox_field(cfg.per_type_k() ? "Enable FD Check (dphi/dk_stretch)" : "Enable FD Check (dphi/dk)",
                           &cfg.run_fd_check);
        if (cfg.run_fd_check) cur.fd_epsilon_row_field(cfg.fd_eps_selected);
    }

    const int substeps = cfg.solver.FPS * cfg.solver.frame_substeps;
    const Real dt      = substeps > 0 ? 1.0 / substeps : 0.0;
    const int  n_steps = substeps * cfg.solver.secs;
    cur.label(TextFormat("substeps=%d  dt=%.5f  n_steps=%d", substeps, dt, n_steps));
    const long long iters_per_second = (long long)(ncp ? cfg.solver.ncp.n_iters : cfg.solver.n_iters) * substeps; // iters * FPS * substeps
    cur.label(TextFormat("forward iters / s of animation = %lld", iters_per_second));
}

float measure_content_height(AppConfig& cfg, int selected_collider, bool collider_dropdown_edit, AnimationUi& animation_ui)
{
    PanelCursor cur;
    cur.measuring = true;
    PendingDropdown dummy_pending; // never populated during the measuring pass (see dropdown_field)
    draw_config_fields(cur, cfg, selected_collider, collider_dropdown_edit, dummy_pending, animation_ui);
    return cur.y;
}

} // namespace

void viewer_open()
{
    SetConfigFlags(FLAG_MSAA_4X_HINT); // smooths the edge ribbons and silhouettes (default framebuffer only)
    InitWindow(1280, 800, "diffpd viewer");
    SetTargetFPS(60);
    GuiLoadStyleDark();
    load_theme_prefs(); // recolors the dark style (font and metrics stay)
    GuiSetStyle(TOGGLE, GROUP_WIDTH_FULL, 1); // one GuiToggleGroup() call divides the full row width evenly

    update_orbit_camera(g_viewer.orbit, g_viewer.camera); // sets fovy/projection from orbit defaults too

    g_viewer.sphere_shader = LoadShaderFromMemory(kSphereVS, kSphereFS);
    const Vector3 light_dir = Vector3Normalize({ 0.4f, 1.0f, 0.3f }); // from above, diagonal
    SetShaderValue(g_viewer.sphere_shader, GetShaderLocation(g_viewer.sphere_shader, "lightDir"),
                   &light_dir, SHADER_UNIFORM_VEC3);

    g_viewer.surface_shader = LoadShaderFromMemory(kSurfaceVS, kSurfaceFS);
    const Vector3 fill_light_dir = Vector3Normalize({ -0.5f, -0.35f, -0.6f }); // dim, roughly opposite the key light
    SetShaderValue(g_viewer.surface_shader, GetShaderLocation(g_viewer.surface_shader, "lightDir"),
                   &light_dir, SHADER_UNIFORM_VEC3);
    SetShaderValue(g_viewer.surface_shader, GetShaderLocation(g_viewer.surface_shader, "fillLightDir"),
                   &fill_light_dir, SHADER_UNIFORM_VEC3);

    g_viewer.surface_material         = LoadMaterialDefault();
    g_viewer.surface_material.shader  = g_viewer.surface_shader;

    g_viewer.open = true;
}

void viewer_close()
{
    // Don't lose an in-progress recording just because the window was closed instead of Stop.
    if (g_recorder.recording) stop_recording(g_recorder);

    unload_surface_mesh(g_viewer.reference_surface);
    unload_surface_mesh(g_viewer.live_surface);

    // surface_material.shader aliases surface_shader; clear it first so UnloadMaterial only frees
    // the maps array, not the shader we're about to unload below.
    g_viewer.surface_material.shader = Shader{};
    UnloadMaterial(g_viewer.surface_material);

    UnloadShader(g_viewer.sphere_shader);
    UnloadShader(g_viewer.surface_shader);
    CloseWindow();
    g_viewer.open = false;
}

void viewer_set_scene(const SimMesh& mesh,
                       const PointsX* reference_frame, const Contacts* reference_contacts,
                       const PointsX* live_frame, const Contacts* live_contacts,
                       const CollisionWorld& world, Real collider_time,
                       const std::string& status_text)
{
    g_viewer.mesh = &mesh;

    g_viewer.has_reference = reference_frame != nullptr;
    if (g_viewer.has_reference) g_viewer.reference_frame = *reference_frame;
    g_viewer.reference_contacts = reference_contacts ? *reference_contacts : Contacts{};

    g_viewer.has_live = live_frame != nullptr;
    if (g_viewer.has_live) g_viewer.live_frame = *live_frame;
    g_viewer.live_contacts = live_contacts ? *live_contacts : Contacts{};

    g_viewer.colliders     = world.colliders;
    g_viewer.assets        = &world;
    g_viewer.collider_time = collider_time;
    g_viewer.status_text   = status_text;
    g_viewer.status_text_right.clear();
}

void viewer_set_status(const std::string& status_text, const std::string& status_text_right)
{
    g_viewer.status_text       = status_text;
    g_viewer.status_text_right = status_text_right;
}

bool viewer_render_frame()
{
    ASSERT(g_viewer.open, "viewer_render_frame: viewer_open() was not called");

    update_orbit_camera(g_viewer.orbit, g_viewer.camera);

    poll_theme_hotkey();
    BeginDrawing();
    ClearBackground(theme().background);
    draw_live_scene();
    draw_recorder_overlay(GetScreenWidth(), GetScreenHeight());
    capture_recording_frame(g_recorder);
    EndDrawing();

    return !WindowShouldClose();
}

bool viewer_poll_close()
{
    ASSERT(g_viewer.open, "viewer_poll_close: viewer_open() was not called");
    PollInputEvents(); // same event pump EndDrawing() runs internally, without the draw/swap cost
    return !WindowShouldClose();
}

bool viewer_show_config_screen(AppConfig& cfg, const std::function<bool(AppConfig&, SettlePhase)>& on_settle)
{
    ASSERT(g_viewer.open, "viewer_show_config_screen: viewer_open() was not called");
    g_viewer.assets = nullptr; // the world of the last run is gone by now (see viewer_set_scene)

    constexpr float kPanelWidth = 360.0f;
    constexpr float kFooterH    = 90.0f; // two rows: Save/Load, then Quit/Run

    const int viewport_w = std::max(1, GetScreenWidth() - (int)kPanelWidth);
    const int viewport_h = std::max(1, GetScreenHeight());
    // The window's MSAA (FLAG_MSAA_4X_HINT) does not reach render textures, so the preview is supersampled:
    // rendered at kViewportSSAA x the size and shrunk with bilinear filtering (exactly 2:1 = a 2x2 box filter).
    // The aspect ratio is unchanged, so the camera and the picking rays (which pass the on-screen size) are not affected.
    constexpr int kViewportSSAA = 2;
    RenderTexture2D viewport_rt = LoadRenderTexture(viewport_w * kViewportSSAA, viewport_h * kViewportSSAA);
    SetTextureFilter(viewport_rt.texture, TEXTURE_FILTER_BILINEAR);

    Vector2 scroll = { 0, 0 };
    bool viewport_has_mouse_capture = false; // latched at press time; see mouse-arbitration note below

    GizmoDragState gizmo_state;

    // Which collider (index into cfg.world.colliders) the dropdown/fields/gizmo currently target, and
    // its dropdown's open/closed state — reset each time the config screen is (re)entered.
    int  selected_collider      = cfg.world.colliders.empty() ? -1 : 0;
    bool collider_dropdown_edit = false;

    // Animation dropdown: rescanned on every entry so newly written .json files show up without a
    // restart. A cfg.world.animation_file that no longer exists falls back to "None".
    AnimationUi animation_ui;
    animation_ui.files = list_animation_files();
    animation_ui.pattern_files = list_pattern_files();
    animation_ui.items = "None";
    for (const std::string& f : animation_ui.files)
        animation_ui.items += ";" + std::filesystem::path(f).stem().string();
    int applied_animation_index = 0; // index whose preview/cfg.world.animation_file are currently loaded
    const auto sync_animation_to_cfg = [&] {
        const auto it = std::find(animation_ui.files.begin(), animation_ui.files.end(), cfg.world.animation_file);
        animation_ui.index = (it == animation_ui.files.end()) ? 0 : (int)(it - animation_ui.files.begin()) + 1;
        cfg.world.animation_file = animation_ui.index == 0 ? "" : animation_ui.files[animation_ui.index - 1];
        animation_ui.preview = load_animation_preview(cfg.world.animation_file);
        frame_orbit_on_skinned(g_viewer.orbit, animation_ui.preview.world);
        applied_animation_index = animation_ui.index;
    };
    sync_animation_to_cfg();

    // The cloth a run starts from. After "Settle pose" the pins of a waist attachment are at the start frame too (attach_waist does it in a run).
    const auto preview_cloth = [&](const AppConfig& c, const Stiffness& k)
    {
        Object obj = build_run_cloth(c, k);
        CollisionWorld& w = animation_ui.preview.world;
        if (c.start_frame() > 0 && c.world.waist_attach_enabled && animation_ui.preview.has_skinned && animation_ui.preview.has_waist)
        {
            bake_waist_attachment_skinned(obj, w, 0, find_bone(w.skinned_meshes[0], kWaistAttachmentBoneName));
            update_waist_attachment(obj, w, 1, c.start_frame());
        }
        return obj;
    };

    // Save / Load of the whole config as a text file in CONFIGS_DIR_DEFAULT.
    namespace fs = std::filesystem;
    char                     config_name[64] = "my_config";
    bool                     config_name_edit = false, load_open = false;
    std::vector<std::string> config_files; // *.conf stems in CONFIGS_DIR_DEFAULT, rescanned when the Load list opens
    std::string              config_items;
    int                      config_list_scroll = 0, config_list_active = -1;
    std::string              config_status;

    bool run_clicked  = false;
    bool quit_clicked = false;

    while (!WindowShouldClose() && !run_clicked && !quit_clicked)
    {
        // A settle result is only valid for the config it was computed from: any relevant edit discards it.
        if (cfg.sewn.valid && cfg.sewn.key != settle_seam_key(cfg)) cfg.sewn.valid = false;
        if (cfg.settled.valid && cfg.settled.key != settle_key(cfg)) cfg.settled.valid = false;
        if (cfg.posed.valid && cfg.posed.key != settle_key(cfg)) cfg.posed.valid = false;

        const Vector2 mouse = GetMousePosition();
        const bool over_viewport = mouse.x >= kPanelWidth && !load_open;
        const bool has_selected_collider = selected_collider >= 0 && selected_collider < (int)cfg.world.colliders.size();

        // Collider translate gizmo(s): hover pick + drag update, done before the orbit-camera
        // arbitration below so a press grabbing an axis arrow suppresses that press from orbiting.
        // Only the selected collider is gizmo-editable.
        const Ray mouse_ray = GetScreenToWorldRayEx({ mouse.x - kPanelWidth, mouse.y },
                                                     g_viewer.camera, viewport_w, viewport_h);
        const GizmoFrame gizmo = has_selected_collider
            ? update_collider_gizmos(cfg.world.colliders[selected_collider], gizmo_state, g_viewer.camera, mouse_ray, over_viewport)
            : GizmoFrame{};

        // Mouse arbitration (panel vs. viewport): latched at the moment a button is pressed, not
        // re-checked continuously, so a slider drag crossing the boundary mid-drag doesn't
        // spuriously start orbiting. A press that grabbed a gizmo axis must not also orbit.
        const bool any_button_down = IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT))
            viewport_has_mouse_capture = over_viewport && gizmo_state.point == -1;
        else if (!any_button_down)
            viewport_has_mouse_capture = over_viewport;

        if (viewport_has_mouse_capture)
            update_orbit_camera(g_viewer.orbit, g_viewer.camera);

        // Rebuild the initial-condition preview (cheap: grid generation, no solve). While a spinner
        // is being edited, raygui can write a transient 0 straight into cfg mid-edit, which would
        // corrupt/crash cloth()/skirt(); build from a clamped copy instead so the preview stays
        // valid without touching cfg's own fields.
        AppConfig preview_cfg           = cfg;
        preview_cfg.cloth.width               = std::max(cfg.cloth.width,  2);
        preview_cfg.cloth.height              = std::max(cfg.cloth.height, 2);
        preview_cfg.cloth.size_x              = std::max(cfg.cloth.size_x, 0.02);
        preview_cfg.cloth.size_y              = std::max(cfg.cloth.size_y, 0.02);
        preview_cfg.cloth.particles_per_ring  = std::max(cfg.cloth.particles_per_ring, 3);
        preview_cfg.cloth.num_rings           = std::max(cfg.cloth.num_rings,          2);
        if (!cfg.cloth.tri_ok()) // the warning in the panel says why; a pattern has no Quad form, show a 2x2 speck instead
        {
            preview_cfg.cloth.mesh_gen = MeshGen::Quad;
            if (cfg.cloth.cloth_type == ClothType::Pattern)
            {
                preview_cfg.cloth.cloth_type = ClothType::Square;
                preview_cfg.cloth.width = preview_cfg.cloth.height = 2;
                preview_cfg.cloth.size_x = preview_cfg.cloth.size_y = 0.02;
            }
        }
        Object target_obj = preview_cloth(preview_cfg, cfg.target_k());
        Object guess_obj  = preview_cloth(preview_cfg, cfg.guess_k());
        if (animation_ui.preview.has_skinned)
            count_cloth_inside_skinned(guess_obj, animation_ui.preview.world, animation_ui.cloth_inside_free, animation_ui.cloth_inside_pinned, cfg.start_frame()); // also poses the drawn body
        else
            animation_ui.cloth_inside_free = animation_ui.cloth_inside_pinned = 0;
        const PointsX target_frame = Eigen::Map<const PointsX>(target_obj.x.data(), target_obj.num_particles(), 3);
        const PointsX guess_frame  = Eigen::Map<const PointsX>(guess_obj.x.data(),  guess_obj.num_particles(),  3);

        // Render the 3D preview into its own render texture: BeginMode3D derives the aspect ratio
        // from the current render target's size, so this gets the sub-rect's aspect ratio for free.
        poll_theme_hotkey();
        BeginTextureMode(viewport_rt);
            ClearBackground(theme().background);
            BeginMode3D(g_viewer.camera);
                draw_axes(kAxisLength, g_viewer.camera);
                const SceneLayer preview_layers[2] = {
                    { &target_obj.mesh, &target_frame, theme().orange, theme().magenta, {}, nullptr, false, true, true, true },
                    { &guess_obj.mesh,  &guess_frame,  theme().guess,      theme().lime,      {}, nullptr, false, true, true, true },
                };
                // static preview at the run's start frame; selected collider drawn lighter-gray. Animated preview
                // colliders are appended after cfg.world.colliders, so selected_collider still highlights right.
                std::vector<Collider> preview_colliders = cfg.world.colliders;
                preview_colliders.insert(preview_colliders.end(),
                                          animation_ui.preview.world.colliders.begin(), animation_ui.preview.world.colliders.end());
                // Forward-only has no target cloth: draw just the guess layer (the second entry).
                const bool preview_target = cfg.backward_enabled();
                draw_scene_layers(preview_layers + (preview_target ? 0 : 1), preview_target ? 2 : 1,
                                  preview_colliders, animation_ui.preview.world, (float)(cfg.start_frame() / kColliderAnimFPS), selected_collider);
                for (int p = 0; p < gizmo.n_points; ++p)
                {
                    const int point_hover_axis = (gizmo.hover_point == p) ? gizmo.hover_mask : 0;
                    const int point_drag_axis  = (gizmo_state.point == p) ? gizmo_state.drag_mask : 0;
                    draw_translate_gizmo(gizmo.origins[p], gizmo.lengths[p], point_hover_axis, point_drag_axis,
                                         gizmo_state.drag_anchor_start, g_viewer.camera);
                }
                if (has_selected_collider && cfg.world.colliders[selected_collider].rotation_axis != RotationAxis::None)
                {
                    const Collider& sel = cfg.world.colliders[selected_collider];
                    const Color axis_color = theme().axis[(int)sel.rotation_axis];
                    const float axis_gizmo_length = gizmo_length_for(sel.rotation_origin, g_viewer.camera) * 0.6f; // 0.6 S = where the gizmo axis cones end
                    draw_rotation_axis_indicator(sel.rotation_origin, sel.rotation_axis,
                                                  axis_gizmo_length, axis_color);
                }
            EndMode3D();
        EndTextureMode();

        // --- composite: viewport texture + scrollable panel + Run button -----------------------
        BeginDrawing();
            ClearBackground(theme().background);

            DrawTexturePro(viewport_rt.texture,
                           { 0, 0, (float)(viewport_w * kViewportSSAA), -(float)(viewport_h * kViewportSSAA) }, // negative height: render textures are Y-flipped
                           { kPanelWidth, 0, (float)viewport_w, (float)viewport_h }, { 0, 0 }, 0.0f, WHITE);
            draw_view_axes_gizmo(g_viewer.camera, { kPanelWidth + viewport_w - 60.0f, 60.0f });

            const int selected_collider_before_frame = selected_collider;

            // While a dropdown's popup is open, lock every other control so a click landing on a
            // field underneath the deferred-drawn popup isn't also processed by that field.
            if (collider_dropdown_edit || animation_ui.dropdown_edit || load_open) GuiLock();

            const float scroll_area_h = (float)GetScreenHeight() - kFooterH;
            const Rectangle panel_bounds = { 0, 0, kPanelWidth, scroll_area_h };
            const Rectangle content = { 0, 0, kPanelWidth - 16.0f,
                                        measure_content_height(cfg, selected_collider, collider_dropdown_edit, animation_ui) };
            Rectangle view;
            GuiScrollPanel(panel_bounds, nullptr, content, &scroll, &view);

            PendingDropdown collider_dropdown_pending;
            animation_ui.pending = PendingDropdown{};
            BeginScissorMode((int)view.x, (int)view.y, (int)view.width, (int)view.height);
                PanelCursor cur;
                cur.view   = view;
                cur.scroll = scroll;
                draw_config_fields(cur, cfg, selected_collider, collider_dropdown_edit, collider_dropdown_pending,
                                    animation_ui);
            EndScissorMode();

            // Selection may have changed this frame (dropdown or "+"/"-") — reset any in-progress
            // gizmo drag so it never gets silently redirected onto a different collider's memory.
            if (selected_collider != selected_collider_before_frame) gizmo_state = GizmoDragState{};

            // Animation switched: reload the preview, and re-snap the cloth origin to the new hip if
            // Waist Attachment is on (same intent as the checkbox's own false->true snap).
            // Compared against the last *applied* index, not one captured at the top of the frame:
            // an open dropdown is redrawn (and its index written) at the very end of the frame, after
            // this check, so the change only becomes visible here on the next frame.
            if (animation_ui.index != applied_animation_index)
            {
                applied_animation_index = animation_ui.index;
                cfg.world.animation_file = animation_ui.index == 0 ? "" : animation_ui.files[animation_ui.index - 1];
                animation_ui.preview = load_animation_preview(cfg.world.animation_file);
                frame_orbit_on_skinned(g_viewer.orbit, animation_ui.preview.world);
                if (cfg.world.waist_attach_enabled && animation_ui.preview.has_waist && animation_ui.preview.waist_snaps_origin)
                    cfg.cloth.origin = animation_ui.preview.waist_default_origin;
            }

            constexpr float kQuitButtonW = 90.0f;
            const float row_h = (kFooterH - 24.0f) / 2.0f;
            const float row1_y = scroll_area_h + 8.0f, row2_y = row1_y + row_h + 8.0f;
            const Rectangle quit_rect = { 8.0f, row2_y, kQuitButtonW, row_h };
            constexpr float kThemeButtonW = 130.0f;
            const Rectangle theme_rect = { quit_rect.x + kQuitButtonW + 8.0f, row2_y, kThemeButtonW, row_h };
            const Rectangle run_rect   = { theme_rect.x + kThemeButtonW + 8.0f, row2_y,
                                           kPanelWidth - 16.0f - kQuitButtonW - kThemeButtonW - 16.0f, row_h };
            quit_clicked = GuiButton(quit_rect, "Quit");
            if (GuiButton(theme_rect, kPalettes[g_theme_index].name)) set_theme(g_theme_index + 1); // F2 does the same
            run_clicked  = GuiButton(run_rect, "Run") && cfg.cloth.tri_ok() && !*cfg.method_error(); // the panel says why

            // Row 1: [name box][Save][Load]. A click on the name box toggles typing, as in the recorder overlay.
            const Rectangle name_rect = { 8.0f, row1_y, kPanelWidth - 16.0f - 2 * 70.0f - 16.0f, row_h };
            if (GuiTextBox(name_rect, config_name, (int)sizeof(config_name), config_name_edit))
                config_name_edit = !config_name_edit;
            if (GuiButton({ name_rect.x + name_rect.width + 8.0f, row1_y, 70.0f, row_h }, "Save") && config_name[0])
            {
                const fs::path p = fs::path(CONFIGS_DIR_DEFAULT) / (std::string(config_name) + ".conf");
                config_status = save_config(p, cfg) ? "saved " + p.filename().string() : "save FAILED";
            }
            if (GuiButton({ name_rect.x + name_rect.width + 86.0f, row1_y, 70.0f, row_h }, "Load"))
            {
                config_files.clear();
                std::error_code ec;
                for (const auto& e : fs::directory_iterator(CONFIGS_DIR_DEFAULT, ec))
                    if (e.is_regular_file() && e.path().extension() == ".conf") config_files.push_back(e.path().stem().string());
                std::sort(config_files.begin(), config_files.end());
                config_items.clear();
                for (const std::string& f : config_files) config_items += (config_items.empty() ? "" : ";") + f;
                config_list_scroll = 0;
                config_list_active = -1;
                load_open = true;
            }
            if (!config_status.empty())
                GuiLabel({ 8.0f, scroll_area_h - 20.0f, kPanelWidth - 16.0f, 20.0f }, config_status.c_str());

            // "Record on Run": same as clicking Record first, folded into the Run click. Guarded so
            // it's a no-op if a recording was already started by hand.
            if (run_clicked && cfg.record_on_run && !g_recorder.recording)
                start_recording(g_recorder);

            draw_recorder_overlay(GetScreenWidth(), GetScreenHeight());
            capture_recording_frame(g_recorder);

            // "Export OBJ": the current cloth (settled pose if there is one) as a plain .obj with faces, in diffpd's
            // own frame (Y up, metres), next to the recorder panel. Written to ANIM_DIR as <config name>_cloth.obj.
            {
                const Rectangle panel = recorder_panel_rect(GetScreenWidth(), GetScreenHeight());
                if (GuiButton({ panel.x, panel.y - 38.0f, panel.width, 30.0f }, "Export cloth OBJ") && cfg.cloth.tri_ok())
                {
                    const Object o = preview_cloth(cfg, cfg.guess_k());
                    std::error_code ec;
                    fs::create_directories(ANIM_DIR, ec);
                    const fs::path p = fs::path(ANIM_DIR) / ((config_name[0] ? std::string(config_name) : "cloth") + "_cloth.obj");
                    write_obj_faces(p.string(), o, /*to_blender=*/false);
                    config_status = "exported " + p.string();
                }
            }

            if (collider_dropdown_edit || animation_ui.dropdown_edit || load_open) GuiUnlock(); // re-enable input for the dropdown itself, drawn next

            // Load popup: click a saved config to apply it. Drawn over the viewport, last, so nothing paints over it.
            if (load_open)
            {
                const Rectangle box = { kPanelWidth + 40.0f, 40.0f, 300.0f, 360.0f };
                DrawRectangleRec(box, theme().panel);
                GuiLabel({ box.x + 8, box.y + 4, box.width - 16, 24 }, config_files.empty() ? "No saved configs" : "Click a config to load");
                GuiListView({ box.x + 8, box.y + 32, box.width - 16, box.height - 80 }, config_items.c_str(),
                            &config_list_scroll, &config_list_active);
                if (GuiButton({ box.x + 8, box.y + box.height - 40, box.width - 16, 32 }, "Cancel")) load_open = false;
                else if (config_list_active >= 0 && config_list_active < (int)config_files.size())
                {
                    const std::string name = config_files[config_list_active];
                    load_open = false;
                    if (load_config(fs::path(CONFIGS_DIR_DEFAULT) / (name + ".conf"), cfg))
                    {
                        sync_animation_to_cfg();
                        selected_collider = cfg.world.colliders.empty() ? -1 : 0;
                        gizmo_state       = GizmoDragState{};
                        std::snprintf(config_name, sizeof(config_name), "%s", name.c_str());
                        config_status = "loaded " + name;
                    }
                    else config_status = "load FAILED";
                }
            }

            // Redraw the open dropdown last, unclipped — see PendingDropdown / dropdown_field.
            if (collider_dropdown_pending.active)
            {
                if (GuiDropdownBox(collider_dropdown_pending.rect, collider_dropdown_pending.items.c_str(),
                                   &selected_collider, collider_dropdown_edit))
                    collider_dropdown_edit = !collider_dropdown_edit;
            }
            if (animation_ui.pending.active)
            {
                if (GuiDropdownBox(animation_ui.pending.rect, animation_ui.pending.items.c_str(),
                                   &animation_ui.index, animation_ui.dropdown_edit))
                    animation_ui.dropdown_edit = !animation_ui.dropdown_edit;
            }
        EndDrawing();

        // A settle runs a blocking simulation with its own live view, so it happens between frames,
        // outside Begin/EndDrawing. The panel state (scroll, selection, dropdowns) is untouched.
        if (const auto phase = std::exchange(animation_ui.settle_clicked, std::nullopt))
        {
            if (on_settle && !on_settle(cfg, *phase)) { UnloadRenderTexture(viewport_rt); return false; }
        }
    }

    UnloadRenderTexture(viewport_rt);
    // quit_clicked closes exactly like the window's X button (return false, no run requested) —
    // main()'s `while (viewer_show_config_screen(cfg))` already treats a false return as "quit".
    return run_clicked;
}

bool viewer_interactive_playback(const SimMesh& mesh, const Tape& guess_tape, const BackwardPlayback* backward,
                                  CollisionWorld& world, Real dt, int frame_substeps, int fps,
                                  const ResidualHistory& residuals,
                                  const std::vector<StageShare>& forward_timing,
                                  const WaistAttachment& waist,
                                  const ArapEnergy* arap,
                                  const Tape* target_only)
{
    ASSERT(g_viewer.open, "viewer_interactive_playback: viewer_open() was not called");
    ASSERT(!backward || backward->target_tape.positions.size() == guess_tape.positions.size(),
           "viewer_interactive_playback: tape length mismatch");
    ASSERT(frame_substeps > 0, "viewer_interactive_playback: frame_substeps must be positive");
    ASSERT(fps > 0, "viewer_interactive_playback: fps must be positive");

    const bool has_backward = backward != nullptr; // false = forward-only: no gradients, FD or adjoint graph
    const Tape* target = has_backward ? &backward->target_tape : target_only; // forward-only may still show a target (--ply-run)
    ASSERT(!target || target->positions.size() == guess_tape.positions.size(), "viewer_interactive_playback: target tape length mismatch");

    const int n_tape_frames = (int)guess_tape.positions.size();
    ASSERT((n_tape_frames - 1) % frame_substeps == 0,
           "viewer_interactive_playback: tape length - 1 must be a multiple of frame_substeps");
    const int n_frames = (n_tape_frames - 1) / frame_substeps + 1;

    const double frame_period = 1.0 / fps;

    constexpr int    kFrameJump          = 10;   // frames skipped per Shift+arrow step
    constexpr double kScrubInitialDelay  = 0.35; // seconds an arrow must be held before auto-repeat kicks in
    constexpr double kScrubRepeatPeriod  = 0.05; // seconds between steps once auto-repeat is active (20 steps/s)

    int    current_frame     = 0;
    double accumulator       = 0.0;
    double scrub_hold_time   = 0.0; // how long the currently-held arrow key has been down
    double scrub_accumulator = 0.0; // time banked toward the next auto-repeat step
    bool   paused          = false;
    bool   show_target     = target != nullptr;
    bool   show_guess      = true;
    bool   show_edges      = true;
    bool   show_particles  = true;
    bool   show_surface    = true;
    bool   show_collisions = false;
    bool   show_colliders  = true;
    bool   show_stress     = false; // F: stress view (ARAP triangle meshes only)
    bool   follow_body     = false; // K: the orbit pivot follows the skinned body (first one) horizontally
    Vec3   follow_last     = Vec3::Zero();
    bool   back_to_config  = false;
    bool   quit_clicked    = false;
    ResidualMetric residual_metric = ResidualMetric::EstRel;
    bool   scrubbing_timeline = false; // true while the timeline slider itself has mouse focus

    // Forward-residual graph series for the current metric (rebuilt when R changes it); rho is metric-independent.
    std::vector<Real> target_series, guess_series;
    const auto rebuild_residual_series = [&]
    {
        if (has_backward) target_series = residual_series(residuals.target_forward, residual_metric);
        guess_series = residual_series(residuals.guess_forward, residual_metric);
    };
    rebuild_residual_series();
    const Real target_rho = has_backward ? tail_rho(residuals.target_forward) : Real(0);
    const Real guess_rho  = tail_rho(residuals.guess_forward);

    // Camera follow (K): a point carried by the first skinned body's pelvis bone (root bone if none is called "pelvis"),
    // the body's rest bounding-box center, so it sits near the hips and ignores the limbs.
    const bool has_body = !world.skinned_meshes.empty();
    int pelvis_bone = -1;
    Vec3 pelvis_rest = Vec3::Zero();
    if (has_body)
    {
        const SkinnedMesh& body = world.skinned_meshes[0];
        pelvis_bone = find_bone(body, kWaistAttachmentBoneName);
        if (pelvis_bone < 0) pelvis_bone = (int)(std::find(body.bone_parent.begin(), body.bone_parent.end(), -1) - body.bone_parent.begin());
        ASSERT(pelvis_bone < body.n_bones(), "playback: skinned body has no root bone");
        pelvis_rest = 0.5 * (body.rest.aabb_min + body.rest.aabb_max);
    }
    const auto pelvis_point = [&](int substeps, int step)
    {
        return skin_matrix_at_step(world.skinned_meshes[0], pelvis_bone, substeps, step).apply(pelvis_rest);
    };

    // Stress view (F): the color scale's red end is the 99th percentile of the strain over every triangle and displayed
    // frame of both runs (not the max: one crushed triangle would turn the rest green), found once on the first F press.
    const bool has_stress = arap && !arap->tris.empty() && !mesh.triangles.empty();
    Real strain_max = -1.0;
    const auto run_strain_max = [&]
    {
        SimMesh posed = mesh;
        std::vector<Real> strain;
        std::vector<float> all;
        for (int f = 0; f < n_frames; ++f)
        {
            const int ti = f * frame_substeps;
            update_waist_attachment_mesh(posed, waist, world, guess_tape.clock.substeps, guess_tape.clock.first_step + ti);
            for (const Tape* tape : { &guess_tape, target })
            {
                if (!tape || tape->positions[ti].rows() == 0) continue; // a sparse target (--ply-run) has empty steps
                arap->element_strain(Eigen::Map<const RealVecX>(tape->positions[ti].data(), tape->positions[ti].size()), posed.pinned_rest, strain);
                all.insert(all.end(), strain.begin(), strain.end());
            }
        }
        const auto p99 = all.begin() + (std::ptrdiff_t)(0.99 * (double)(all.size() - 1));
        std::nth_element(all.begin(), p99, all.end());
        return std::max((Real)*p99, 1e-12);
    };

    // On-demand FD-check panel: same checkboxes/epsilons as the config screen (seeded from
    // whatever was selected there), so a forgotten or different epsilon doesn't require going back
    // to Setup and recomputing target+guess+backward pass from scratch. Running is a long,
    // window-pumping call (run_fd_check), so it's never invoked from inside this loop's own
    // BeginDrawing/EndDrawing block — only after it closes, via fd_run_requested below.
    bool fd_panel_open = false;
    bool fd_selected[9] = {};
    if (has_backward)
        std::copy(std::begin(backward->fd_eps_seed), std::end(backward->fd_eps_seed), fd_selected);

    // "Render" panel: live sliders + typed boxes for g_render_style (particle size/detail/outline,
    // edge width). Mutually exclusive with the FD panel (they'd overlap above the timeline).
    bool render_panel_open = false;
    char render_buf[5][32] = {};
    bool render_edit[5]    = {};
    constexpr float kRenderPanelW = 460.0f;
    constexpr float kRenderPanelH = 6.0f + 20.0f + 6 * 28.0f + 6.0f;
    // The Render button sits right after the FD Check button; without that button it moves up to fill the gap.
    const float render_toggle_x = has_backward ? 430.0f : 290.0f;

    while (!WindowShouldClose() && !back_to_config && !quit_clicked)
    {
        // Timeline scrub slider bounds, recomputed every iteration (screen size can change) before
        // the camera update, so a drag starting on it can suppress that same drag from also
        // orbiting the camera — same press-latched-exclusive-mouse pattern as the config screen's
        // viewport/panel arbitration.
        const Rectangle timeline_rect = { 10.0f, (float)GetScreenHeight() - 78.0f, (float)GetScreenWidth() - 20.0f, 24.0f };

        const Rectangle render_panel_rect = { render_toggle_x, timeline_rect.y - kRenderPanelH - 8.0f, kRenderPanelW, kRenderPanelH };

        // A press that starts on the timeline or the Render panel belongs to that widget (slider
        // drag), so it must not also orbit the camera (same flag, "UI owns the mouse").
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)
            && (CheckCollisionPointRec(GetMousePosition(), timeline_rect)
                || (render_panel_open && CheckCollisionPointRec(GetMousePosition(), render_panel_rect))))
            scrubbing_timeline = true;
        if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT))
            scrubbing_timeline = false;
        if (!scrubbing_timeline)
            update_orbit_camera(g_viewer.orbit, g_viewer.camera);

        if (IsKeyPressed(KEY_SPACE)) paused = !paused;
        if (target && IsKeyPressed(KEY_T)) show_target = !show_target;
        if (IsKeyPressed(KEY_G))     show_guess      = !show_guess;
        if (IsKeyPressed(KEY_E))     show_edges      = !show_edges;
        if (IsKeyPressed(KEY_P))     show_particles  = !show_particles;
        if (IsKeyPressed(KEY_S))     show_surface    = !show_surface;
        if (IsKeyPressed(KEY_R))
        {
            residual_metric = ResidualMetric((int(residual_metric) + 1) % 3);
            rebuild_residual_series();
        }
        if (IsKeyPressed(KEY_C))     show_collisions = !show_collisions;
        if (IsKeyPressed(KEY_H))     show_colliders  = !show_colliders;
        if (has_stress && IsKeyPressed(KEY_F)) show_stress = !show_stress;
        const bool follow_toggled = has_body && IsKeyPressed(KEY_K);
        if (follow_toggled) follow_body = !follow_body;

        if (!paused)
        {
            accumulator += GetFrameTime();
            while (accumulator >= frame_period)
            {
                accumulator -= frame_period;
                current_frame = (current_frame + 1) % n_frames;
            }
        }
        else
        {
            const bool shift_held = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
            const int  step       = shift_held ? kFrameJump : 1;

            const bool right_down = IsKeyDown(KEY_RIGHT);
            const bool left_down  = IsKeyDown(KEY_LEFT);
            const int  held_dir   = right_down != left_down ? (right_down ? 1 : -1) : 0; // ignore both-held

            if (IsKeyPressed(KEY_RIGHT)) { current_frame = std::min(current_frame + step, n_frames - 1); scrub_hold_time = 0.0; scrub_accumulator = 0.0; }
            if (IsKeyPressed(KEY_LEFT))  { current_frame = std::max(current_frame - step, 0);             scrub_hold_time = 0.0; scrub_accumulator = 0.0; }

            if (held_dir != 0)
            {
                scrub_hold_time += GetFrameTime();
                if (scrub_hold_time >= kScrubInitialDelay)
                {
                    scrub_accumulator += GetFrameTime();
                    while (scrub_accumulator >= kScrubRepeatPeriod)
                    {
                        scrub_accumulator -= kScrubRepeatPeriod;
                        current_frame = std::clamp(current_frame + held_dir * step, 0, n_frames - 1);
                    }
                }
            }
            else
            {
                scrub_hold_time   = 0.0;
                scrub_accumulator = 0.0;
            }
        }

        const int   tape_index    = current_frame * frame_substeps;
        const int   track_substeps = guess_tape.clock.substeps; // physics steps per track frame the tape was recorded with
        const int   state         = guess_tape.clock.first_step + tape_index; // what the animation and the colliders are posed at
        const float collider_time = (float)state * (float)dt;
        const double sim_time     = (double)(current_frame * frame_substeps) * (double)dt;

        poll_theme_hotkey();
        BeginDrawing();
        ClearBackground(theme().background);

        // K: move the pivot (and the camera with it, so the view angle is kept) by the pelvis point's horizontal motion
        // since the last frame; turning it on snaps the pivot onto the pelvis first. Pans while following are kept.
        if (follow_body)
        {
            const Vec3 p = pelvis_point(track_substeps, state);
            const Vec3 d = follow_toggled ? Vec3(p.x() - g_viewer.orbit.target.x, 0.0, p.z() - g_viewer.orbit.target.z)
                                          : Vec3(p.x() - follow_last.x(), 0.0, p.z() - follow_last.z());
            const Vector3 shift = to_raylib(d);
            g_viewer.orbit.target    = Vector3Add(g_viewer.orbit.target, shift);
            g_viewer.camera.target   = Vector3Add(g_viewer.camera.target, shift);
            g_viewer.camera.position = Vector3Add(g_viewer.camera.position, shift);
            follow_last = p;
        }

        BeginMode3D(g_viewer.camera);
        draw_axes(kAxisLength, g_viewer.camera);

        // Re-pose the waistband's pinned vertices to this frame — without this they'd sit frozen
        // at the simulation's final frame while everything else follows the timeline.
        SimMesh frame_mesh = mesh;
        update_waist_attachment_mesh(frame_mesh, waist, world, track_substeps, state);

        // Stress view: strain per triangle of this frame, divided by the whole run's maximum so colors are stable over time.
        std::vector<float> target_shade, guess_shade;
        const bool target_here = show_target && target->positions[tape_index].rows() > 0; // empty = no target on this step
        if (show_stress)
        {
            if (strain_max < 0.0) strain_max = run_strain_max();
            const auto shade = [&](const PointsX& frame, std::vector<float>& out)
            {
                std::vector<Real> strain;
                arap->element_strain(Eigen::Map<const RealVecX>(frame.data(), frame.size()), frame_mesh.pinned_rest, strain);
                out.resize(strain.size());
                for (size_t k = 0; k < strain.size(); ++k) out[k] = (float)(strain[k] / strain_max);
            };
            if (target_here) shade(target->positions[tape_index], target_shade);
            if (show_guess)  shade(guess_tape.positions[tape_index], guess_shade);
        }
        const bool edges_on = show_edges && !show_stress, particles_on = show_particles && !show_stress, surface_on = show_surface || show_stress;

        // draw_scene_layers keeps the surface-first/edges/particles ordering the layering relies on.
        SceneLayer layers[2];
        int n = 0;
        if (target_here)
        {
            const Tape& target_tape = *target;
            layers[n++] = { &frame_mesh, &target_tape.positions[tape_index], theme().orange, theme().magenta,
                            show_collisions ? colliding_mask(target_tape, tape_index, target_tape.positions[tape_index].rows())
                                            : std::vector<bool>{},
                            &g_viewer.reference_surface, surface_on, edges_on, particles_on };
            if (show_stress) layers[n - 1].tri_shade = &target_shade;
        }
        if (show_guess)
            layers[n++] = { &frame_mesh, &guess_tape.positions[tape_index], theme().guess, theme().lime,
                            show_collisions ? colliding_mask(guess_tape, tape_index, guess_tape.positions[tape_index].rows())
                                            : std::vector<bool>{},
                            &g_viewer.live_surface, surface_on, edges_on, particles_on };
        if (show_guess && show_stress) layers[n - 1].tri_shade = &guess_shade;

        // Re-pose any animated collider to this frame — same reason as frame_mesh above.
        std::vector<Collider> frame_colliders = world.colliders;
        for (Collider& c : frame_colliders)
        {
            if (c.animated && c.anim_id >= 0 && c.anim_id < (int)world.animations.size())
                apply_collider_at_step(c, world.animations[c.anim_id], track_substeps, state);
            else if (c.type == ColliderType::Skinned && c.skinned_id >= 0 && c.skinned_id < (int)world.skinned_meshes.size())
                world.stamp_skinned_body(c.skinned_id, track_substeps, state); // writes the shared SkinnedState draw_collider reads
        }

        static const std::vector<Collider> kNoColliders;
        draw_scene_layers(layers, n, show_colliders ? frame_colliders : kNoColliders, world, collider_time);
        EndMode3D();

        DrawText(TextFormat("Frame %d / %d   t = %.3fs%s",
                             current_frame + 1, n_frames, sim_time, paused ? "  (paused)" : ""),
                 10, 10, 20, theme().text_hi);
        DrawFPS(10, 40);
        if (show_stress)
            DrawText(TextFormat("Stress view: strain ||F - R|| 0 (green) .. %.3g (red, run 99th pct)", strain_max), 120, 40, 16, theme().text);
        const int help_box_bottom = draw_help_box(GetScreenWidth(), target != nullptr, has_stress, has_body);
        int grad_panel_h = 0; // forward-only: no gradient panel, graphs start right under the frame counter
        if (has_backward)
        {
            draw_fd_results_panel(GetScreenWidth(), help_box_bottom + 10, backward->fd_results,
                                  backward->grad.dphi_dk.front().first, backward->grad.dphi_dk.front().second);
            grad_panel_h = draw_gradient_panel(10, 70, backward->grad);
        }

        // Stacked residual graphs, one per solve (target forward, guess forward, backward adjoint; forward-only
        // shows just the single forward one), sharing the same x-axis (trajectory progress) and the same red
        // marker tracking the current playback frame.
        {
            constexpr float kGraphX = 10.0f, kGraphW = 360.0f, kGraphH = 100.0f, kGraphGap = 8.0f;
            const float graph_y0 = 70.0f + (has_backward ? (float)grad_panel_h + 10.0f : 0.0f);
            const double progress = (n_frames > 1) ? (double)current_frame / (double)(n_frames - 1) : 0.0;
            int n_graphs = 0;
            const auto graph_rect = [&] { return Rectangle{ kGraphX, graph_y0 + (float)n_graphs++ * (kGraphH + kGraphGap), kGraphW, kGraphH }; };

            if (has_backward)
                draw_residual_graph(graph_rect(),
                                    TextFormat("Target Forward (%s)", residual_metric_name(residual_metric)),
                                    target_series, theme().orange, progress, target_rho);
            draw_residual_graph(graph_rect(),
                                TextFormat("%s (%s)", has_backward ? "Guess Forward" : "Forward", residual_metric_name(residual_metric)),
                                guess_series, theme().guess, progress, guess_rho);
            if (has_backward)
                draw_residual_graph(graph_rect(), "Backward Adjoint Residual", residuals.backward_adjoint, theme().blue, progress);

            // Contact counts for the currently-displayed frame. contacts/unresolved_contacts are
            // sized n_steps (one shorter than positions: no entry for the initial frame), same
            // bounds-check as colliding_mask() above.
            const bool stats_in_range = tape_index >= 0 && tape_index < (int)guess_tape.contacts.size();
            const int  contacts_this_frame   = stats_in_range ? (int)guess_tape.contacts[tape_index].size() : 0;
            const int  unresolved_this_frame = stats_in_range && !guess_tape.unresolved_contacts.empty() ? guess_tape.unresolved_contacts[tape_index] : 0;
            if (!guess_tape.unresolved_contacts.empty()) // empty = the run did not compute it
                draw_contact_stats_panel((int)kGraphX, (int)(graph_y0 + (float)n_graphs * (kGraphH + kGraphGap)),
                                          contacts_this_frame, unresolved_this_frame);
        }

        draw_timing_panel(GetScreenWidth() - 10, (int)timeline_rect.y - 8, forward_timing);

        // Timeline scrub slider — purely a display/seek control over current_frame; doesn't touch
        // `paused`, so playback keeps running (or stays stopped) exactly as it was before a drag.
        {
            float slider_frame = (float)current_frame;
            if (GuiSlider(timeline_rect, nullptr, TextFormat("%d / %d", current_frame + 1, n_frames),
                          &slider_frame, 0.0f, (float)(n_frames - 1)))
                current_frame = std::clamp((int)std::lround(slider_frame), 0, n_frames - 1);
        }

        const Rectangle back_button_rect = { 10.0f, (float)GetScreenHeight() - 40.0f, 170.0f, 30.0f };
        if (GuiButton(back_button_rect, "Back to Setup")) back_to_config = true;

        const Rectangle quit_button_rect = { 190.0f, (float)GetScreenHeight() - 40.0f, 90.0f, 30.0f };
        if (GuiButton(quit_button_rect, "Quit")) quit_clicked = true;

        // --- on-demand FD check panel: same widget as the config screen's, offered again here ---
        const Rectangle fd_toggle_rect = { 290.0f, (float)GetScreenHeight() - 40.0f, 130.0f, 30.0f };
        if (has_backward && GuiButton(fd_toggle_rect, fd_panel_open ? "FD Check ^" : "FD Check v"))
        {
            fd_panel_open = !fd_panel_open;
            if (fd_panel_open) render_panel_open = false;
        }

        const Rectangle render_toggle_rect = { render_toggle_x, (float)GetScreenHeight() - 40.0f, 110.0f, 30.0f };
        if (GuiButton(render_toggle_rect, render_panel_open ? "Render ^" : "Render v"))
        {
            render_panel_open = !render_panel_open;
            if (render_panel_open) fd_panel_open = false;
        }

        if (render_panel_open)
        {
            DrawRectangleRec(render_panel_rect, theme().panel_fill);
            DrawRectangleLinesEx(render_panel_rect, 1.0f, theme().border);
            DrawText("Render style", (int)render_panel_rect.x + 8, (int)render_panel_rect.y + 6, 16, theme().text_hi);

            float y = render_panel_rect.y + 6.0f + 20.0f;
            const float x = render_panel_rect.x + 8.0f;

            // label | slider | typed box; both inputs write the same value, clamped to [lo, hi].
            const auto style_row = [&](int idx, const char* name, float* v, float lo, float hi, int decimals)
            {
                GuiLabel({ x, y, 110.0f, 22.0f }, name);
                GuiSlider({ x + 118.0f, y, 210.0f, 22.0f }, nullptr, nullptr, v, lo, hi);
                Real boxed = (Real)*v;
                PanelCursor::value_box({ x + 336.0f, y, 108.0f, 22.0f }, &boxed, render_buf[idx], render_edit[idx], decimals);
                *v = std::clamp((float)boxed, lo, hi);
                y += 28.0f;
            };

            RenderStyle& rs = g_render_style;
            style_row(0, "Sphere radius",   &rs.particle_radius, RenderStyle::kMinRadius,  RenderStyle::kMaxRadius,  4);
            style_row(1, "Sphere outline",  &rs.outline_width,   RenderStyle::kMinOutline, RenderStyle::kMaxOutline, 4);
            float sides = (float)rs.sides;
            style_row(2, "Sphere sides",    &sides,              (float)RenderStyle::kMinSides, (float)RenderStyle::kMaxSides, 0);
            rs.sides = (int)std::lround(sides);
            style_row(3, "Edge thickness",  &rs.edge_width,      RenderStyle::kMinEdge,    RenderStyle::kMaxEdge,    4);

            // Skinned body shading: smooth across edges flatter than the angle, crease the sharper ones.
            GuiCheckBox({ x, y, 22.0f, 22.0f }, "Body auto smooth", &rs.auto_smooth);
            y += 28.0f;
            if (!rs.auto_smooth) GuiDisable();
            style_row(4, "Smooth angle",    &rs.smooth_angle,    RenderStyle::kMinSmoothAngle, RenderStyle::kMaxSmoothAngle, 1);
            GuiEnable();
        }

        // Detected here but run after EndDrawing() below — run_fd_check pumps its own
        // BeginDrawing/EndDrawing internally, and raylib doesn't support nesting those.
        // Results are shown in the top-right panel (draw_fd_results_panel above), so this one has a
        // fixed height and sits just above the timeline instead of growing over it.
        bool fd_run_requested = false;
        if (has_backward && fd_panel_open)
        {
            const GradientSummary& grad = backward->grad;
            const FDCheckCache& fd_results = backward->fd_results;
            constexpr float kFdPanelW = 400.0f;
            const float panel_h = 6.0f + 20.0f + 32.0f + 8.0f + 30.0f + 8.0f;
            const Rectangle panel_rect = { fd_toggle_rect.x, timeline_rect.y - panel_h - 8.0f, kFdPanelW, panel_h };

            DrawRectangleRec(panel_rect, theme().panel_fill);
            DrawRectangleLinesEx(panel_rect, 1.0f, theme().border);

            float y = panel_rect.y + 6.0f;
            DrawText(TextFormat("FD Check (%s)", grad.dphi_dk.front().first.c_str()), (int)panel_rect.x + 8, (int)y, 16, theme().text_hi);
            y += 20.0f;

            const Rectangle row_rect = { panel_rect.x + 8.0f, y, panel_rect.width - 16.0f, 32.0f };
            draw_fd_epsilon_row(row_rect, fd_selected);
            y += 32.0f + 8.0f;

            // Already-checked epsilons are skipped by run_fd_check, so only count the new ones.
            int n_new = 0;
            for (int i = 0; i < 9; ++i)
                if (fd_selected[i] && !fd_results[i]) ++n_new;

            const Rectangle run_rect = { panel_rect.x + 8.0f, y, panel_rect.width - 16.0f, 30.0f };
            if (n_new == 0) GuiDisable();
            if (GuiButton(run_rect, n_new > 0 ? TextFormat("Run (%d new)", n_new) : "Run (selected already computed)"))
                fd_run_requested = true;
            GuiEnable();
        }

        draw_recorder_overlay(GetScreenWidth(), GetScreenHeight());
        capture_recording_frame(g_recorder);

        EndDrawing();

        if (fd_run_requested) backward->run_fd_check(fd_selected);
    }

    // quit_clicked closes exactly like the window's X button (return false) — main() already
    // treats a false return from viewer_interactive_playback as "quit".
    return back_to_config;
}

// ----------------
//  --ply-run SETUP
// ----------------

namespace
{
// Per-screen widget state of viewer_show_ply_config (spinner edit flags, float box text).
struct PlyUiState
{
    bool e_start = false, e_frames = false, e_win = false, e_sub = false, e_iters = false, e_anderson = false;
    FloatTextState tol{ 0, 8 }, ks{ 0 }, kh{ 0 }, kb{ 0, 3 }, mass{ 0, 3 }, mu{ 0 }, thick{ 0, 4 }, margin{ 0, 4 }, d0{ 0, 3 }, wmin{ 0, 3 };
};

// Steps through `list` by `dir` (wrapping); an entry not in the list goes to the first one.
void step_choice(std::string& value, const std::vector<std::string>& list, int dir)
{
    if (list.empty()) { value.clear(); return; }
    const auto it = std::find(list.begin(), list.end(), value);
    const int i = it == list.end() ? 0 : (int)(it - list.begin()) + dir;
    value = list[(i % (int)list.size() + (int)list.size()) % (int)list.size()];
}

// The panel rows; also run with cur.measuring = true to get the content height. Returns the error that blocks Run ("" = none).
std::string draw_ply_fields(PanelCursor& cur, PlyRunConfig& cfg, const PlyData& data, PlyUiState& st,
                            const std::vector<std::string>& takes, const std::vector<std::string>& garments)
{
    bool prev = false, next = false;
    cur.section("Data");
    cur.label(TextFormat("Take: %s", cfg.take.empty() ? "(none in edo_data)" : cfg.take.c_str()));
    cur.button_pair("< Prev take", "Next take >", prev, next);
    if (prev || next) { step_choice(cfg.take, takes, next ? 1 : -1); cfg.garment.clear(); }
    prev = next = false;
    cur.label(TextFormat("Garment: %s", cfg.garment.empty() ? "(none)" : cfg.garment.c_str()));
    cur.button_pair("< Prev garment", "Next garment >", prev, next);
    if (prev || next) step_choice(cfg.garment, garments, next ? 1 : -1);
    if (!data.error.empty()) { cur.warning(data.error.c_str()); return data.error; }
    cur.label(TextFormat("%d vertices, %d quads, %d frames", (int)data.rest.verts.size(), (int)data.rest.quads.size(), (int)data.pc2.frames.size()));
    cur.label(TextFormat("body: %d frames at 60 fps", data.body_frames));

    cur.section("Window (PC2 frames, 30 fps)");
    cur.int_spinner("Velocity Window", &cfg.vel_window, 1, 4, &st.e_win);
    cur.int_spinner("Frames", &cfg.n_frames, 1, 10000, &st.e_frames);
    const int hi = cfg.max_start((int)data.pc2.frames.size(), data.body_frames);
    if (hi < cfg.vel_window) { cur.warning("too many frames for this take"); return "too many frames"; }
    cfg.start_frame = std::clamp(cfg.start_frame, cfg.vel_window, hi); // the spinner clamps only on its own edits
    cur.int_spinner("Start Frame", &cfg.start_frame, cfg.vel_window, hi, &st.e_start);
    cur.label(TextFormat("frames %d..%d = %.2f s, body %d..%d", cfg.start_frame, cfg.start_frame + cfg.n_frames, cfg.n_frames / 30.0,
                         2 * cfg.start_frame, 2 * (cfg.start_frame + cfg.n_frames)));

    cur.section("Solver");
    cur.label("FPS 60 (fixed by the body track)");
    cur.int_spinner("Substeps", &cfg.substeps, 1, 20, &st.e_sub);
    cur.int_spinner("Iterations (cap)", &cfg.n_iters, 1, 5000, &st.e_iters);
    cur.float_box("Tolerance (0 off)", &cfg.tol, st.tol.buf, st.tol.edit, 8);
    cur.int_spinner("Anderson m", &cfg.anderson_m, 0, 10, &st.e_anderson);

    cur.section("Cloth");
    cur.float_box("k Stretch", &cfg.k.stretch, st.ks.buf, st.ks.edit);
    cur.float_box("k Shear", &cfg.k.shear, st.kh.buf, st.kh.edit);
    cur.float_box("k Bend", &cfg.k.bend, st.kb.buf, st.kb.edit, 3);
    cur.float_box("Total Mass (kg)", &cfg.m_tot, st.mass.buf, st.mass.edit, 3);
    cur.checkbox_field("Scale Rest Lengths", &cfg.scale_rest);
    if (cfg.scale_rest) cur.label(TextFormat("stretch %.3f  shear %.3f  bend %.3f", kPlyRestScale.stretch, kPlyRestScale.shear, kPlyRestScale.bend));

    cur.section("Contact (Gap model)");
    cur.float_box("Friction mu", &cfg.mu, st.mu.buf, st.mu.edit);
    cur.float_box("Thickness (m)", &cfg.thickness, st.thick.buf, st.thick.edit, 4);
    cur.float_box("Margin (m)", &cfg.margin, st.margin.buf, st.margin.edit, 4);
    cur.checkbox_field("Push Out at Start", &cfg.push_out);

    cur.section("Loss (PC2 frames only)");
    {
        const Rectangle r = cur.row();
        int active = (int)cfg.loss;
        if (!cur.measuring) GuiToggleGroup({ r.x, r.y, r.width / 2 - 2, r.height }, "Plain;Hole weighted", &active);
        cfg.loss = (PlyLoss)active;
    }
    if (cfg.loss == PlyLoss::HoleWeighted)
    {
        cur.float_box("Full weight from (m)", &cfg.hole_d0, st.d0.buf, st.d0.edit, 3);
        cur.float_box("Weight on a hole", &cfg.hole_w_min, st.wmin.buf, st.wmin.edit, 3);
        if (cfg.hole_d0 <= 0.0 || cfg.hole_w_min < 0.0 || cfg.hole_w_min > 1.0) { cur.warning("need d0 > 0 and 0 <= weight <= 1"); return "loss weights"; }
        const RealVecX w = hole_weights(data.hole_dist, cfg.hole_d0, cfg.hole_w_min);
        cur.label(TextFormat("%.1f%% of vertices below weight 1", 100.0 * (w.array() < 1.0).cast<double>().mean()));
    }
    if (cfg.m_tot <= 0.0) { cur.warning("Total Mass must be > 0"); return "mass"; }
    return "";
}
} // namespace

bool viewer_show_ply_config(PlyRunConfig& cfg, PlyData& data)
{
    ASSERT(g_viewer.open, "viewer_show_ply_config: viewer_open() was not called");
    g_viewer.assets = nullptr;
    namespace fs = std::filesystem;

    constexpr float kPanelWidth = 360.0f;
    constexpr float kFooterH    = 90.0f;
    constexpr int   kSSAA       = 2;
    const int viewport_w = std::max(1, GetScreenWidth() - (int)kPanelWidth), viewport_h = std::max(1, GetScreenHeight());
    RenderTexture2D viewport_rt = LoadRenderTexture(viewport_w * kSSAA, viewport_h * kSSAA);
    SetTextureFilter(viewport_rt.texture, TEXTURE_FILTER_BILINEAR);

    const std::vector<std::string> takes = list_ply_takes();
    if (std::find(takes.begin(), takes.end(), cfg.take) == takes.end()) step_choice(cfg.take, takes, 0);

    PlyUiState st;
    Vector2 scroll = { 0, 0 };
    bool viewport_capture = false;
    std::string loaded_key; // data.key the preview mesh / camera were set up for
    SimMesh preview_mesh;
    char name[64] = "ply_run";
    bool name_edit = false, load_open = false;
    std::vector<std::string> files;
    std::string items, status;
    int list_scroll = 0, list_active = -1;
    bool run_clicked = false, quit_clicked = false;

    while (!WindowShouldClose() && !run_clicked && !quit_clicked)
    {
        const std::vector<std::string> garments = list_ply_garments(cfg.take);
        if (std::find(garments.begin(), garments.end(), cfg.garment) == garments.end()) step_choice(cfg.garment, garments, 0);
        load_ply_data(cfg, data);
        if (data.key != loaded_key)
        {
            loaded_key = data.key;
            preview_mesh = data.error.empty() ? quad_cloth(data.rest, cfg.k, 1.0).mesh : SimMesh{};
            if (data.error.empty()) frame_orbit_on_skinned(g_viewer.orbit, data.world.collision);
        }

        const Vector2 mouse = GetMousePosition();
        const bool over_viewport = mouse.x >= kPanelWidth && !load_open;
        const bool any_down = IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) viewport_capture = over_viewport;
        else if (!any_down) viewport_capture = over_viewport;
        if (viewport_capture) update_orbit_camera(g_viewer.orbit, g_viewer.camera);

        poll_theme_hotkey();
        BeginTextureMode(viewport_rt);
            ClearBackground(theme().background);
            BeginMode3D(g_viewer.camera);
                draw_axes(kAxisLength, g_viewer.camera);
                if (data.error.empty())
                {
                    const int k = std::clamp(cfg.start_frame, 0, (int)data.pc2.frames.size() - 1);
                    CollisionWorld& w = data.world.collision;
                    w.stamp_skinned_body(0, 1, std::min(2 * k, data.body_frames - 1)); // the pose draw_collider reads
                    SceneLayer layer = { &preview_mesh, &data.pc2.frames[k], theme().orange, theme().magenta, {},
                                         &g_viewer.reference_surface, true, true, false };
                    draw_scene_layers(&layer, 1, w.colliders, w, (float)(2 * k / kColliderAnimFPS));
                }
            EndMode3D();
        EndTextureMode();

        BeginDrawing();
            ClearBackground(theme().background);
            DrawTexturePro(viewport_rt.texture, { 0, 0, (float)(viewport_w * kSSAA), -(float)(viewport_h * kSSAA) },
                           { kPanelWidth, 0, (float)viewport_w, (float)viewport_h }, { 0, 0 }, 0.0f, WHITE);
            draw_view_axes_gizmo(g_viewer.camera, { kPanelWidth + viewport_w - 60.0f, 60.0f });

            if (load_open) GuiLock();
            const float scroll_area_h = (float)GetScreenHeight() - kFooterH;
            PanelCursor measure;
            measure.measuring = true;
            PlyRunConfig scratch = cfg; // the measuring pass must not apply clicks
            draw_ply_fields(measure, scratch, data, st, takes, garments);
            Rectangle view;
            GuiScrollPanel({ 0, 0, kPanelWidth, scroll_area_h }, nullptr, { 0, 0, kPanelWidth - 16.0f, measure.y }, &scroll, &view);
            std::string blocking;
            BeginScissorMode((int)view.x, (int)view.y, (int)view.width, (int)view.height);
                PanelCursor cur;
                cur.view = view;
                cur.scroll = scroll;
                blocking = draw_ply_fields(cur, cfg, data, st, takes, garments);
            EndScissorMode();

            const float row_h = (kFooterH - 24.0f) / 2.0f, row1_y = scroll_area_h + 8.0f, row2_y = row1_y + row_h + 8.0f;
            quit_clicked = GuiButton({ 8.0f, row2_y, 90.0f, row_h }, "Quit");
            if (GuiButton({ 106.0f, row2_y, 130.0f, row_h }, kPalettes[g_theme_index].name)) set_theme(g_theme_index + 1);
            run_clicked = GuiButton({ 244.0f, row2_y, kPanelWidth - 252.0f, row_h }, "Run") && blocking.empty();

            const Rectangle name_rect = { 8.0f, row1_y, kPanelWidth - 16.0f - 2 * 70.0f - 16.0f, row_h };
            if (GuiTextBox(name_rect, name, (int)sizeof(name), name_edit)) name_edit = !name_edit;
            if (GuiButton({ name_rect.x + name_rect.width + 8.0f, row1_y, 70.0f, row_h }, "Save") && name[0])
            {
                const fs::path p = fs::path(CONFIGS_DIR_DEFAULT) / (std::string(name) + ".plyrun");
                status = save_ply_run(p, cfg) ? "saved " + p.filename().string() : "save FAILED";
            }
            if (GuiButton({ name_rect.x + name_rect.width + 86.0f, row1_y, 70.0f, row_h }, "Load"))
            {
                files.clear();
                std::error_code ec;
                for (const auto& e : fs::directory_iterator(CONFIGS_DIR_DEFAULT, ec))
                    if (e.is_regular_file() && e.path().extension() == ".plyrun") files.push_back(e.path().stem().string());
                std::sort(files.begin(), files.end());
                items.clear();
                for (const std::string& f : files) items += (items.empty() ? "" : ";") + f;
                list_scroll = 0;
                list_active = -1;
                load_open = true;
            }
            if (!status.empty()) GuiLabel({ 8.0f, scroll_area_h - 20.0f, kPanelWidth - 16.0f, 20.0f }, status.c_str());
            if (load_open)
            {
                GuiUnlock();
                const Rectangle box = { kPanelWidth + 40.0f, 40.0f, 300.0f, 360.0f };
                DrawRectangleRec(box, theme().panel);
                GuiLabel({ box.x + 8, box.y + 4, box.width - 16, 24 }, files.empty() ? "No saved .plyrun files" : "Click one to load");
                GuiListView({ box.x + 8, box.y + 32, box.width - 16, box.height - 80 }, items.c_str(), &list_scroll, &list_active);
                if (GuiButton({ box.x + 8, box.y + box.height - 40, box.width - 16, 32 }, "Cancel")) load_open = false;
                else if (list_active >= 0 && list_active < (int)files.size())
                {
                    load_open = false;
                    const std::string f = files[list_active];
                    status = load_ply_run(fs::path(CONFIGS_DIR_DEFAULT) / (f + ".plyrun"), cfg) ? "loaded " + f : "load FAILED";
                    std::snprintf(name, sizeof(name), "%s", f.c_str());
                }
            }
        EndDrawing();
    }
    UnloadRenderTexture(viewport_rt);
    return run_clicked;
}
