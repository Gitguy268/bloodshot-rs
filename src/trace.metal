// The path tracer of trace.rs for Apple GPUs. Keep the two in step: tests/cli.rs compares their pictures.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Params { uint w, h, row, first, count, moments, lights, bounces, seed, sky_visible, glass; float clamp; packed_float3 fog_lo; float fog_s; packed_uint3 fog_n; float most, thick, fire; packed_float3 fog_color; uint dome_w, dome_h; };
struct Moment { packed_float3 eye, right, up, ahead, sky, sky_top; float tan, lens, focus; };
struct Light { packed_float3 at, a, b, n, e; float r; uint kind, visible; };
struct Material { packed_float3 color, color2, glow; float scale, metal, rough, ior, glass, thin, coat, coat_rough, bump; uint pattern, image, w, h; };
struct Instance { packed_float3 inv[3]; uint tri, mat; };
struct Tri { packed_float3 p[3], n[3]; packed_float2 uv[3]; };
struct Dot { packed_float3 c; float a; packed_float3 albedo, n, p; float m1, m2; };
struct Hit { float t; uint inst, tri; float2 uv; };

static uint hash(uint x) { x ^= x >> 16; x *= 0x85ebca6b; x ^= x >> 13; x *= 0xc2b2ae35; return x ^ x >> 16; }
static uint scramble(uint x, uint seed) {
    x = reverse_bits(x) + seed;
    x ^= x * 0x6c50b47c; x ^= x * 0xb82f1e52; x ^= x * 0xc7afe638; x ^= x * 0x8d22f6e6;
    return reverse_bits(x);
}
struct Dice {
    uint i, seed, dim;
    float2 two() {
        dim += 1;
        uint s = hash(seed ^ dim * 0x9e3779b1), k = scramble(i, s), x = reverse_bits(k);
        k ^= k >> 16; k ^= k >> 8 & 0x00ff00ff; k ^= k >> 4 & 0x0f0f0f0f; k ^= k >> 2 & 0x33333333; k ^= k >> 1 & 0x55555555;
        return float2(scramble(x, hash(s ^ 1)) >> 8, scramble(reverse_bits(k), hash(s ^ 2)) >> 8) / 16777216.0;
    }
};

static float next(thread uint &roll) { roll = roll * 747796405u + 2891336453u; return float(hash(roll) >> 8) / 16777216.0; }

static uint pcg(uint v) { v = v * 747796405u + 2891336453u; v = (v ^ (v >> ((v >> 28) + 4))) * 277803737u; return v >> 22 ^ v; }
static float knot(uint i, uint seed) { return float(pcg(seed ^ i) >> 8) / 8388608.0 - 1.0; }
static float sheet(uint h, float3 t, uint seed) {
    float a = mix(knot(h, seed), knot(h + 0x9e3779b1u, seed), t.x);
    h += 0x85ebca77u;
    return mix(a, mix(knot(h, seed), knot(h + 0x9e3779b1u, seed), t.x), t.y);
}
static float fbm(float3 p, uint seed, uint count) {
    float sum = 0, weight = 0, amp = 1;
    for (uint i = 0; i < count; i++) {
        float3 cell = floor(p), f = p - cell, t = f * f * f * (f * (f * 6 - 15) + 10);
        uint3 k = uint3(int3(cell));
        uint h = k.x * 0x9e3779b1u + k.y * 0x85ebca77u + k.z * 0xc2b2ae3du;
        sum += amp * mix(sheet(h, t, seed), sheet(h + 0xc2b2ae3du, t, seed), t.z);
        weight += amp; amp *= 0.5; p *= 2;
    }
    return sum / weight;
}

static float3x3 frame(float3 n) {
    float s = copysign(1.0f, n.z), a = -1 / (s + n.z), b = n.x * n.y * a;
    return float3x3(float3(1 + s * n.x * n.x * a, s * b, -s * n.x), float3(b, s + n.y * n.y * a, -n.y), n);
}
static float3 cols(const device packed_float3 *m, float3 v) { return float3(m[0]) * v.x + float3(m[1]) * v.y + float3(m[2]) * v.z; }

static float ggx_d(float3 h, float a) { float k = dot(h.xy, h.xy) / (a * a) + h.z * h.z; return 1 / (M_PI_F * a * a * k * k); }
static float lambda(float c, float a) { float c2 = c * c; return (sqrt(1 + a * a * (1 - c2) / max(c2, 1e-12f)) - 1) * 0.5; }
static float3 ggx_sample(float3 o, float a, float2 u) {
    float3 w = normalize(float3(a * o.xy, o.z));
    float z = (1 - u.y) * (1 + w.z) - w.z, s = sqrt(max(1 - z * z, 0.0f)), cs, sn = sincos(2 * M_PI_F * u.x, cs);
    float3 h = float3(s * cs, s * sn, z) + w;
    return normalize(float3(a * h.xy, max(h.z, 1e-6f)));
}
static float ggx_pdf(float3 o, float3 h, float a) { return ggx_d(h, a) / (1 + lambda(o.z, a)) / (4 * o.z); }
static float pow5(float x) { x = saturate(x); return x * x * x * x * x; }
static float3 schlick(float3 f0, float c) { return f0 + (1 - f0) * pow5(1 - c); }
static float fresnel(float c, float eta) {
    float s2 = (1 - c * c) / (eta * eta);
    if (s2 >= 1) return 1;
    float t = sqrt(1 - s2), a = (c - eta * t) / (c + eta * t), b = (eta * c - t) / (eta * c + t);
    return (a * a + b * b) * 0.5;
}
constant uint LUT = 24;
static float2 energy(const device packed_float2 *lut, float c, float rough) {
    float2 p = saturate(float2(c, rough)) * (LUT - 1);
    uint2 i = min(uint2(p), LUT - 2);
    float2 f = p - float2(i);
    const device packed_float2 *t = lut + i.y * LUT + i.x;
    return mix(mix(float2(t[0]), float2(t[1]), f.x), mix(float2(t[LUT]), float2(t[LUT + 1]), f.x), f.y);
}
static float alpha(float rough) { return max(rough * rough, 0.0015f); }
static float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

struct Surface {
    float3 f0, boost, diffuse, pick;
    float a, coat, ca, under, thin;
    Surface(const device Material &m, const device packed_float2 *lut, float3 color, float3 o) {
        float r = (m.ior - 1) / (m.ior + 1);
        f0 = mix(float3(r * r), color, m.metal);
        float2 e = energy(lut, o.z, m.rough), ce = energy(lut, o.z, m.coat_rough);
        float shine = m.coat * (0.04 * ce.x + ce.y), whole = max(e.x + e.y, 0.05f);
        under = 1 - shine;
        boost = 1 + f0 * (1 - whole) / whole;
        float3 spec = (f0 * e.x + e.y) * boost;
        diffuse = color * (1 - m.metal) * max(1 - spec, 0.0f);
        pick = float3(shine, lum(spec) * under, lum(diffuse) * under);
        pick /= max(pick.x + pick.y + pick.z, 1e-9f);
        a = alpha(m.rough); coat = m.coat; ca = alpha(m.coat_rough); thin = m.thin;
    }
    /// Reflected share times cosine, and the density of `sample` in w.
    float4 eval(float3 o, float3 i) const {
        if (o.z > 0 && i.z < 0 && thin > 0) { float c = -i.z * thin / M_PI_F; return float4(diffuse * under * c, pick.z * c); }
        if (i.z <= 0 || o.z <= 0) return 0;
        float3 h = normalize(o + i);
        float c = dot(o, h);
        float4 v = float4(schlick(f0, c) * boost * lobe(o, i, h, a) * under + diffuse * under * (1 - thin) * i.z / M_PI_F, pick.y * ggx_pdf(o, h, a) + pick.z * (1 - thin) * i.z / M_PI_F);
        if (coat > 0) v += float4(float3(coat * schlick(0.04, c).x * lobe(o, i, h, ca)), pick.x * ggx_pdf(o, h, ca));
        return v;
    }
    static float lobe(float3 o, float3 i, float3 h, float a) { return ggx_d(h, a) / (1 + lambda(o.z, a) + lambda(i.z, a)) / (4 * o.z); }
    float3 sample(float3 o, float part, float2 u) const {
        if (part >= pick.x + pick.y) { float cs, sn = sincos(2 * M_PI_F * u.y, cs), r = sqrt(u.x), z = sqrt(max(1 - u.x, 0.0f)); return float3(r * cs, r * sn, part - pick.x - pick.y < thin * pick.z ? -z : z); }
        float3 h = ggx_sample(o, part < pick.x ? ca : a, u);
        return 2 * dot(o, h) * h - o;
    }
};

/// Distance to the light, or -1.
static float light_hit(const device Light &l, float3 o, float3 d) {
    float3 v = float3(l.at) - o;
    if (l.kind == 0) {
        float3 n = l.n, a = l.a, b = l.b;
        float c = dot(d, n);
        if (c > -1e-6) return -1;
        float t = dot(v, n) / c;
        float3 q = d * t - v;
        return t > 1e-4 && abs(dot(q, a)) <= dot(a, a) && abs(dot(q, b)) <= dot(b, b) ? t : -1;
    }
    if (l.kind == 1) {
        float b = dot(v, d);
        float3 off = v - d * b;
        float k = l.r * l.r - dot(off, off), t = b - sqrt(max(k, 0.0f));
        return k >= -1e-5 * l.r * l.r && t > 1e-4 ? t : -1;
    }
    return dot(float3(l.at), d) >= l.r ? MAXFLOAT : -1;
}
static float cone_pdf(float sin2) { return 1 / (2 * M_PI_F * sin2 / (1 + sqrt(max(1 - sin2, 0.0f)))); }
static float light_pdf(const device Light &l, float3 p, float3 w, float t) {
    if (l.kind == 0) return t * t / max(-dot(w, float3(l.n)), 1e-6f) / (4 * length(float3(l.a)) * length(float3(l.b)));
    if (l.kind == 1) { float3 v = float3(l.at) - p; return cone_pdf(min(l.r * l.r / dot(v, v), 1.0f)); }
    return cone_pdf(1 - l.r * l.r);
}
static float3 in_cone(float3 axis, float cosine, float2 u) {
    float z = 1 - u.x * (1 - cosine), cs, sn = sincos(2 * M_PI_F * u.y, cs), r = sqrt(max(1 - z * z, 0.0f));
    return normalize(frame(axis) * float3(r * cs, r * sn, z));
}
/// Direction and distance toward a point on the light; a distance of -1 means none.
static float4 light_sample(const device Light &l, float3 p, float2 u) {
    if (l.kind == 0) {
        float3 v = float3(l.at) + float3(l.a) * (2 * u.x - 1) + float3(l.b) * (2 * u.y - 1) - p;
        float d = length(v);
        return float4(v / d, dot(v / d, float3(l.n)) < -1e-6 ? d : -1);
    }
    if (l.kind == 1) {
        float3 v = float3(l.at) - p;
        float d = length(v), s = l.r / d;
        if (d <= l.r * 1.0001) return -1;
        float3 w = in_cone(v / d, sqrt(1 - s * s), u);
        return float4(w, light_hit(l, p, w));
    }
    return float4(in_cone(float3(l.at), l.r, u), MAXFLOAT);
}

struct Scene {
    constant Params &s;
    instance_acceleration_structure early, late;
    const device Moment *moments; const device Light *lights; const device Material *mats; const device Instance *inst;
    const device Tri *tris; const device packed_float2 *lut; const device float4 *images; const device float2 *fog; const device float4 *dome;

    Hit cast(uint m, float3 o, float3 d, float far, bool any) const {
        intersector<triangle_data, instancing> i;
        i.assume_geometry_type(geometry_type::triangle);
        i.force_opacity(forced_opacity::opaque);
        i.accept_any_intersection(any);
        // An instance mask has eight usable bits, so sixteen moments need two scenes.
        auto r = i.intersect(ray(o, d, 0, far), m < 8 ? early : late, 1u << (m & 7));
        return r.type == intersection_type::none ? Hit { -1, 0, 0, 0 } : Hit { r.distance, r.instance_id + (m < 8 ? 0 : first_late()), r.primitive_id, r.triangle_barycentric_coord };
    }
    uint first_late() const { return inst[0].tri; } // The record before the first instance holds the count.
    const device Instance &at(uint i) const { return inst[i + 1]; }

    float3 flat_normal(Hit h) const {
        const device Instance &i = at(h.inst);
        const device Tri &t = tris[i.tri + h.tri];
        return normalize(cols(i.inv, cross(float3(t.p[1]) - float3(t.p[0]), float3(t.p[2]) - float3(t.p[0]))));
    }
    // Smoke, see `Fog` in trace.rs.
    float2 fog_at(float3 p) const {
        uint3 n = s.fog_n;
        float3 g = clamp((p - float3(s.fog_lo)) / s.fog_s, 0.0f, float3(n) - 1.001f);
        uint3 c = uint3(g);
        float3 t = g - float3(c);
        const device float2 *v = fog + (c.z * n.y + c.y) * n.x + c.x;
        uint b = n.x * n.y;
        return mix(mix(mix(v[0], v[1], t.x), mix(v[n.x], v[n.x + 1], t.x), t.y), mix(mix(v[b], v[b + 1], t.x), mix(v[b + n.x], v[b + n.x + 1], t.x), t.y), t.z);
    }
    float2 fog_span(float3 o, float3 d, float far) const {
        float3 k = 1 / select(d, float3(1e-12), abs(d) < 1e-12), lo = s.fog_lo;
        float3 a = (lo - o) * k, b = (lo + (float3(uint3(s.fog_n)) - 1) * s.fog_s - o) * k, x = min(a, b), y = max(a, b);
        return float2(max(0.0f, max3(x.x, x.y, x.z)), min(far, min3(y.x, y.y, y.z)));
    }
    float walk(float3 o, float3 d, float far, thread uint &roll, thread float3 &glow) const {
        float2 e = fog_span(o, d, far);
        float t = e.x;
        glow = 0;
        for (int i = 0; i < 4096; i++) {
            t -= log(1 - next(roll)) / s.most;
            if (!(t < e.y)) break;
            float2 k = fog_at(o + d * t);
            float h = k.y * k.y;
            if (s.fire > 0) glow += float3(h, h * (0.08 + 0.5 * k.y), h * (0.01 + 0.25 * h)) * (s.fire / s.most);
            if (next(roll) * s.most < k.x * s.thick) return t;
        }
        return -1;
    }
    float3 clear(uint m, float3 o, float3 d, float far, thread uint &roll) const {
        float3 k = open(m, o, d, far);
        if (s.fog_n[0] == 0 || all_zero(k)) return k;
        float2 e = fog_span(o, d, far);
        float t = e.x, through = 1;
        for (int i = 0; i < 4096; i++) {
            t -= log(1 - next(roll)) / s.most;
            if (!(t < e.y) || through < 1e-4) break;
            through *= 1 - fog_at(o + d * t).x * s.thick / s.most;
        }
        return k * through;
    }
    float3 open(uint m, float3 o, float3 d, float far) const {
        if (!s.glass) return cast(m, o, d, far, true).t < 0 ? 1 : 0;
        float3 k = 1;
        for (int n = 0; n < 12; n++) {
            Hit h = cast(m, o, d, far, false);
            if (h.t < 0) return k;
            const device Material &mat = mats[at(h.inst).mat];
            float g = mat.glass * (1 - mat.metal), r = (mat.ior - 1) / (mat.ior + 1);
            if (g <= 0) return 0;
            k *= g * (1 - schlick(r * r, abs(dot(flat_normal(h), d))).x) * sqrt(float3(mat.color));
            o += d * (h.t + 1e-4);
            far -= h.t + 1e-4;
            if (far <= 0) return k;
        }
        return 0;
    }
    float3 color(const device Material &m, float3 p, float2 uv) const {
        float3 q = p / m.scale, a = m.color, b = m.color2;
        if (m.pattern == 1) { int3 c = int3(floor(q + 1e-4)); return (c.x + c.y + c.z) & 1 ? b : a; }
        if (m.pattern == 2) return mix(a, b, saturate(0.5 + 0.9 * fbm(q, 11, 5)));
        if (m.pattern == 3) { float t = q.x + 0.35 * fbm(q * 0.7, 5, 3); t -= floor(t); return mix(a, b, saturate(abs(t - 0.5) * 8 - 1.5)); }
        if (m.pattern == 4 && m.w > 0) {
            int2 size = int2(m.w, m.h);
            float2 x = (uv - floor(uv)) * float2(size) - 0.5, i = floor(x), f = x - i;
            int2 lo = clamp(int2(i), 0, size - 1), hi = clamp(int2(i) + 1, 0, size - 1);
            const device float4 *t = images + m.image;
            return a * mix(mix(t[lo.y * size.x + lo.x], t[lo.y * size.x + hi.x], f.x), mix(t[hi.y * size.x + lo.x], t[hi.y * size.x + hi.x], f.x), f.y).rgb;
        }
        return a;
    }
    float3 sky(uint m, float3 d) const {
        if (s.dome_w) {
            int w = s.dome_w, h = s.dome_h;
            float x = fract(atan2(d.x, d.z) / (2 * M_PI_F) + 1) * w - 0.5, y = clamp(sqrt(asin(saturate(d.y)) / M_PI_2_F) * h - 0.5f, 0.0f, h - 1.0f);
            int i = int(floor(x)), a = (i + w) % w, b = (i + 1) % w, j = int(y), k = min(j + 1, h - 1);
            float2 f = float2(x - i, y - j);
            return mix(mix(dome[j * w + a], dome[j * w + b], f.x), mix(dome[k * w + a], dome[k * w + b], f.x), f.y).rgb;
        }
        return mix(float3(moments[m].sky), float3(moments[m].sky_top), sqrt(saturate(d.y)));
    }
    float3 fit(float3 v, uint depth) const {
        float top = max3(v.x, v.y, v.z);
        // Tested by its bits, so that fast math cannot remove the check.
        if ((as_type<uint>(top) & 0x7f800000) == 0x7f800000) return 0;
        return s.clamp > 0 && depth > 0 && top > s.clamp ? v * (s.clamp / top) : v;
    }

    void path(uint m, float3 o, float3 d, thread Dice &dice, thread float4 &light, thread float3 &albedo, thread float3 &normal, thread float3 &place) const {
        float3 sum = 0, k = 1;
        float solid = 1, last = -1, last_share = 1;
        bool lit = false, twice = false;
        albedo = 1; normal = 0; place = o + d * 1e4;
        const device Light *ls = lights + m * s.lights;
        uint roll = hash(dice.seed ^ dice.i * 0x9e3779b1);
        for (uint depth = 0; depth <= s.bounces; depth++) {
            Hit h = cast(m, o, d, INFINITY, false);
            float best = -1; uint which = 0;
            for (uint i = 0; i < s.lights; i++) {
                if (depth == 0 && !ls[i].visible) continue;
                float t = light_hit(ls[i], o, d);
                if (t < 0 || (h.t >= 0 && t >= h.t) || (best >= 0 && t >= best)) continue;
                best = t; which = i;
            }
            if (s.fog_n[0] > 0) {
                float3 glow;
                float t = walk(o, d, min(h.t < 0 ? MAXFLOAT : h.t, best < 0 ? MAXFLOAT : best), roll, glow);
                if (!all_zero(glow)) {
                    sum += fit(k * glow, depth);
                    if (depth == 0 && t < 0 && h.t < 0 && best < 0 && !s.sky_visible) { solid = min(glow.x, 1.0f); break; }
                }
                if (t >= 0) {
                    float3 p = o + d * t;
                    if (depth == 0 && h.t >= 0) {
                        const device Instance &inst = at(h.inst);
                        const device Material &mat = mats[inst.mat];
                        const device Tri &tri = tris[inst.tri + h.tri];
                        float3 b = float3(1 - h.uv.x - h.uv.y, h.uv);
                        albedo = mat.glass * (1 - mat.metal) > 0.5 ? float3(1) : color(mat, float3(tri.p[0]) * b.x + float3(tri.p[1]) * b.y + float3(tri.p[2]) * b.z, float2(tri.uv[0]) * b.x + float2(tri.uv[1]) * b.y + float2(tri.uv[2]) * b.z);
                        normal = normalize(cols(inst.inv, float3(tri.n[0]) * b.x + float3(tri.n[1]) * b.y + float3(tri.n[2]) * b.z));
                        if (dot(normal, d) > 0) normal = -normal;
                        place = o + d * h.t;
                    }
                    if (depth == s.bounces) break;
                    k *= float3(s.fog_color);
                    float pdf = 0.25 / M_PI_F, share = 1.0 / s.lights;
                    uint one = min(uint(dice.two().x * s.lights), max(s.lights, 1u) - 1);
                    if (s.lights > 0) {
                        float4 l = light_sample(ls[one], p, dice.two());
                        if (l.w >= 0) {
                            float q = light_pdf(ls[one], p, l.xyz, l.w) * share;
                            sum += fit(k * pdf * float3(ls[one].e) * clear(m, p, l.xyz, l.w == MAXFLOAT ? MAXFLOAT : l.w * 0.9999, roll) * q / (q * q + pdf * pdf), max(depth, 1u));
                        }
                    }
                    lit = true; twice = false;
                    float2 u = dice.two();
                    float z = 1 - 2 * u.x, r = sqrt(max(1 - z * z, 0.0f)), cs, sn = sincos(2 * M_PI_F * u.y, cs);
                    o = p; d = float3(r * cs, r * sn, z); last = pdf; last_share = share;
                    continue;
                }
            }
            if (best >= 0) {
                float w = 1;
                if (last >= 0) { float q = light_pdf(ls[which], o, d, best) * last_share; w = last * last / (last * last + q * q); }
                if (!twice) sum += fit(k * float3(ls[which].e) * w, depth);
                if (best < MAXFLOAT) break;
            }
            if (h.t < 0) {
                if (depth > 0 || s.sky_visible) sum += fit(k * sky(m, d), depth); else if (best < 0) solid = 0;
                break;
            }
            const device Instance &inst = at(h.inst);
            const device Material &mat = mats[inst.mat];
            const device Tri &t = tris[inst.tri + h.tri];
            float3 b = float3(1 - h.uv.x - h.uv.y, h.uv);
            float3 local = float3(t.p[0]) * b.x + float3(t.p[1]) * b.y + float3(t.p[2]) * b.z;
            float2 uv = float2(t.uv[0]) * b.x + float2(t.uv[1]) * b.y + float2(t.uv[2]) * b.z;
            float3 ng = flat_normal(h), n = normalize(cols(inst.inv, float3(t.n[0]) * b.x + float3(t.n[1]) * b.y + float3(t.n[2]) * b.z));
            float3 p = o + d * h.t, out = -d;
            bool front = dot(ng, out) > 0;
            if (!front) ng = -ng;
            if (dot(n, ng) < 0) n = -n;
            if (mat.bump > 0) {
                float3 q = local * (4 / mat.scale);
                float base = fbm(q, 3, 4);
                float3 g = (float3(fbm(q + float3(0.05, 0, 0), 3, 4), fbm(q + float3(0, 0.05, 0), 3, 4), fbm(q + float3(0, 0, 0.05), 3, 4)) - base) / 0.05;
                g = cols(inst.inv, g);
                n = normalize(n - (g - n * dot(g, n)) * (mat.bump * 0.5));
            }
            if (dot(n, out) < 1e-3) n = normalize(ng + out * 1e-3);
            float3 ink = color(mat, local, uv);
            float glass = mat.glass * (1 - mat.metal);
            if (depth == 0) { albedo = glass > 0.5 ? float3(1) : ink; normal = n; place = p; }
            if (any(float3(mat.glow) != 0)) sum += fit(k * float3(mat.glow), depth);
            if (depth == s.bounces) break;
            float eps = 2e-5 * max(1.0f, max3(abs(p.x), abs(p.y), abs(p.z)));
            float3x3 f = frame(n);
            float3 wo = out * f;
            float2 u0 = dice.two(), u = dice.two();
            if (u0.y < glass) {
                float a = mat.rough < 0.03 ? 0 : alpha(mat.rough);
                float3 mic = a == 0 ? float3(0, 0, 1) : ggx_sample(wo, a, u), wi;
                float c = dot(wo, mic), eta = front ? mat.ior : 1 / mat.ior;
                if (u0.x < fresnel(c, eta)) wi = 2 * c * mic - wo;
                else {
                    float x = sqrt(max(1 - (1 - c * c) / (eta * eta), 0.0f));
                    k *= sqrt(ink);
                    twice = twice || lit;
                    wi = mic * (c / eta - x) - wo / eta;
                }
                if (a > 0) { float g = 1 + lambda(wo.z, a); k *= g / (g + lambda(max(abs(wi.z), 1e-4f), a)); }
                d = normalize(f * wi);
                o = p + ng * copysign(eps, dot(d, ng));
                last = -1;
            } else {
                Surface face(mat, lut, ink, wo);
                bool all = depth == 0 && s.lights <= 4;
                float share = all ? 1.0 : 1.0 / s.lights;
                uint one = min(uint(dice.two().x * s.lights), max(s.lights, 1u) - 1);
                for (uint i = all ? 0 : one; i < (all ? s.lights : min(one + 1, s.lights)); i++) {
                    float4 l = light_sample(ls[i], p, dice.two());
                    float3 i_ = l.xyz * f;
                    if (l.w < 0 || dot(l.xyz, ng) * i_.z <= 0) continue;
                    float4 e = face.eval(wo, i_);
                    if (all_zero(e.xyz)) continue;
                    float q = light_pdf(ls[i], p, l.xyz, l.w) * share, w = q / (q * q + e.w * e.w);
                    sum += fit(k * e.xyz * float3(ls[i].e) * clear(m, p + ng * copysign(eps, dot(l.xyz, ng)), l.xyz, l.w == MAXFLOAT ? MAXFLOAT : l.w * 0.9999 - eps, roll) * w, depth);
                }
                lit = true; twice = false;
                float3 wi = face.sample(wo, u0.x, u);
                float4 e = face.eval(wo, wi);
                d = normalize(f * wi);
                if (e.w <= 0 || dot(d, ng) * wi.z <= 0) break;
                k *= e.xyz / e.w;
                o = p + ng * copysign(eps, dot(d, ng));
                last = e.w; last_share = share;
            }
            if (depth > 1) {
                float keep = min(max3(k.x, k.y, k.z), 0.95f);
                if (dice.two().x >= keep) break;
                k /= keep;
            }
        }
        light = float4(sum, solid);
    }
    static bool all_zero(float3 v) { return v.x == 0 && v.y == 0 && v.z == 0; }
};

static float tent(float u) { return u < 0.5 ? sqrt(2 * u) - 1 : 1 - sqrt(2 - 2 * u); }

kernel void trace(uint2 at [[thread_position_in_grid]], constant Params &s [[buffer(0)]], device Dot *out [[buffer(1)]],
    instance_acceleration_structure early [[buffer(2)]], instance_acceleration_structure late [[buffer(3)]],
    const device Moment *moments [[buffer(4)]], const device Light *lights [[buffer(5)]], const device Material *mats [[buffer(6)]],
    const device Instance *inst [[buffer(7)]], const device Tri *tris [[buffer(8)]], const device packed_float2 *lut [[buffer(9)]], const device float4 *images [[buffer(10)]], const device float2 *fog [[buffer(11)]], const device float4 *dome [[buffer(12)]]) {
    Scene scene { s, early, late, moments, lights, mats, inst, tris, lut, images, fog, dome };
    uint2 px = uint2(at.x, at.y + s.row);
    uint seed = hash((hash(s.seed ^ px.x) + px.y) * 0x9e3779b1);
    device Dot &sum = out[px.y * s.w + px.x];
    Dot v = sum;
    for (uint i = s.first; i < s.first + s.count; i++) {
        Dice dice { i, seed, 0 };
        float2 j = dice.two(), l = dice.two(), t = dice.two();
        uint m = min(uint(t.x * s.moments), s.moments - 1);
        const device Moment &c = moments[m];
        float half_h = s.h * 0.5, sx = (px.x + 0.5 + 0.75 * tent(j.x) - s.w * 0.5) / half_h * c.tan, sy = (half_h - px.y - 0.5 - 0.75 * tent(j.y)) / half_h * c.tan;
        float r = c.lens * sqrt(l.x), cs, sn = sincos(2 * M_PI_F * l.y, cs);
        float3 shift = float3(c.right) * (r * cs) + float3(c.up) * (r * sn), dir = float3(c.ahead) + float3(c.right) * sx + float3(c.up) * sy;
        float4 light; float3 albedo, n, p;
        scene.path(m, float3(c.eye) + shift, normalize(dir * c.focus - shift), dice, light, albedo, n, p);
        float y = lum(light.rgb);
        v.c += light.rgb; v.a += light.a; v.albedo += albedo; v.n += n; v.p += p; v.m1 += y; v.m2 += y * y;
    }
    sum = v;
}
