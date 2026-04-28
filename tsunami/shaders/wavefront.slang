// ****************************************************************************
// Wavefront rendering compute shader
// ****************************************************************************

// Constants ******************************************************************
static const float PI = 3.14159265358979f;
static const float T_MIN = 1e-3f;
static const float T_MAX = 1e30f;
static const uint NO_TEXTURE = 0xFFFFFFFFu;
static const float3 sun_color = float3(1.0f, 0.85f, 0.5f);

// Open PBR texture-LUT mode **************************************************
#define OPENPBR_LANGUAGE_TARGET_SLANG 1
#define OPENPBR_USE_TEXTURE_LUTS 1
static const uint NUM_LUTS = 8;
static const uint MAX_MAT_TEXTURES = 256;
float4 openpbr_sample_2d_impl(int lut_id, float2 uv) {
  return openpbr_luts_2d[lut_id].SampleLevel(g_lut_sampler, uv, 0.f);
}
float4 openpbr_sample_3d_impl(int lut_id, float3 uvw) {
  return openpbr_luts_3d[lut_id].SampleLevel(g_lut_sampler, uvw, 0.f);
}
#define OPENPBR_SAMPLE_2D_TEXTURE(lut_id, uv) openpbr_sample_2d_impl((lut_id), (uv))
#define OPENPBR_SAMPLE_3D_TEXTURE(lut_id, uvw) openpbr_sample_3d_impl((lut_id), (uvw))
#include "openpbr-bsdf/openpbr.h"

// Vulkan Info ****************************************************************
[[vk::binding(0, 0)]] RWTexture2D<float4> output_image;
[[vk::binding(1, 0)]] RWTexture2D<float4> accum_image;
[[vk::binding(2, 0)]] StructuredBuffer<GPUCamera> camera_buf;
[[vk::binding(4, 0)]] StructuredBuffer<GPUMaterial> materials_buf;
[[vk::binding(5, 0)]] RaytracingAccelerationStructure tlas;
[[vk::binding(6, 0)]] StructuredBuffer<GPUMesh> meshes_buf;
[[vk::binding(7, 0)]] StructuredBuffer<GPUVertex> vertices_buf;
[[vk::binding(8, 0)]] StructuredBuffer<uint> indices_buf;
[[vk::binding(11, 0)]] Texture2D<float4> material_textures[MAX_MAT_TEXTURES];
[[vk::binding(13, 0)]] RWTexture2D<int> object_id_image;
[[vk::binding(3, 0)]] SamplerState g_lut_sampler;
[[vk::binding(9, 0)]] Texture2D<float4> openpbr_luts_2d[NUM_LUTS];
[[vk::binding(10, 0)]] Texture3D<float4> openpbr_luts_3d[NUM_LUTS];
[[vk::binding(12, 0)]] SamplerState g_material_sampler;

// Wavefront per-pixel buffers ************************************************
// ray_origin:  xyz = ray origin,   w = 1.0 if active, 0.0 if terminated
// ray_dir:     xyz = ray direction, w = bounce index (as float)
// throughput:  xyz = path throughput, w = last BSDF pdf
// radiance:    xyz = accumulated radiance for this sample, w = unused
// rng_state:   per-pixel PCG state
// hit_data:    2 × float4 per pixel
//   [2*idx+0] = float4(t, asfloat(instanceID), asfloat(primID), bary.x)
//   [2*idx+1] = float4(bary.y, 0, 0, 0)   — t < 0 means miss
[[vk::binding(19, 0)]] RWStructuredBuffer<float4> wf_ray_origin;
[[vk::binding(20, 0)]] RWStructuredBuffer<float4> wf_ray_dir;
[[vk::binding(21, 0)]] RWStructuredBuffer<float4> wf_throughput;
[[vk::binding(22, 0)]] RWStructuredBuffer<float4> wf_radiance;
[[vk::binding(23, 0)]] RWStructuredBuffer<uint>   wf_rng_state;
[[vk::binding(24, 0)]] RWStructuredBuffer<float4> wf_hit_data;
[[vk::binding(25, 0)]] RWStructuredBuffer<uint>   wf_active_indices;
[[vk::binding(26, 0)]] RWStructuredBuffer<uint>   wf_active_count;
[[vk::binding(27, 0)]] RWStructuredBuffer<uint>   wf_indirect_args;
struct PushConstants {
    uint frame;
    uint material_count;
    int selected_mesh_index;
    uint outline_width;
    int debug_view_mode;
    uint stage; // 0 = visibility pass, 1 = path trace selected object
    uint spp;
    uint sampleIndex;
    uint max_bounces;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    float4 outline_color;
    uint enable_tonemapping;
    float exposure_bias;
    uint hipr_object_count;
    uint hipr_top_k;
    int hipr_render_rank;
    uint hipr_incremental_sort;
    uint hipr_clear_order;
    uint hipr_vis_enable_tint;
    uint hipr_vis_rainbow_tint;
    uint hipr_reserved0;
    uint hipr_frames_per_object;
    float hipr_score_blend;
    float hipr_vis_tint_strength;
    uint skybox_enabled;
    uint directional_light_enabled;
    float sun_dir_x;
    float sun_dir_y;
    float sun_dir_z;
    float sun_intensity;
};
[[vk::push_constant]] ConstantBuffer<PushConstants> push;

// GPU structs - matches C++ layout exactly ***********************************
struct GPUCamera {
    float4 position;
    float4 target;
    float4 up;
    float4 fov_near_far;
};
struct GPUMaterial {
    // Base layer
    float4 base_color;
    float base_metalness;
    float base_diffuse_roughness;
    float _pad0[2];

    // Specular layer
    float4 specular_color;
    float specular_roughness;
    float specular_ior;
    float specular_anisotropy;
    float _pad1;

    // Transmission
    float transmission_weight;
    float transmission_depth;
    float transmission_scatter_anisotropy;
    float geometry_opacity;
    float4 transmission_color;
    float4 transmission_scatter;

    // Emission
    float4 emission_color;
    float emission_luminance;
    float geometry_thin_walled; // store as float/int for alignment simplicity
    float transmission_dispersion_scale;
    float transmission_dispersion_abbe_number;

    // Coat
    float coat_weight;
    float coat_roughness;
    float coat_ior;
    float _pad4;
    float4 coat_color;

    // Fuzz/sheen
    float fuzz_weight;
    float fuzz_roughness;
    float _pad5[2];
    float4 fuzz_color;

    // Thin film
    float thin_film_weight;
    float thin_film_ior;
    float thin_film_thickness;
    float _pad6;

    // Texture indices
    uint32_t albedo_tex_index;
    uint32_t normal_tex_index;
    uint32_t roughness_tex_index;
    uint32_t emissive_tex_index;
};
struct GPUVertex {
    float3 position;
    float _pad0;
    float3 normal;
    float _pad1;
    float4 tangent;
    float2 uv;
    float2 _pad2;
};
struct GPUMesh {
    float4x4 transform;
    float4x4 inverseTransform;
    uint blasHandle_lo;
    uint blasHandle_hi;
    int matIndex;
    int vertexOffset;
    int indexOffset;
    int indexCount;
    float _pad[3];
};

// Structs ********************************************************************
struct Ray { float3 o; float3 u; };
struct Hit {
    float  z;
    float3 n;
    float3 gn;
    float3 t;
    float3 b;
    float2 uv;
    bool front;
    int matIdx;
    int instanceID;
    int primID;
};

// ─── Halton low-discrepancy jitter ──── //
float halton2(uint n) { return float(reversebits(n)) * (1.f / 4294967296.f); }

float halton3(uint n) {
    float f = 1.f, r = 0.f;
    while (n > 0u) { f /= 3.f; r += f * float(n % 3u); n /= 3u; }
    return r;
}

// Returns a jittered pixel offset in [0,1)^2.
// sample_index should be frame * SPP + spp_i so consecutive frames extend the
// sequence rather than restarting it, giving full low-discrepancy coverage over time.
// The per-pixel Cranley-Patterson offset decorrelates neighbouring pixels so they
// don't all sample the same directions simultaneously.
float2 haltonJitter(uint sample_index, uint2 pixel) {
    float ox = frac(float(pixel.x * 0x9E3779B9u) * (1.f / 4294967296.f));
    float oy = frac(float(pixel.y * 0x6C62272Eu) * (1.f / 4294967296.f));
    return float2(frac(halton2(sample_index) + ox),
                  frac(halton3(sample_index) + oy));
}

struct RNG {
    uint state;
    static RNG make(uint2 pixel, uint frame) {
        RNG r;
        r.state = pixel.x ^ (pixel.y << 16) ^ (frame * 719393u);
        r.next(); // warm-up: advance past the raw seed to break inter-pixel/frame correlation
        return r;
    }
    [mutating] uint next() {
        state = state * 747796405u + 2891336453u;
        uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }
    [mutating] float nextFloat() { return float(next()) * (1.f / 4294967296.f); }
    [mutating] float3 next3() { return float3(nextFloat(), nextFloat(), nextFloat()); }
};
struct VertexAttribs {
    float3 normal;
    float2 uv;
    float4 tangent;
    float3 p0;
    float3 p1;
    float3 p2;
};

// Helper functions ***********************************************************

float3 skyColor(float3 dir) {
    float t = 0.5f * (normalize(dir).y + 1.f);
    return lerp(float3(1, 1, 1), float3(0.5f, 0.7f, 1.f), t);
}

// samples material texture
float4 sample_tex(uint index, float2 uv, float4 fallback) {
    if (index == NO_TEXTURE) return fallback;
    return material_textures[NonUniformResourceIndex(index)].SampleLevel(
        g_material_sampler, uv, 0.f);
}

// returns vertex attributes of of hit at bary on primID of instanceID
VertexAttribs fetchAttribs(uint instanceID, uint primID, float2 bary) {
    uint voff = (uint)meshes_buf[NonUniformResourceIndex(instanceID)].vertexOffset;
    uint ioff = (uint)meshes_buf[NonUniformResourceIndex(instanceID)].indexOffset;
    uint i0 = indices_buf[ioff + primID * 3 + 0];
    uint i1 = indices_buf[ioff + primID * 3 + 1];
    uint i2 = indices_buf[ioff + primID * 3 + 2];
    float w0 = 1.f - bary.x - bary.y;
    VertexAttribs a;
    a.normal = normalize(vertices_buf[voff + i0].normal * w0 +
                         vertices_buf[voff + i1].normal * bary.x +
                         vertices_buf[voff + i2].normal * bary.y);
    a.tangent = vertices_buf[voff + i0].tangent * w0 +
                vertices_buf[voff + i1].tangent * bary.x +
                vertices_buf[voff + i2].tangent * bary.y;
    a.uv = vertices_buf[voff + i0].uv * w0 +
           vertices_buf[voff + i1].uv * bary.x +
           vertices_buf[voff + i2].uv * bary.y;
    a.p0 = vertices_buf[voff + i0].position;
    a.p1 = vertices_buf[voff + i1].position;
    a.p2 = vertices_buf[voff + i2].position;
    return a;
}

// for object selection with mouse... returns instanceID of intersected object
int traceVisibleInstance(Ray ray) {
    RayDesc rd;
    rd.Origin = ray.o;
    rd.Direction = ray.u;
    rd.TMin = T_MIN;
    rd.TMax = T_MAX;

    RayQuery<RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, rd);

    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return -1;
    return int(q.CommittedInstanceID());
}

// returns true if ray is blocked before tmax
bool is_occluded(float3 o, float3 u, float tmax) {
    RayDesc rayd;
    rayd.Origin    = o;
    rayd.Direction = u;
    rayd.TMin = T_MIN;
    rayd.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0xff, rayd);
    while (query.Proceed()) {}
    return query.CommittedStatus() != COMMITTED_NOTHING;
}

// returns true if scene is hit, updates hit and mat
bool intersectScene(Ray ray, out Hit hit, out GPUMaterial mat) {
    hit = (Hit)0;
    mat = (GPUMaterial)0;

    RayDesc rd;
    rd.Origin = ray.o;
    rd.Direction = ray.u;
    rd.TMin = T_MIN;
    rd.TMax = T_MAX;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, rd);

    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;

    hit.z = q.CommittedRayT();
    uint instID = q.CommittedInstanceID();
    uint primID = q.CommittedPrimitiveIndex();
    float2 bary = q.CommittedTriangleBarycentrics();
    bool queryFrontFace = q.CommittedTriangleFrontFace();

    VertexAttribs attr = fetchAttribs(instID, primID, bary);
    hit.uv = attr.uv;
    hit.instanceID = int(instID);
    hit.primID = int(primID);
    hit.matIdx = meshes_buf[NonUniformResourceIndex(instID)].matIndex;
    mat = materials_buf[NonUniformResourceIndex(hit.matIdx)];

    // Convert normal, tangent, bitangent to world space
    float3x3 M = (float3x3)meshes_buf[NonUniformResourceIndex(instID)].transform;
    float3x3 Minv = (float3x3)meshes_buf[NonUniformResourceIndex(instID)].inverseTransform;
    float3 N = normalize(mul(attr.normal, Minv));
    float3 T = mul(attr.tangent.xyz, M);
    float handedness = (attr.tangent.w < 0.0f) ? -1.0f : 1.0f;
    if (determinant(M) < 0.0f) {
        handedness = -handedness;
    }
    float3 Ng_local = cross(attr.p1 - attr.p0, attr.p2 - attr.p0);
    float3 Ng = normalize(mul(Ng_local, Minv));
    bool front = dot(ray.u, Ng) < 0.0f;
    float3 B = normalize(handedness * cross(N, T));

    // perturb N by normal map if it exists
    float3 N_world = N;
    if (mat.normal_tex_index != NO_TEXTURE) {
        float3 normal_tex = sample_tex(
          mat.normal_tex_index,attr.uv,float4(0.5, 0.5, 1.0, 1.0)).xyz;
        normal_tex = normal_tex * 2.0 - 1.0;
        N_world = normalize(
          T * normal_tex.x + B * normal_tex.y + N * normal_tex.z);
    }

    // flip geometric normal on back hits
    bool frontFace = dot(ray.u, Ng) < 0.0f;
    if (!frontFace) Ng = -Ng;
    hit.front = frontFace;

    // keep shading basis on same side as geometric normal
    if (dot(N_world, Ng) < 0.0f) {
        N_world = -N_world;
        T = -T;
        B = -B;
    }

    hit.n = N_world;
    hit.gn = Ng;
    hit.t = T;
    hit.b = B;
    return true;
} // end intersectScene ***********************************

OpenPBR_ResolvedInputs material_to_openpbr(
    GPUMaterial m, float2 uv, float3 n, float3 t, float3 b)
{
    OpenPBR_ResolvedInputs inp = openpbr_make_default_resolved_inputs();

    float4 alb = sample_tex(m.albedo_tex_index, uv, float4(1.f, 1.f, 1.f, 1.f));
    // glTF ORM texture: R=occlusion, G=roughness, B=metalness.
    // The CPU values act as live multipliers so GUI edits still affect
    // textured materials.
    float4 orm = sample_tex(m.roughness_tex_index, uv, float4(1.f, 1.f, 1.f, 1.f));

    float geometry_opacity = saturate(m.geometry_opacity);

    inp.base_color = alb.rgb * m.base_color.rgb;
    inp.base_weight = alb.a * m.base_color.a * geometry_opacity;
    inp.base_metalness = saturate(orm.b * m.base_metalness); // B channel = metalness
    inp.base_diffuse_roughness = m.base_diffuse_roughness;

    inp.specular_color = m.specular_color.rgb;
    inp.specular_weight = m.specular_color.a;
    inp.specular_roughness = clamp(orm.g * m.specular_roughness, 1e-3f, 1.f);
    inp.specular_ior = m.specular_ior;
    inp.specular_roughness_anisotropy = m.specular_anisotropy;

    inp.transmission_weight = saturate(max(m.transmission_weight, 1.0f - geometry_opacity));
    inp.transmission_color = m.transmission_color.rgb;
    // inp.transmission_color                  = float3(1,0,0); // debug red transmission to visualize where it's used
    inp.transmission_depth = m.transmission_depth;
    inp.transmission_scatter = m.transmission_scatter.rgb;
    inp.transmission_scatter_anisotropy = m.transmission_scatter_anisotropy;
    inp.transmission_dispersion_scale = m.transmission_dispersion_scale;
    inp.transmission_dispersion_abbe_number = m.transmission_dispersion_abbe_number;

    inp.geometry_opacity = geometry_opacity;
    inp.geometry_thin_walled = (m.geometry_thin_walled > 0.5);

    inp.coat_weight = m.coat_weight;
    inp.coat_color = m.coat_color.rgb;
    inp.coat_roughness = m.coat_roughness;
    inp.coat_ior = m.coat_ior;

    inp.fuzz_weight = m.fuzz_weight;
    inp.fuzz_color = m.fuzz_color.rgb;
    inp.fuzz_roughness = m.fuzz_roughness;

    inp.thin_film_weight = m.thin_film_weight;
    inp.thin_film_ior = m.thin_film_ior;
    inp.thin_film_thickness = m.thin_film_thickness;

    inp.shading_basis = { t, b, n };
    inp.coat_basis = { t, b, n };
    return inp;
} // end material_to_openpbr ******************************

// generates a ray from the camera through pixel, offset by jitter
Ray makeRay(uint2 pixel, uint2 dims, float2 jitter) {
    GPUCamera cam = camera_buf[NonUniformResourceIndex(0)];
    float3 origin = cam.position.xyz;
    float3 target = cam.target.xyz;
    float3 up = cam.up.xyz;
    float fov = cam.fov_near_far.x;
    float aspect = float(dims.x) / float(dims.y);

    float half_h = tan(fov * (PI / 180.f) * 0.5f);
    float half_w = aspect * half_h;

    float3 fwd = normalize(target - origin);
    float3 right = normalize(cross(fwd, up));
    float3 up_ = cross(right, fwd);

    float2 uv = (float2(pixel) + jitter) / float2(dims);
    float u = (2.f * uv.x - 1.f) * half_w;
    float v = (1.f - 2.f * uv.y) * half_h;

    Ray ray;
    ray.o = origin;
    ray.u = normalize(fwd + u * right + v * up_);
    return ray;
}


// Wavefront kernel helpers ***************************************************

uint pixelIndex(uint2 pixel, uint2 dims) { return pixel.y * dims.x + pixel.x; }

// Stage 20: Generate primary rays, initialise per-pixel state.
void wf_generate(uint2 pixel, uint2 dims) {
    uint idx = pixelIndex(pixel, dims);

    uint seed = push.frame * push.spp + push.sampleIndex;
    RNG rng = RNG::make(pixel, seed);

    float2 jitter = haltonJitter(seed, pixel);
    Ray ray = makeRay(pixel, dims, jitter);
    //Ray ray = makeRay(pixel, dims, float2(rng.nextFloat(), rng.nextFloat()));

    wf_ray_origin[idx]  = float4(ray.o, 1.0f);           // w=1 → active
    wf_ray_dir[idx]     = float4(ray.u, 0.0f);            // w=bounce 0
    wf_throughput[idx]   = float4(1.0f, 1.0f, 1.0f, 0.0f); // unit throughput
    wf_radiance[idx]     = float4(0.0f, 0.0f, 0.0f, 0.0f); // zero radiance
    wf_rng_state[idx]    = rng.state;

    uint slot;
    InterlockedAdd(wf_active_count[0], 1u, slot);
    wf_active_indices[slot] = idx;
}

// Stage 21: Extend — trace active rays, write hit data.
void wf_extend(uint thread_id, uint2 dims) {
    if (thread_id >= wf_active_count[0])
        return;

    uint idx = wf_active_indices[thread_id];
    
    
    //uint idx = pixelIndex(pixel, dims);
    float4 ori = wf_ray_origin[idx];
    if (ori.w < 0.5f) {
        // Ray already terminated — mark miss.
        wf_hit_data[2u * idx] = float4(-1.0f, 0, 0, 0);
        return;
    }
    float4 dir = wf_ray_dir[idx];

    Ray ray;
    ray.o = ori.xyz;
    ray.u = wf_ray_dir[idx].xyz;
    //ray.u = dir.xyz;

    RayDesc rd;
    rd.Origin    = ray.o;
    rd.Direction = ray.u;
    rd.TMin      = T_MIN;
    rd.TMax      = T_MAX;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, rd);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        wf_hit_data[2u * idx]      = float4(-1.0f, 0, 0, 0); // miss
        wf_hit_data[2u * idx + 1u] = float4(0, 0, 0, 0);
        return;
    }
    float  t    = q.CommittedRayT();
    uint   inst = q.CommittedInstanceID();
    uint   prim = q.CommittedPrimitiveIndex();
    float2 bary = q.CommittedTriangleBarycentrics();
    wf_hit_data[2u * idx]      = float4(t, asfloat(inst), asfloat(prim), bary.x);
    wf_hit_data[2u * idx + 1u] = float4(bary.y, 0, 0, 0);
}

// Stage 22: Shade — evaluate material at hit, trace shadow ray (NEE),
//           sample BSDF for next bounce, update throughput & radiance.
void wf_shade(uint thread_id, uint2 dims) {
    if (thread_id >= wf_active_count[0])
        return;

    uint idx = wf_active_indices[thread_id];
    //uint idx = pixelIndex(pixel, dims);
    float4 ori = wf_ray_origin[idx];
    if (ori.w < 0.5f) return; // terminated

    float4 hit0 = wf_hit_data[2u * idx];
    float  t    = hit0.x;
    if (t < 0.0f) {
        // Miss — add sky contribution and terminate.
        float3 dir     = wf_ray_dir[idx].xyz;
        float3 tp      = wf_throughput[idx].xyz;
        float3 sky     = float3(0, 0, 0);
        if (push.skybox_enabled != 0u)
            sky = skyColor(dir);
        wf_radiance[idx]   = wf_radiance[idx] + float4(tp * sky, 0.0f);
        wf_ray_origin[idx] = float4(ori.xyz, 0.0f); // deactivate
        return;
    }

    uint   instID = asuint(hit0.y);
    uint   primID = asuint(hit0.z);
    float  bx     = hit0.w;
    float  by     = wf_hit_data[2u * idx + 1u].x;
    float2 bary   = float2(bx, by);

    // Reconstruct shading info (reuses existing helpers)
    float3 ray_dir = wf_ray_dir[idx].xyz;
    Ray incoming;
    incoming.o = ori.xyz;
    incoming.u = ray_dir;

    Hit   hit;
    GPUMaterial mat;
    // Full intersection reconstruction via intersectScene would re-trace;
    // instead reconstruct from stored barycentrics:
    VertexAttribs attr = fetchAttribs(instID, primID, bary);
    hit.z          = t;
    hit.uv         = attr.uv;
    hit.instanceID = int(instID);
    hit.primID     = int(primID);
    hit.matIdx     = meshes_buf[NonUniformResourceIndex(instID)].matIndex;
    mat            = materials_buf[NonUniformResourceIndex(hit.matIdx)];

    float3x3 M    = (float3x3)meshes_buf[NonUniformResourceIndex(instID)].transform;
    float3x3 Minv = (float3x3)meshes_buf[NonUniformResourceIndex(instID)].inverseTransform;
    float3 N      = normalize(mul(attr.normal, Minv));
    float3 T      = mul(attr.tangent.xyz, M);
    float hand    = (attr.tangent.w < 0.0f) ? -1.0f : 1.0f;
    if (determinant(M) < 0.0f) hand = -hand;
    float3 Ng_local = cross(attr.p1 - attr.p0, attr.p2 - attr.p0);
    float3 Ng       = normalize(mul(Ng_local, Minv));
    float3 B        = normalize(hand * cross(N, T));

    float3 N_world = N;
    if (mat.normal_tex_index != NO_TEXTURE) {
        float3 ntex = sample_tex(mat.normal_tex_index, attr.uv, float4(0.5,0.5,1.0,1.0)).xyz;
        ntex        = ntex * 2.0 - 1.0;
        N_world     = normalize(T * ntex.x + B * ntex.y + N * ntex.z);
    }
    bool frontFace = dot(ray_dir, Ng) < 0.0f;
    if (!frontFace) Ng = -Ng;
    hit.front = frontFace;
    if (dot(N_world, Ng) < 0.0f) { N_world = -N_world; T = -T; B = -B; }
    hit.n  = N_world;
    hit.gn = Ng;
    hit.t  = T;
    hit.b  = B;

    float3 P  = ori.xyz + t * ray_dir;
    float3 tp = wf_throughput[idx].xyz;

    // Restore RNG
    RNG rng;
    rng.state = wf_rng_state[idx];

    // Emission
    float4 emit_tex = sample_tex(mat.emissive_tex_index, hit.uv, float4(1,1,1,1));
    float3 Le       = mat.emission_color.rgb * emit_tex.rgb * mat.emission_luminance;
    wf_radiance[idx] = wf_radiance[idx] + float4(tp * Le, 0.0f);

    // --- OpenPBR BSDF setup ---
    float3 view_dir = -ray_dir;
    // For transmissive/partially-opaque materials, preserve side info so
    // OpenPBR can swap IORs correctly on back-face hits.
    float3 openpbr_normal = hit.n;
    if (mat.transmission_weight > 0.0f || mat.geometry_opacity < 0.999f)
        openpbr_normal = hit.front ? hit.n : -hit.n;
    OpenPBR_ResolvedInputs inp = material_to_openpbr(mat, hit.uv, openpbr_normal, hit.t, hit.b);

    OpenPBR_PreparedBsdf prepared = openpbr_prepare_bsdf_and_volume(
        inp, tp,
        OpenPBR_BaseRgbWavelengths_nm, OpenPBR_VacuumIor,
        view_dir);

    // --- Next-event estimation (direct light / shadow ray) ---
    if (push.directional_light_enabled != 0u) {
        float3 sun_dir       = normalize(float3(push.sun_dir_x, push.sun_dir_y, push.sun_dir_z));
        float  sun_intensity = push.sun_intensity;

        bool sun_front = dot(hit.n,  sun_dir) > 0.0f;
        bool sun_back  = dot(hit.n, -sun_dir) > 0.0f && inp.transmission_weight > 0.0f;

        if (sun_front && !is_occluded(P + hit.gn * T_MIN, sun_dir, T_MAX)) {
            float3 f = openpbr_get_sum_of_diffuse_specular(openpbr_eval(prepared, sun_dir));
            wf_radiance[idx] = wf_radiance[idx] + float4(tp * f * sun_color * sun_intensity, 0.0f);
        }
        if (sun_back && !is_occluded(P - hit.gn * T_MIN, -sun_dir, T_MAX)) {
            float3 f = openpbr_get_sum_of_diffuse_specular(openpbr_eval(prepared, -sun_dir));
            wf_radiance[idx] = wf_radiance[idx] + float4(tp * f * sun_color * sun_intensity, 0.0f);
        }
    }

    // --- BSDF importance sampling for next bounce ---
    float bounce = wf_ray_dir[idx].w;

    // Russian roulette after bounce 2
    if (bounce >= 2.0f) {
        float p_survive = min(max(tp.x, max(tp.y, tp.z)), 0.95f);
        if (rng.nextFloat() > p_survive) {
            wf_ray_origin[idx] = float4(P, 0.0f); // terminate
            wf_rng_state[idx]  = rng.state;
            return;
        }
        tp /= p_survive;
    }

    float3                  new_dir;
    OpenPBR_DiffuseSpecular weight;
    float                   pdf;
    OpenPBR_BsdfLobeType    sampled_type;
    openpbr_sample(prepared, rng.next3(), new_dir, weight, pdf, sampled_type);

    if (pdf <= 0.0f) {
        wf_ray_origin[idx] = float4(P, 0.0f); // terminate
        wf_rng_state[idx]  = rng.state;
        return;
    }

    // weight = BSDF × cosine / pdf — standard MC estimator
    tp *= openpbr_get_sum_of_diffuse_specular(weight);

    // Adaptive ray epsilon to reduce self-intersection on large scenes
    float  ray_eps  = max(T_MIN, t * 1.0e-4f);
    float3 offset_n = dot(new_dir, hit.gn) >= 0.0f ? hit.gn : -hit.gn;
    float3 new_origin = P + offset_n * ray_eps;

    wf_ray_origin[idx]  = float4(new_origin, 1.0f);
    wf_ray_dir[idx]     = float4(new_dir, bounce + 1.0f);
    wf_throughput[idx]  = float4(tp, pdf);
    wf_rng_state[idx]   = rng.state;
}

// Stage 23: Accumulate — progressive blend into accum_image, tonemap → output.
void wf_accumulate(uint2 pixel, uint2 dims) {
    uint idx = pixelIndex(pixel, dims);
    float3 sample_radiance = wf_radiance[idx].xyz;

    uint totalSamples = push.frame * push.spp + push.sampleIndex + 1u;
    float w = 1.0f / float(totalSamples);
    float3 prev = accum_image[pixel].xyz;
    float3 blended = lerp(prev, sample_radiance, w);
    accum_image[pixel] = float4(blended, 1.0f);

    // Progressive accumulation
    //float  w       = 1.0f / float(push.frame + 1u);
    //float3 prev    = accum_image[pixel].xyz;
    //float3 blended = lerp(prev, sample_radiance, w);
    //accum_image[pixel] = float4(blended, 1.0f);

    float3 display = blended;

    // Exposure + Reinhard tonemap
    if (push.enable_tonemapping != 0u) {
        display *= exp2(push.exposure_bias);
        display  = display / (1.0f + display);
    }

    output_image[pixel] = float4(display, 1.0f);
}

// Stage 24: Compaction - Remove idle and dead threads
void wf_compact(uint thread_id) {
    if (thread_id >= wf_active_count[0]) return;
    uint idx = wf_active_indices[thread_id];

    // if ray still alive, add to next bounce's active list
    if (wf_ray_origin[idx].w > 0.5f) {
        uint slot;
        InterlockedAdd(wf_active_count[1], 1u, slot);
        wf_active_indices[slot] = idx;
    }
}

//Stage 25
void wf_prepare_indirect() {
    uint active = wf_active_count[1];
    wf_active_count[0] = active; // promote next count to current
    wf_active_count[1] = 0u;     // reset for next compaction

    // write VkDispatchIndirectCommand — ceil(active / 64) groups
    wf_indirect_args[0] = (active + 63u) / 64u;
    wf_indirect_args[1] = 1u;
    wf_indirect_args[2] = 1u;
}

// Entry points ***************************************************************

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatch_id: SV_DispatchThreadID) {
    uint2 pixel = dispatch_id.xy;
    uint2 dims;
    output_image.GetDimensions(dims.x, dims.y);

    if (any(pixel >= dims)) return;

    // Stage 0: visibility pre-pass used for selection outlines.
    if (push.stage == 0) {
        int visible_id = traceVisibleInstance(
          makeRay(pixel, dims, float2(0.5f,0.5f)));
        object_id_image[pixel] = visible_id;
        return;
    }

    // Wavefront stages (dispatched per-bounce from CPU)
    if (push.stage == 20) { wf_generate(pixel, dims);    return; }
    if (push.stage == 23) { wf_accumulate(pixel, dims);  return; }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main_1d(uint3 dispatch_id: SV_DispatchThreadID) {
    uint2 dims;
    output_image.GetDimensions(dims.x, dims.y);

    if (push.stage == 21) { wf_extend(dispatch_id.x, dims); return; }
    if (push.stage == 22) { wf_shade(dispatch_id.x, dims);  return; }
    if (push.stage == 24) { wf_compact(dispatch_id.x);      return; }
    if (push.stage == 25) { wf_prepare_indirect();           return; }
}