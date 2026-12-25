#include <metal_stdlib>
using namespace metal;

kernel void mc_affine(device const float *input [[buffer(0)]],
                      device float *output [[buffer(1)]],
                      constant uint &count [[buffer(2)]],
                      uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = 3.0f * input[index] + 7.0f;
}

kernel void mc_atomic_add(device atomic_uint *counter [[buffer(0)]],
                          constant uint &count [[buffer(1)]],
                          uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
}

kernel void mc_threadgroup_sum(device const uint *input [[buffer(0)]],
                               device uint *output [[buffer(1)]],
                               constant uint &count [[buffer(2)]],
                               threadgroup uint *scratch [[threadgroup(0)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint index [[thread_position_in_grid]]) {
    scratch[tid] = index < count ? input[index] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 8; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) output[0] = scratch[0];
}

constant float mc_scale [[function_constant(0)]];

kernel void mc_specialized_scale(device const float *input [[buffer(0)]],
                                 device float *output [[buffer(1)]],
                                 constant uint &count [[buffer(2)]],
                                 uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = input[index] * mc_scale;
}

kernel void mc_fill_sequence(device uint *output [[buffer(0)]],
                             constant uint &count [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = index * 5u + 9u;
}

kernel void mc_consume_sequence(device const uint *input [[buffer(0)]],
                                device uint *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = input[index] * 3u + 1u;
}

kernel void mc_benchmark_compute(device const float *input [[buffer(0)]],
                                device float *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                constant uint &serial [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = input[index] * 3.0f + float(serial);
}

struct MCVertexOut {
    float4 position [[position]];
    float4 color;
};

struct MCUVOut {
    float4 position [[position]];
    float2 uv [[user(locn0)]];
};

struct MCQuadIn {
    float2 position [[attribute(0)]];
};

struct MCMRTOut {
    float4 first [[color(0)]];
    float4 second [[color(1)]];
};

vertex MCVertexOut mc_fullscreen_vertex(uint vertexID [[vertex_id]]) {
    const float2 positions[3] = {
        float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)
    };
    MCVertexOut out;
    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.color = float4(1.0f);
    return out;
}

vertex MCUVOut mc_fullscreen_uv_vertex(uint vertexID [[vertex_id]]) {
    const float2 positions[3] = {
        float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)
    };
    const float2 coordinates[3] = {
        float2(0.0f, 1.0f), float2(2.0f, 1.0f), float2(0.0f, -1.0f)
    };
    MCUVOut out;
    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.uv = coordinates[vertexID];
    return out;
}

fragment float4 mc_red_fragment() {
    return float4(1.0f, 0.0f, 0.0f, 1.0f);
}

fragment float4 mc_blue_fragment() {
    return float4(0.0f, 0.0f, 1.0f, 1.0f);
}

fragment float4 mc_alpha_fragment() {
    return float4(1.0f, 0.0f, 0.0f, 0.5f);
}

fragment float4 mc_bgra_fragment() {
    return float4(1.0f, 0.25f, 0.0f, 1.0f);
}

// Case 49: a colour that takes the GPU a while (MCSlowColour), the same for every pixel but computed in each: the compiler does not
// know that no position reaches 4096.
fragment float4 mc_slow_fragment(MCVertexOut input [[stage_in]], constant uint2 &work [[buffer(0)]]) {
    uint x = work.x + (uint(input.position.x) >> 12);
    for (uint i = 0; i < work.y; i++) x = x * 1664525u + 1013904223u;
    return float4(uint4(x >> 24, x >> 16, x >> 8, x) & 255u) / 255.0;
}

// Case 50: what each patch saw and every point it was evaluated at, on a grid of 65 x 65.
struct MCTessControlPoint { uint value [[attribute(0)]]; };
struct MCTessPatch { uint patch [[attribute(1)]]; uint instance [[attribute(2)]]; };
struct MCTessInput { patch_control_point<MCTessControlPoint> points; MCTessPatch patch; };
struct MCTessOutput { float4 position [[position]]; };
struct MCTessRecord { atomic_uint seen[6]; atomic_uint points[65 * 65 / 32 + 1]; };
static float4 mc_tess(device MCTessRecord *records, float2 at, uint patch, uint instance, uint first, uint last, MCTessPatch attributes) {
    device MCTessRecord &record = records[(instance % 4) * 8 + patch % 8];
    const uint seen[6] = {patch, instance, first, last, attributes.patch, attributes.instance};
    for (uint i = 0; i < 6; i++) atomic_store_explicit(&record.seen[i], seen[i], memory_order_relaxed);
    const uint point = uint(round(at.y * 64)) * 65 + uint(round(at.x * 64));
    atomic_fetch_or_explicit(&record.points[point / 32], 1u << (point % 32), memory_order_relaxed);
    return float4(at * 2 - 1, 0, 1);
}
[[patch(quad, 4)]] vertex MCTessOutput mc_tess_quad(MCTessInput input [[stage_in]], float2 at [[position_in_patch]], uint patch [[patch_id]],
                                                    uint instance [[instance_id]], device MCTessRecord *records [[buffer(5)]]) {
    return {mc_tess(records, at, patch, instance, input.points[0].value, input.points[3].value, input.patch)};
}
[[patch(triangle, 3)]] vertex MCTessOutput mc_tess_triangle(MCTessInput input [[stage_in]], float3 at [[position_in_patch]], uint patch [[patch_id]],
                                                            uint instance [[instance_id]], device MCTessRecord *records [[buffer(5)]]) {
    return {mc_tess(records, at.xy, patch, instance, input.points[0].value, input.points[2].value, input.patch)};
}
fragment float4 mc_tess_fragment(MCTessOutput input [[stage_in]], bool front [[front_facing]]) {
    return front ? float4(8.0 / 255, 0, 0, 0) : float4(0, 0, 8.0 / 255, 0);
}

// Case 51: a colour for each column, and what a texture reads as and samples as between two columns.
fragment float4 mc_column_fragment(MCVertexOut input [[stage_in]], constant float4 *colours [[buffer(0)]]) {
    return colours[uint(input.position.x)];
}
kernel void mc_read_columns(texture2d<float> source [[texture(0)]], device float4 *output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint width = source.get_width();
    output[i] = source.read(uint2(i, 0));
    output[i + width] = source.sample(sampler(filter::linear), float2((i + 1.0f) / width, 0.5f / source.get_height()));
}

fragment float4 mc_benchmark_color_fragment(constant float4 &color [[buffer(0)]]) {
    return color;
}

vertex MCVertexOut mc_quad_vertex(MCQuadIn input [[stage_in]]) {
    MCVertexOut out;
    out.position = float4(input.position, 0.0f, 1.0f);
    out.color = float4(1.0f);
    return out;
}

vertex MCVertexOut mc_instanced_quad_vertex(MCQuadIn input [[stage_in]],
                                           uint instanceID [[instance_id]]) {
    MCVertexOut out;
    float xOffset = instanceID == 0 ? -0.5f : 0.5f;
    out.position = float4(input.position + float2(xOffset, 0.0f), 0.0f, 1.0f);
    out.color = instanceID == 0 ? float4(1.0f, 0.0f, 0.0f, 1.0f)
                                : float4(0.0f, 1.0f, 0.0f, 1.0f);
    return out;
}

fragment float4 mc_vertex_color_fragment(MCVertexOut input [[stage_in]]) {
    return input.color;
}

vertex MCVertexOut mc_depth_vertex(uint vertexID [[vertex_id]],
                                   constant float &depth [[buffer(0)]],
                                   constant float4 &color [[buffer(1)]]) {
    const float2 positions[3] = {
        float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)
    };
    MCVertexOut out;
    out.position = float4(positions[vertexID], depth, 1.0f);
    out.color = color;
    return out;
}

fragment MCMRTOut mc_mrt_fragment() {
    MCMRTOut out;
    out.first = float4(1.0f, 0.0f, 0.0f, 1.0f);
    out.second = float4(0.0f, 1.0f, 0.0f, 1.0f);
    return out;
}

fragment float4 mc_texture_sample_fragment(MCUVOut input [[stage_in]],
                                          texture2d<float> image [[texture(0)]],
                                          sampler imageSampler [[sampler(0)]]) {
    return image.sample(imageSampler, input.uv);
}

// Case 45: the integer functions of <metal_integer>, one element per triple of inputs.
template <typename T>
static void mc_integer_functions(device const T *in, device T *out, uint i) {
    const T x = in[3 * i], y = in[3 * i + 1], z = in[3 * i + 2];
    device T *o = out + 9 * i;
    o[0] = addsat(x, y); o[1] = subsat(x, y); o[2] = hadd(x, y); o[3] = rhadd(x, y); o[4] = mulhi(x, y);
    o[5] = madhi(x, y, z); o[6] = madsat(x, y, z); o[7] = max3(x, y, z); o[8] = min3(x, y, z);
}
#define MC_INTEGER(T) kernel void mc_integer_##T(device const T *in [[buffer(0)]], device T *out [[buffer(1)]], \
                                                 uint i [[thread_position_in_grid]]) { mc_integer_functions(in, out, i); }
MC_INTEGER(int)
MC_INTEGER(uint)
MC_INTEGER(short)
MC_INTEGER(ushort)
MC_INTEGER(char)
MC_INTEGER(uchar)

// Case 46: what WebKit's WebGPU runs before an indexed draw whose indices it has not seen: a point per index, no rasterization, and the
// draw's indirect arguments lose their instances when an index is past the vertices.
struct MCIndexLimit { uint vertices; uint baseVertex; };
vertex void mc_index_clamp_vertex(uint vertexID [[vertex_id]], device const ushort *indices [[buffer(0)]],
                                  device uint *arguments [[buffer(1)]], constant MCIndexLimit &limit [[buffer(2)]]) {
    if (addsat(uint(indices[vertexID]), limit.baseVertex) >= limit.vertices) arguments[1] = 0;
}

// Case 47: commands that shaders write in an indirect command buffer, which an argument buffer holds. The vertex function is WebKit's
// check of the indices of a render bundle's draws: a draw with an index past the vertices becomes one without indices.
struct MCCommands { device uint *outside [[id(0)]]; command_buffer commands [[id(1)]]; };
struct MCCommandCheck { uint vertices; uint command; };
vertex void mc_command_clamp_vertex(uint vertexID [[vertex_id]], device const ushort *indices [[buffer(0)]],
                                    device const MCCommands &target [[buffer(1)]], constant MCCommandCheck &check [[buffer(2)]]) {
    if (uint(indices[vertexID]) >= check.vertices) {
        *target.outside = 1;
        render_command command(target.commands, check.command);
        command.draw_indexed_primitives(primitive_type::triangle, 0u, indices, 1u, 0u, 0u);
    }
}
// Quad i's draw for i = 0, 2: an indexed one from the middle of the index buffer, and one without indices; command 1 is reset.
kernel void mc_command_encode(device const ushort *indices [[buffer(0)]], device const MCCommands &target [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    render_command command(target.commands, i);
    if (i == 0) command.draw_indexed_primitives(primitive_type::triangle, 6u, indices + 6, 1u, 0u, 0u);
    else if (i == 1) command.reset();
    else if (i == 2) command.draw_primitives(primitive_type::triangle_strip, 8u, 4u, 1u, 0u);
}

// Case 52: commands that shaders encode whole, with pipeline states and buffers of their choice, and the ranges to execute.
struct MCEncode {
    command_buffer commands [[id(0)]];
    array<compute_pipeline_state, 2> kernels [[id(1)]];
    array<render_pipeline_state, 2> draws [[id(3)]];
};
kernel void mc_commands_fill(device uint *output [[buffer(0)]], constant uint &value [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    output[i] = value + i;
}
// Neighbours exchange what they hold, through threadgroup memory.
kernel void mc_commands_fold(device uint *output [[buffer(0)]], constant uint &value [[buffer(1)]], threadgroup uint *shared [[threadgroup(0)]],
                             uint i [[thread_position_in_grid]], uint local [[thread_position_in_threadgroup]]) {
    shared[local] = output[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    output[i] = value * shared[local ^ 1];
}
kernel void mc_commands_encode_kernels(constant MCEncode &target [[buffer(0)]], device uint *output [[buffer(1)]], constant uint *values [[buffer(2)]],
                                       uint i [[thread_position_in_grid]]) {
    compute_command command(target.commands, i);
    command.reset();
    if (i == 3) return;
    command.set_compute_pipeline_state(target.kernels[i == 1]);
    command.set_kernel_buffer(output + (i == 2 ? 64 : 0), 0);
    command.set_kernel_buffer(values + 64 * i, 1);
    if (i == 1) {
        command.set_threadgroup_memory_length(64, 0);
        command.set_barrier();
        command.concurrent_dispatch_threadgroups(uint3(4, 1, 1), uint3(16, 1, 1));
    } else {
        command.concurrent_dispatch_threads(uint3(60, 1, 1), uint3(16, 1, 1));
    }
}
// Draws quads 0 to 2, with and without indices in turn, and the other way round when `turn` is 1.
kernel void mc_commands_encode_draws(constant MCEncode &target [[buffer(0)]], device const float2 *vertices [[buffer(1)]],
                                     device const ushort *indices [[buffer(2)]], constant float4 *colours [[buffer(3)]], constant uint &turn [[buffer(4)]],
                                     uint i [[thread_position_in_grid]]) {
    render_command command(target.commands, i);
    command.reset();
    if (i == 3) return;
    command.set_render_pipeline_state(target.draws[(i + turn) & 1]);
    command.set_vertex_buffer(vertices + 4 * i, 0);
    command.set_fragment_buffer(colours + 16 * i, 0);
    if (((i + turn) & 1) == 0) command.draw_indexed_primitives(primitive_type::triangle, 6u, indices + 3, 1u, 0u, 0u);
    else command.draw_primitives(primitive_type::triangle_strip, 0u, 4u, 1u, 0u);
}
kernel void mc_commands_range(device uint2 *range [[buffer(0)]], constant uint2 &value [[buffer(1)]]) { *range = value; }
vertex float4 mc_commands_vertex(uint vertexID [[vertex_id]], device const float2 *vertices [[buffer(0)]]) { return float4(vertices[vertexID], 0, 1); }
fragment float4 mc_commands_fragment(constant float4 &colour [[buffer(0)]]) { return colour; }
fragment float4 mc_commands_swapped_fragment(constant float4 &colour [[buffer(0)]]) { return colour.bgra; }
