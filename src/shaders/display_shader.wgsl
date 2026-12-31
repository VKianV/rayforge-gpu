@group(0) @binding(0)
var distance_accum: texture_2d<f32>;
@group(0) @binding(1)
var scatter_accum: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vertex_shader_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx >> 1u) * 4 - 1);

    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);

    return out;
}

@fragment
fn fragment_shader_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(distance_accum, scatter_accum, in.uv).rgb;
    let gamma = sqrt(max(color, vec3<f32>(0.0)));

    return vec4<f32>(gamma, 1.0);
}
