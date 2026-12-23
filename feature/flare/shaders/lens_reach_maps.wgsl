// Whether a light reaches the lens past its shadow maps (`//!use
// lens_light_reach` of a frame that draws them, with `//!use shadow_atlas` and
// `//!use shadow_lookup`).
@group(1) @binding(3) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(1) @binding(4) var shadow_atlas: texture_depth_2d_array;
@group(1) @binding(5) var shadow_samp: sampler_comparison;

/// Does `light` reach the lens at `p`? Reciprocity: this is also whether the
/// lens sees the light, whether or not the light is inside the frame.
/// Lights without a shadow map give no occlusion information and count as
/// visible; the field margin still limits how far off-frame they reach.
fn shadow_visibility(light: GpuLight, p: vec3<f32>) -> f32 {
    if light.shadow_index == LIGHT_NO_SHADOW || textureDimensions(shadow_atlas).x <= 1u { return 1.0; }
    var layer = light.shadow_index;
    if light_shadow_is_cube(light) {
        layer = light.shadow_index + point_light_face(p - light.position_range.xyz);
    }
    // Directional: the lens sits at distance zero, which is always cascade 0.
    if layer >= arrayLength(&shadow_matrices) { return 1.0; }
    let proj = shadow_project(shadow_matrices[layer].mat, p);
    if !proj.valid { return 1.0; }
    // Four taps around the lens position soften the handover at shadow edges.
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_atlas));
    var lit = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2(f32(k & 1u) - 0.5, f32(k >> 1u) - 0.5) * texel;
        lit += budget_compare(shadow_atlas, shadow_samp, proj.uv + o, u32(layer), proj.depth, 32u);
    }
    return lit * 0.25;
}
