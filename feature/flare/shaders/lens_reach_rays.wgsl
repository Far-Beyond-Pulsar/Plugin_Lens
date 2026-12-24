// Whether a light reaches the lens past the frame's meshes, by rays (`//!use
// lens_light_reach` of a frame that draws no shadow maps, with
// `helio_mesh_api::RayOccluders` at group 2 and `//!use light_rays`).

/// How wide the lens is to its rays (m): the four leave its rim.
const LENS_RIM: f32 = 0.05;

/// Does `light` reach the lens at `p`? Reciprocity: this is also whether the
/// lens sees the light, whether or not the light is inside the frame. Glass
/// dims it by its tint's mean. Which leaves of a canopy stop a ray is each
/// leaf's own draw, the same every frame, so a still view's flare is still.
fn shadow_visibility(light: GpuLight, p: vec3<f32>) -> f32 {
    if !light_traces_shadows(light) { return 1.0; }
    let toward = light_arrival(light, p).L;
    let aside = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(toward.y) > 0.7);
    let across = normalize(cross(toward, aside));
    let up = cross(toward, across);
    var lit = 0.0;
    for (var k = 0u; k < 4u; k++) {
        // Four rays around the lens soften the handover at shadow edges.
        let side = select(-1.0, 1.0, (k & 1u) == 1u);
        let rim = p + select(across, up, k > 1u) * (side * 0.5 * LENS_RIM);
        let ray = light_shadow_ray(light, light_arrival(light, rim), rim, 0.5 * LENS_RIM, scene_surface_offset(rim, 0.0));
        let cull = mesh_ray_cull(ray);
        if ray.t_max <= 0.0 || cull.x == 0u { lit += 1.0; continue; }
        lit += dot(mesh_ray_through(ray, k, cull).through, vec3<f32>(1.0 / 3.0));
    }
    return lit * 0.25;
}
