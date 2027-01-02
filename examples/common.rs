//! What the lens plugin's examples add to the shared example scene:
//! lens and post-process columns and rows, and the preset with the plugin's features.
#![allow(dead_code)]

pub use example_scene::*;

use pulsar_scenedb::World;
use std::sync::Arc;

/// [`example_scene::new_scene_db`] with this plugin's columns.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db_with_gpu_mirror_and(device, queue, |_| {})
}

/// [`new_scene_db_with_gpu_mirror`] plus extra column registrations made
/// before the mirror is attached (registration needs the store mutably).
pub fn new_scene_db_with_gpu_mirror_and(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    register_extra: impl FnOnce(&mut pulsar_scenedb::gpu::SceneGpuStore),
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
            gpu_store, 4, device,
        );
        helio_pass_post_volumes::host_rows::CameraPostProcessComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        LensComponent::register_gpu_columns_growable(gpu_store, 4096, device);
        LensElementComponent::register_gpu_columns_growable(gpu_store, 4096, device);
        register_extra(gpu_store);
    })
}

/// Author one persistent camera-settings row per view. Interactive examples call
/// this after editing their controls, before flushing the world's GPU mirror.
pub fn set_camera_postprocess(
    world: &mut World,
    view_id: u32,
    settings: &helio_pass_postprocess::PostProcessSettings,
) {
    use helio_pass_post_volumes::host_rows::CameraPostProcessComponent;
    let existing = world
        .query::<&CameraPostProcessComponent>()
        .find(|(_, row)| row.view_id == view_id)
        .map(|(entity, _)| entity);
    let entity = existing.unwrap_or_else(|| world.spawn());
    world.insert(
        entity,
        CameraPostProcessComponent::from(helio_pass_post_volumes::CameraPostProcessRow::new(
            view_id, settings,
        )),
    );
}

/// Author one persistent lens row per view (the camera's optics and focus).
pub fn set_camera_lens(world: &mut World, lens: LensComponent) {
    use LensComponent;
    let existing = world
        .query::<&LensComponent>()
        .find(|(_, row)| row.view_id == lens.view_id)
        .map(|(entity, _)| entity);
    let entity = existing.unwrap_or_else(|| world.spawn());
    world.insert(entity, lens);
}

// ── The lens plugin ─────────────────────────────────────────────────────

/// The deferred preset with the plugin's features (Helio's presets do not
/// list them: the lens are a Pulsar plugin's).
pub fn preset() -> helio_presets::PresetGraph {
    helio_mesh_host::presets::with(
        helio_presets::Preset::Deferred,
        &helio_feature_api::FeatureSet::new()
            .with(helio_pass_lens::LensFeature)
            .with(helio_pass_flare::LensFlareFeature)
            // The camera's lens and grading settings are a post-process
            // camera row (the post plugin's).
            .with(helio_pass_post_volumes::PostVolumesFeature)
            // The lighting plugins' (Helio's presets list neither).
            .with(helio_pass_sky::SkyFeature)
            .with(helio_pass_gi::GiFeature),
    )
}

// The plugin's rows as standalone hosts author them (`helio_pass_lens`'s
// `host_rows`).
pub use helio_pass_lens::host_rows::{LensComponent, LensElementComponent};
