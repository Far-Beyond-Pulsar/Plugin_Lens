//! What the lens plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::subsystems::render::{
    RenderFeatureRegistration, ViewFieldOfViewRegistration, ViewOverscanRegistration,
    ViewRayMapRegistration, ViewSelectionRegistration,
};
use lens_component::CameraLensComponent;
use pulsar_settings::overrides::SettingRef;
use pulsar_world_registry::ComponentWarningRegistration;

/// The lens limits from the project's `lens` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(helio_pass_lens::LensLimits::from_settings(
        &project_settings::resolved(&helio_pass_lens::LENS),
    ))
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The lens resolves the scene colour through the camera's optics after
    // anti-aliasing; the flare adds the lights' ghosts.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: lens_component::render_features,
        configure: configure_renderer,
    });

    // The project's `lens` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_lens::LENS,
        },
    );

    // The lenses' source and element rows and the join that publishes them as
    // the lens pass's `camera_lenses`.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "lens.rows",
        register_columns: lens_component::register_columns,
        derivation: Some(lens_component::derivation),
    });

    // A lensed view renders wider than its frame; the lens pass crops it back.
    p.add(ViewOverscanRegistration {
        origin: p.origin(),
        name: "lens.overscan",
        overscan: |world, view| {
            lens_component::camera_lens_view_overscan(world, view.view_id, view.object, view.aspect)
        },
    });

    // What is picked under a place of the picture is what the lens shows there.
    p.add(ViewRayMapRegistration {
        origin: p.origin(),
        name: "lens.ray_map",
        ray_map: |world, view| {
            let map = lens_component::camera_lens_view_ray_map(
                world,
                view.view_id,
                view.object,
                view.aspect,
            )?;
            Some(std::sync::Arc::new(map))
        },
    });

    // The lens pass takes the lens on the view's camera before any other, and
    // focuses on the object it names. A view that blends between cameras
    // stands between their lenses.
    p.add(ViewSelectionRegistration {
        origin: p.origin(),
        name: "lens.selection",
        publish: |world, view, payloads| {
            let blend = lens_component::camera_lens_blend(
                world,
                &lens_component::BlendingView {
                    view_id: view.view_id,
                    nearest: view.object,
                    aspect: view.aspect,
                    eye: view.eye,
                    forward: view.forward,
                },
                view.shares.iter().map(|share| (share.object, share.weight)),
            );
            if let Some((_, blend)) = blend {
                payloads.insert(
                    &helio_pass_lens::LENS_BLEND,
                    std::sync::Arc::new(helio_pass_lens::ViewLensBlend {
                        view_id: view.view_id,
                        blend,
                    }),
                );
            }
            let row = blend.map(|(row, _)| row).or_else(|| {
                view.object
                    .and_then(|object| lens_component::camera_lens_selected_row(world, object))
            });
            if let Some(row) = row {
                payloads.insert(
                    &helio_pass_lens::SELECTED_LENS,
                    std::sync::Arc::new(helio_pass_lens::SelectedRow {
                        view_id: view.view_id,
                        row,
                    }),
                );
            }
            let target = lens_component::camera_lens_focus_target(
                world,
                view.view_id,
                view.object,
                view.eye,
                view.forward,
            );
            if let Some(distance_m) = target {
                payloads.insert(
                    &helio_pass_lens::FOCUS_TARGET,
                    std::sync::Arc::new(helio_pass_lens::FocusTarget {
                        view_id: view.view_id,
                        distance_m,
                    }),
                );
            }
        },
    });

    // A lensed view renders the field of view of its focal length on its
    // sensor, like a physical camera.
    p.add(ViewFieldOfViewRegistration {
        origin: p.origin(),
        name: "lens.field_of_view",
        field_of_view: |world, view| {
            lens_component::camera_lens_view_fov(world, view.view_id, view.object, view.aspect)
        },
        source: |world, view| {
            lens_component::camera_lens_view_fov_source(world, view.view_id, view.object)
        },
        overrides: SettingRef {
            namespace: pulsar_settings::project::rendering::NS,
            owner: pulsar_settings::project::rendering::OWNER,
            key: "camera_fov_y_degrees",
        },
    });

    // An implausibly short focal length is flagged on the component.
    p.add(ComponentWarningRegistration {
        origin: p.origin(),
        class_name: "CameraLensComponent",
        warning: |value| {
            value
                .downcast_ref::<CameraLensComponent>()
                .and_then(lens_component::camera_lens_focal_length_warning)
        },
    });
}
