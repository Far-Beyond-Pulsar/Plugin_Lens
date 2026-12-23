//! What the lens plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::subsystems::render::{
    RenderFeatureRegistration, ViewFieldOfViewRegistration, ViewOverscanRegistration,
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
        overscan: lens_component::camera_lens_view_overscan,
    });

    // A lensed view renders the field of view of its focal length on its
    // sensor, like a physical camera.
    p.add(ViewFieldOfViewRegistration {
        origin: p.origin(),
        name: "lens.field_of_view",
        field_of_view: lens_component::camera_lens_view_fov,
        source: lens_component::camera_lens_view_fov_source,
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
