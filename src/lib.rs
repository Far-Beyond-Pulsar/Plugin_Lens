//! Camera Lens (`pulsar.lens`): the plugin's root crate, the one place the
//! plugin registers everything it contributes.
//!
//! The plugin's other crates hold the code: the feature crates
//! (`helio-pass-lens`: the camera's physically based lens and the join that
//! publishes `camera_lenses`; `helio-pass-flare`: the flare it drives),
//! and `lens_component` (the SceneDB component, its rows, presets, script
//! methods and view overscan). None of them registers a contribution; this
//! crate imports them and registers them
//! through its [`build`], so this file and the
//! module below are the whole list of what the plugin brings:
//!
//! - [`runtime`]: what a game links. The component class, the Helio
//!   features, the scene rows and the view overscan (how much wider than
//!   its frame a lensed view renders).
//! - [`editor`] (with the `editor` feature): the inspector's editor of the
//!   element stack; the rest of a lens edits through its reflected
//!   properties.
//!
//! Every registration names this crate as its origin
//! (`p.origin()`), so the plugin gate skips all of them while
//! a project disables the plugin, and the plugin catalog lists them under
//! `pulsar.lens`. Other plugins never depend on this crate; hosts reach it
//! through the installed set or a generated game, a game without the
//! `editor` feature.

// The plugin's descriptor (`pulsar-plugin.toml`): linking this crate installs
// the plugin; a project enables it or not (`pulsar_plugins`).
pulsar_plugins::installed!("pulsar-plugin.toml", build);

// This root's text (`locales/`).
#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The property categories, translated where shown (`locales/`).
    #[cfg(feature = "editor")]
    pulsar_plugins::translations!(p);
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    runtime::build(p);
}

pub use lens_component;

#[cfg(feature = "gpu")]
mod rendering;
pub mod runtime;

#[cfg(feature = "editor")]
pub mod editor;

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
