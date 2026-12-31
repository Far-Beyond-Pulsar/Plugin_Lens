//! Camera lenses (`pulsar.lens`): the component crate of the plugin that
//! owns a camera's optics.
//!
//! - The component ([`component`]): `CameraLensComponent`, Helio's
//!   physically based lens as authored (optics, focus, tilt, an ordered
//!   stack of optical elements, presets), its rows and its script methods.
//! - What the engine runs for them: the plugin's Helio features
//!   ([`render_features`]: the lens, `helio_pass_lens::LensFeature`, and the
//!   flare it drives, `helio_pass_flare::LensFlareFeature`), its scene rows
//!   ([`register_columns`], [`derivation`]: the lens source rows the
//!   plugin's join publishes as `camera_lenses`, and the element rows) and
//!   how a lensed view's camera renders: the field of view of its focal
//!   length on its sensor ([`camera_lens_view_fov`]) and how much wider than
//!   its frame ([`camera_lens_view_overscan`]). A click needs to know what the
//!   lens shows under it ([`camera_lens_view_ray_map`]).
//!
//! This crate registers nothing itself but its type's SceneDB attachments
//! (GPU mirror and clear, script methods, inspector hints): the plugin's
//! root crate (`lens_plugin`) submits the component class and every
//! registration above, in one place.

#[cfg(feature = "gpu")]
mod rendering;
#[cfg(feature = "gpu")]
pub use rendering::*;

pub mod component;
pub mod flare;

pub use component::*;
pub use flare::*;
