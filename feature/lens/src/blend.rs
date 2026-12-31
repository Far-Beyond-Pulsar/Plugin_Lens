//! The optics of a view that stands between the lenses of several cameras.

/// What stands in for the optics of the view's own lens row while the view
/// blends between cameras ([`LENS_BLEND`]). The row still brings what has no
/// value in between: its elements, blades, flare and quality.
///
/// The GPU's `Blend` in `lens.wgsl`, after the frame's own values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LensBlend {
    /// 1 for a view that blends; 0 leaves the row's optics alone.
    pub active: u32,
    /// 1 where the row is the lens of the nearest camera, whose elements and
    /// flare the view shows; 0 where that camera has no lens.
    pub is_nearest: u32,
    /// The lens row whose point the autofocus reads.
    pub autofocus_row: u32,
    pub focal_length_mm: f32,
    pub sensor_width_mm: f32,
    pub sensor_height_mm: f32,
    /// One over the f-number: 0 is a camera with no lens, which blurs nothing.
    pub aperture: f32,
    /// One over the T-stop.
    pub transmission: f32,
    pub max_coc_px: f32,
    pub field_curvature: f32,
    /// The tilt of the focal plane, radians, along the image's axes.
    pub tilt: [f32; 2],
    /// The shares of the lenses focused by hand, on an object, and by the
    /// depth at a point.
    pub manual_share: f32,
    pub target_share: f32,
    pub autofocus_share: f32,
    /// The focus of the first two, dioptres times share.
    pub manual_dpt: f32,
    pub target_dpt: f32,
    /// Seconds in which the focus covers all but 1/e of its way: 0 for lenses
    /// that are there at once.
    pub focus_lag_s: f32,
    pub _pad: [f32; 2],
}

/// The [`LensBlend`] of a view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewLensBlend {
    pub view_id: u32,
    pub blend: LensBlend,
}

/// Published by a host for each frame of a view that blends between cameras.
pub const LENS_BLEND: helio_core::PayloadContract<ViewLensBlend> =
    helio_core::PayloadContract::new("lens_blend");
