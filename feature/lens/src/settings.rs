//! The lens's host settings, described once (as `helio_settings` describes
//! the renderer's): ceilings over what the cameras' lenses ask for, for a
//! machine that cannot afford them. What a lens is stays on its components.

use crate::LensBlend;
use helio_settings::{choice, number, pick, Group, Resolved};
use helio_settings::{following, quality_preset};

/// The lens's limits. A host lists it with its other settings groups.
pub static LENS: Group = Group {
    key: "lens",
    title: "Camera Lens",
    description: "Limits on depth of field cost",
    settings: &[
        following(quality_preset!(Text: "0", "1", "2", "2"), pick(
            "dof_quality_limit",
            "Depth of Field Quality Limit",
            "Depth of Field",
            &[
                choice("0", "Economical"),
                choice("1", "High"),
                choice("2", "Ultra (no limit)"),
            ],
            "2",
            "The highest depth of field quality any camera's lens uses; a lens asking for less \
             keeps its own",
        )),
        following(quality_preset!(Number: 32.0, 64.0, 128.0, 128.0), number(
            "max_blur_px",
            "Max Blur Size (pixels)",
            "Depth of Field",
            (8.0, 128.0, 1.0),
            128.0,
            "The largest circle of confusion any lens blurs to: smaller costs less and blurs \
             the farthest out of focus less",
        )),
    ],
};

/// The lens's limits in a graph build ([`LENS`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensLimits {
    /// Highest depth of field quality: 0 to 2.
    pub max_quality: u32,
    /// Largest circle of confusion in pixels.
    pub max_coc_px: f32,
}

/// Where the `Blend` starts in the shader's `Frame`, and the floats of both.
const BLEND_AT: usize = 8;
const FRAME_FLOATS: usize = BLEND_AT + std::mem::size_of::<LensBlend>() / 4;

impl Default for LensLimits {
    fn default() -> Self {
        Self {
            max_quality: 2,
            max_coc_px: 128.0,
        }
    }
}

impl LensLimits {
    /// The settings `settings` (of [`LENS`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &LENS));
        Self {
            max_quality: settings.text("dof_quality_limit").parse().unwrap_or(2),
            max_coc_px: settings.number("max_blur_px") as f32,
        }
    }

    /// `Frame` of `lens.wgsl` for a frame of `dt` seconds.
    /// The shader's `Frame`: the camera's own lens row plus one (0: none), and
    /// the distance to focus on in dioptres (negative: none), then its `Blend`.
    pub(crate) fn frame(
        &self,
        dt: f32,
        selected: Option<u32>,
        focus_target_m: Option<f32>,
        blend: Option<LensBlend>,
    ) -> [f32; FRAME_FLOATS] {
        let selected = selected.map_or(0, |row| row.wrapping_add(1));
        let focus_target = focus_target_m
            .filter(|distance| *distance > 0.0)
            .map_or(-1.0, |distance| 1.0 / distance);
        let own = [
            dt,
            self.max_quality as f32,
            self.max_coc_px,
            f32::from_bits(selected),
            focus_target,
        ];
        let mut frame = [0.0; FRAME_FLOATS];
        frame[..own.len()].copy_from_slice(&own);
        frame[BLEND_AT..].copy_from_slice(bytemuck::cast_slice(&[blend.unwrap_or_default()]));
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::Value;

    #[test]
    fn host_defaults_limit_nothing() {
        assert_eq!(
            LensLimits::from_settings(&LENS.defaults()),
            LensLimits::default()
        );
        assert_eq!(
            LensLimits::default().frame(0.5, None, None, None)[..BLEND_AT],
            [0.5, 2.0, 128.0, 0.0, -1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn every_setting_reaches_the_shaders_frame() {
        for (key, value) in [
            ("dof_quality_limit", Value::Text("0".into())),
            ("max_blur_px", Value::Number(16.0)),
        ] {
            let changed = LENS.resolve(|k| (k == key).then(|| value.clone()));
            assert_ne!(
                LensLimits::from_settings(&changed).frame(0.0, None, None, None),
                LensLimits::default().frame(0.0, None, None, None),
                "`{key}` reaches nothing"
            );
        }
    }
}
