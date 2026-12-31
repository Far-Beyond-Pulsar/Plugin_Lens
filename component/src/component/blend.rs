//! The lens of a view that blends between cameras: between their lenses.

use super::rows::{camera_lens_focus_target, mirrored_view_optics, usable_aspect, view_lens};
use helio_pass_lens::{FOCUS_AUTO_POINT, FOCUS_ON_TARGET, LensBlend, LensRow};
use pulsar_scenedb::Entity;

/// The view as its lens is chosen: what [`camera_lens_blend`] stands between
/// cameras in.
#[derive(Clone, Copy, Debug)]
pub struct BlendingView {
    pub view_id: u32,
    /// The object of the nearest camera.
    pub nearest: Option<Entity>,
    /// Width over height.
    pub aspect: f32,
    pub eye: glam::DVec3,
    pub forward: glam::Vec3,
}

/// One camera's lens in the blend.
struct Part {
    share: f32,
    index: u32,
    row: LensRow,
    fov_y: f32,
    /// Metres to the object it focuses on, when that is there.
    target_m: Option<f32>,
}

/// What `row` renders with, in the limits of the pass (`resolve_lens` of
/// `lens.wgsl`).
fn f_number(row: &LensRow) -> f32 {
    row.f_number.clamp(0.7, 32.0)
}

fn sensor_height(row: &LensRow) -> f32 {
    if row.sensor_height_mm > 0.0 {
        row.sensor_height_mm
    } else {
        row.sensor_width_mm * 2.0 / 3.0
    }
}

fn max_coc(row: &LensRow) -> f32 {
    /// `DEFAULT_MAX_COC_PX` of `lens.wgsl`.
    const DEFAULT: f32 = 32.0;
    if row.max_coc_px > 0.0 {
        row.max_coc_px.clamp(1.0, 128.0)
    } else {
        DEFAULT
    }
}

/// The lens of a view that stands between `cameras` (each one's object and its
/// share of the view): the row the pass takes, and the optics it uses in
/// place of that row's. `None` where all of them have the same lens, or none
/// has one, and on a world with no GPU mirror (nothing draws it).
///
/// The aperture blends as its opening (one over the f-number), the focus in
/// dioptres, and the focal length so that the blurred picture has the field of
/// view the camera has ([`camera_lens_view_fov`](super::camera_lens_view_fov)
/// of each, by its share). A camera with no lens counts as a closed aperture:
/// the blur fades out towards it.
pub fn camera_lens_blend(
    world: &pulsar_scenedb::World,
    view: &BlendingView,
    cameras: impl Iterator<Item = (Option<Entity>, f32)>,
) -> Option<(u32, LensBlend)> {
    let mirror = world.gpu_mirror()?;
    let aspect = usable_aspect(view.aspect);
    let mut without = 0.0;
    let mut parts: Vec<Part> = Vec::new();
    for (object, share) in cameras.filter(|(_, share)| *share > 0.0) {
        let Some((instance, lens)) = view_lens(world, view.view_id, object) else {
            without += share;
            continue;
        };
        let index = instance.index();
        if let Some(part) = parts.iter_mut().find(|part| part.index == index) {
            part.share += share;
            continue;
        }
        parts.push(Part {
            share,
            index,
            row: lens.to_rows(0).0,
            fov_y: mirrored_view_optics(mirror, index, lens, aspect)?.fov_y,
            target_m: camera_lens_focus_target(world, view.view_id, object, view.eye, view.forward),
        });
    }
    let largest = parts.iter().max_by(|a, b| a.share.total_cmp(&b.share))?;
    if parts.len() == 1 && without == 0.0 {
        return None;
    }
    let nearest = view_lens(world, view.view_id, view.nearest).map(|(row, _)| row.index());
    let with_lens: f32 = parts.iter().map(|part| part.share).sum();
    // Between the lenses there are.
    let mean = |value: &dyn Fn(&Part) -> f32| -> f32 {
        parts.iter().map(|p| p.share * value(p)).sum::<f32>() / with_lens
    };
    let sensor_width_mm = mean(&|p| p.row.sensor_width_mm);
    let mut blend = LensBlend {
        active: 1,
        is_nearest: u32::from(nearest.is_some()),
        focal_length_mm: sensor_width_mm / (2.0 * aspect * (mean(&|p| p.fov_y) / 2.0).tan()),
        sensor_width_mm,
        sensor_height_mm: mean(&|p| sensor_height(&p.row)),
        aperture: with_lens / (with_lens + without) * mean(&|p| 1.0 / f_number(&p.row)),
        transmission: mean(&|p| 1.0 / p.row.t_stop.clamp(0.7, 64.0)),
        max_coc_px: mean(&|p| max_coc(&p.row)),
        field_curvature: mean(&|p| p.row.field_curvature),
        tilt: [
            mean(&|p| p.row.tilt_angle * p.row.tilt_axis.cos()),
            mean(&|p| p.row.tilt_angle * p.row.tilt_axis.sin()),
        ],
        ..LensBlend::default()
    };
    let mut reader = 0.0;
    for Part {
        share,
        index,
        row,
        target_m,
        ..
    } in &parts
    {
        match row.focus_mode {
            FOCUS_AUTO_POINT => {
                blend.autofocus_share += share;
                if *share > reader {
                    (reader, blend.autofocus_row) = (*share, *index);
                }
            }
            FOCUS_ON_TARGET => {
                // A lens whose object is gone leaves the focus to the others.
                if let Some(target_m) = target_m {
                    blend.target_share += share;
                    blend.target_dpt += share / target_m;
                }
            }
            _ => {
                blend.manual_share += share;
                blend.manual_dpt += share / row.focus_distance_m;
                continue;
            }
        }
        if row.af_speed > 0.0 {
            blend.focus_lag_s += share / row.af_speed;
        }
    }
    Some((nearest.unwrap_or(largest.index), blend))
}
