//! A view that stands between the lenses of several cameras.

use super::*;

/// The blend of a view that is all but in one camera with `lens`, focused by
/// hand.
fn alone(lens: &LensRow) -> LensBlend {
    LensBlend {
        active: 1,
        is_nearest: 1,
        focal_length_mm: lens.focal_length_mm,
        sensor_width_mm: lens.sensor_width_mm,
        sensor_height_mm: lens.sensor_width_mm * 2.0 / 3.0,
        aperture: 1.0 / lens.f_number,
        transmission: 1.0 / lens.t_stop,
        max_coc_px: lens.max_coc_px,
        field_curvature: lens.field_curvature,
        tilt: [
            lens.tilt_angle * lens.tilt_axis.cos(),
            lens.tilt_angle * lens.tilt_axis.sin(),
        ],
        manual_share: 1.0,
        manual_dpt: 1.0 / lens.focus_distance_m,
        ..LensBlend::default()
    }
}

/// A blend that has not left its first camera draws that camera's picture.
#[test]
fn a_blend_sets_off_from_the_lens_it_leaves() {
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.t_stop = 3.2;
    lens.max_coc_px = 20.0;
    lens.field_curvature = 0.4;
    lens.tilt_angle = 0.1;
    lens.tilt_axis = 0.7;
    let scene = Scene::new(Scene::checker, |x, _| if x < SIZE / 2 { 6.0 } else { 1.5 });
    let before = rig.record(&scene, Some(&[lens]), None);
    let of_row = rig.resolved();
    rig.set_blend(0.0, alone(&lens));
    let after = rig.record(&scene, Some(&[lens]), None);
    let of_blend = rig.resolved();
    for (name, row, blend) in [
        ("f-number", of_row.f_number, of_blend.f_number),
        ("T-stop", of_row.t_stop, of_blend.t_stop),
        (
            "focal length",
            of_row.focal_length_mm,
            of_blend.focal_length_mm,
        ),
        (
            "sensor height",
            of_row.sensor_height_mm,
            of_blend.sensor_height_mm,
        ),
        ("focus", of_row.focus_distance_m, of_blend.focus_distance_m),
        ("largest blur", of_row.max_coc_px, of_blend.max_coc_px),
        (
            "curvature",
            of_row.field_curvature,
            of_blend.field_curvature,
        ),
        ("tilt", of_row.tilt_angle, of_blend.tilt_angle),
        ("tilt axis", of_row.tilt_axis, of_blend.tilt_axis),
    ] {
        assert!(
            (row - blend).abs() < 1.0e-3 * row,
            "{name}: {row}, blend {blend}"
        );
    }
    let blur = |frame: &Frame| -> f32 { frame.coc.iter().map(|c| c[0].abs()).sum() };
    assert!(blur(&before) > 0.0, "the scene is sharp and tests nothing");
    assert!((blur(&before) - blur(&after)).abs() < 1.0e-2 * blur(&before));
}

/// Towards a camera with no lens the aperture closes until nothing is
/// blurred, and a nearest camera with no lens shows none of the lens's
/// elements.
#[test]
fn the_blur_fades_towards_a_camera_with_no_lens() {
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.focus_distance_m = 1.0;
    lens.element_count = 1;
    lens.max_coc_px = 32.0;
    let elements = [LensElementRow::natural_vignette(1.0, LensRegion::FullFrame)];
    let scene = Scene::new(Scene::checker, |_, _| 8.0);
    let mut last = f32::INFINITY;
    for left in [1.0f32, 0.5, 0.1, 0.0] {
        rig.set_blend(
            0.0,
            LensBlend {
                aperture: left / lens.f_number,
                is_nearest: u32::from(left >= 0.5),
                ..alone(&lens)
            },
        );
        let frame = rig.record(&scene, Some(&[lens]), Some(&elements));
        let blur = frame.coc.iter().map(|c| c[0].abs()).fold(0.0, f32::max);
        assert!(
            blur < last,
            "with {left} of the lens the blur is {blur}, was {last}"
        );
        assert_eq!(rig.resolved().element_count, u32::from(left >= 0.5));
        last = blur;
    }
    assert!(last < 0.05, "a camera with no lens blurs by {last} pixels");
}

/// Between a lens focused by hand and one that measures, the focus moves by
/// their shares in dioptres; a measuring lens that eases does so as far as
/// it takes part.
#[test]
fn the_focus_moves_from_a_set_distance_to_a_measured_one() {
    let mut rig = Rig::new();
    let scene = Scene::new(Scene::checker, |_, _| 5.0);
    let mut by_hand = lens();
    by_hand.focus_distance_m = 1.0;
    let mut measuring = lens();
    measuring.focus_mode = FOCUS_AUTO_POINT;
    (measuring.af_u, measuring.af_v) = (0.5, 0.5);
    let rows = [by_hand, measuring];
    let between = |arrived: f32, lag_s: f32| LensBlend {
        autofocus_row: 1,
        manual_share: 1.0 - arrived,
        manual_dpt: 1.0 - arrived,
        autofocus_share: arrived,
        focus_lag_s: lag_s,
        ..alone(&by_hand)
    };
    for arrived in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
        rig.set_blend(1.0 / 60.0, between(arrived, 0.0));
        rig.record(&scene, Some(&rows), None);
        let expected = 1.0 / (1.0 - arrived + arrived / 5.0);
        let focus = rig.focus();
        assert!(
            (focus - expected).abs() < 0.01 * expected,
            "{arrived} of the way: focused at {focus} m, not {expected}"
        );
    }
    // From 5 m back to half way, with half a second of lag.
    rig.set_blend(0.5, between(0.5, 0.5));
    rig.record(&scene, Some(&rows), None);
    let expected = 1.0 / (0.6 + (0.2 - 0.6) * (-1.0f32).exp());
    assert!((rig.focus() - expected).abs() < 0.01 * expected);
}
