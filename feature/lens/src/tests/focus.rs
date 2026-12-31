//! Where the lens focuses: autofocus, a target, and every kind of view.

use super::*;

#[test]
fn autofocus_tracks_the_depth_at_its_point_and_eases() {
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.focus_mode = FOCUS_AUTO_POINT;
    lens.af_u = 0.25;
    lens.af_v = 0.5;
    // A wall at 5 m on the left, 2 m on the right: the point reads the left.
    let scene = Scene::new(Scene::checker, |x, _| if x < SIZE / 2 { 5.0 } else { 2.0 });
    rig.record(&scene, Some(&[lens]), None);
    let focus = rig.resolved().focus_distance_m;
    assert!((focus - 5.0).abs() < 0.05, "autofocus read {focus}");

    // Moving the point reads the other wall; with an ease rate it takes
    // time (in dioptres), and holds with no time passing.
    lens.af_u = 0.75;
    lens.af_speed = 10.0;
    rig.set_delta_time(0.0);
    rig.record(&scene, Some(&[lens]), None);
    assert!(
        (rig.resolved().focus_distance_m - 5.0).abs() < 0.05,
        "moved without time"
    );
    rig.set_delta_time(1.0 / 60.0);
    rig.record(&scene, Some(&[lens]), None);
    let eased = rig.resolved().focus_distance_m;
    // alpha = 1 - exp(-10 / 60), from 0.2 dpt toward 0.5 dpt.
    let alpha = 1.0 - (-10.0f32 / 60.0).exp();
    let expected = 1.0 / (0.2 + 0.3 * alpha);
    assert!(
        (eased - expected).abs() < 0.02,
        "eased to {eased}, expected {expected}"
    );
    // Without an ease rate the next read is immediate.
    lens.af_speed = 0.0;
    rig.record(&scene, Some(&[lens]), None);
    assert!((rig.resolved().focus_distance_m - 2.0).abs() < 0.02);

    // A point on the sky holds the last focus instead of racing to infinity.
    let sky = Scene::new(Scene::checker, |_, _| f32::INFINITY);
    rig.record(&sky, Some(&[lens]), None);
    assert!((rig.resolved().focus_distance_m - 2.0).abs() < 0.02);
}

/// The focus after `seconds` of easing at `speed` from `from` to `to` metres.
fn eased_focus(from: f32, to: f32, speed: f32, seconds: f32) -> f32 {
    let left = (-speed * seconds).exp();
    1.0 / (1.0 / to + (1.0 / from - 1.0 / to) * left)
}

/// A lens on a target follows it at the autofocus rate, whatever stands before
/// the autofocus point. When the target goes it holds, and when there is one
/// again it eases there instead of jumping.
#[test]
fn a_lens_follows_its_target_and_holds_when_it_goes() {
    const FRAME: f32 = 1.0 / 60.0;
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.focus_mode = FOCUS_ON_TARGET;
    lens.focus_distance_m = 9.0;
    lens.af_speed = 10.0;
    let wall = Scene::new(Scene::checker, |_, _| 3.0);
    let near = |rig: &Rig, expected: f32, what: &str| {
        let focus = rig.focus();
        assert!(
            (focus - expected).abs() < 0.01 * expected,
            "{what}: focused at {focus} m, not {expected}"
        );
    };

    // Before there was ever a target the lens is where it is set to.
    rig.set_focus_target(FRAME, None);
    rig.record(&wall, Some(&[lens]), None);
    near(&rig, 9.0, "no target yet");
    let mut at = 9.0;
    for i in 0..5 {
        let target = 6.0 - 0.5 * i as f32;
        rig.set_focus_target(FRAME, Some(target));
        rig.record(&wall, Some(&[lens]), None);
        at = eased_focus(at, target, 10.0, FRAME);
        near(&rig, at, "following");
    }
    for _ in 0..3 {
        rig.set_focus_target(FRAME, None);
        rig.record(&wall, Some(&[lens]), None);
        near(&rig, at, "the target is gone");
    }
    rig.set_focus_target(FRAME, Some(20.0));
    rig.record(&wall, Some(&[lens]), None);
    near(&rig, eased_focus(at, 20.0, 10.0, FRAME), "a new target");
    lens.af_speed = 0.0;
    rig.record(&wall, Some(&[lens]), None);
    near(&rig, 20.0, "at once");
}

/// While the camera moves, a lens switched to autofocus sets off from its
/// manual focus, and one switched back is where it is set to at once.
#[test]
fn switching_focus_modes_while_moving_sets_off_from_the_focus_there_was() {
    const FRAME: f32 = 1.0 / 60.0;
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.focus_distance_m = 2.0;
    lens.af_speed = 6.0;
    rig.set_delta_time(FRAME);
    // The camera walks toward a wall: it is nearer in every frame.
    let mut wall = 12.0;
    let mut expected = 2.0;
    for (i, mode) in [
        FOCUS_MANUAL,
        FOCUS_MANUAL,
        FOCUS_AUTO_POINT,
        FOCUS_AUTO_POINT,
        FOCUS_AUTO_POINT,
        FOCUS_MANUAL,
        FOCUS_AUTO_POINT,
    ]
    .into_iter()
    .enumerate()
    {
        lens.focus_mode = mode;
        wall -= 0.25;
        rig.record(
            &Scene::new(Scene::checker, |_, _| wall),
            Some(&[lens]),
            None,
        );
        expected = if mode == FOCUS_MANUAL {
            2.0
        } else {
            eased_focus(expected, wall, 6.0, FRAME)
        };
        let focus = rig.focus();
        assert!(
            (focus - expected).abs() < 0.01 * expected,
            "frame {i}: focused at {focus} m, not {expected}"
        );
    }
}

/// Points the rig's view at an orthographic projection `height` metres tall,
/// with the engine's reversed depth between 0 and `far` metres.
fn look_orthographically(rig: &mut Rig, height: f32, far: f32) {
    let half = 0.5 * height;
    let projection = glam::Mat4::from_cols(
        glam::Vec4::X / half,
        glam::Vec4::Y / half,
        glam::Vec4::Z / far,
        glam::Vec4::W,
    ) + glam::Mat4::from_cols(
        glam::Vec4::ZERO,
        glam::Vec4::ZERO,
        glam::Vec4::ZERO,
        glam::Vec4::Z,
    );
    let camera = helio_core::GpuCameraUniforms::new(
        glam::Mat4::IDENTITY,
        projection,
        glam::Vec3::ZERO,
        0.0,
        far,
        0,
        [0.0; 2],
        glam::Mat4::IDENTITY,
    )
    .with_view_id(VIEW);
    rig.camera = rig
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lens test orthographic cameras"),
            contents: bytes(&[camera, camera]),
            usage: wgpu::BufferUsages::STORAGE,
        });
}

/// `Scene` stores distances as the perspective depth buffer does; this is the
/// distance whose stored depth is an orthographic one of `distance` metres.
fn orthographic(distance: f32, far: f32) -> f32 {
    NEAR / (1.0 - distance / far)
}

/// An orthographic view blurs by the same circle of confusion as a perspective
/// one, and its autofocus reads the distance along the view.
#[test]
fn an_orthographic_view_focuses_at_the_same_distances() {
    const FAR: f32 = 50.0;
    let mut rig = Rig::new();
    look_orthographically(&mut rig, 4.0, FAR);
    let bands = [1.0, 2.0, 3.0, 5.0, 10.0, 40.0];
    let scene = Scene::new(Scene::checker, |x, _| {
        orthographic(bands[(x * 6 / SIZE) as usize], FAR)
    });
    let mut lens = lens();
    lens.focal_length_mm = 100.0;
    lens.f_number = 1.4;
    lens.focus_distance_m = 3.0;
    let frame = rig.record(&scene, Some(&[lens]), None);
    let middle = |band: usize| (band as u32 * SIZE + SIZE / 2) / 6;
    for (band, &distance) in bands.iter().enumerate() {
        let expected = expected_coc(&lens, 3.0, distance);
        let circle = frame.coc(middle(band), SIZE / 2)[0];
        assert!(
            (circle - expected).abs() <= 0.01 * expected.abs() + 0.03,
            "depth {distance}: circle {circle}, expected {expected}"
        );
    }
    lens.focus_mode = FOCUS_AUTO_POINT;
    lens.af_u = (middle(4) as f32 + 0.5) / SIZE as f32;
    lens.af_v = 0.5;
    rig.record(&scene, Some(&[lens]), None);
    assert!(
        (rig.focus() - 10.0).abs() < 0.05,
        "autofocus read {}",
        rig.focus()
    );
}

/// The rays of an orthographic view are parallel, so a tilted focal plane is
/// nearer by the metres a ray is off the axis, whatever the distance.
#[test]
fn a_tilted_focal_plane_is_flat_in_an_orthographic_view() {
    const FAR: f32 = 50.0;
    const HEIGHT: f32 = 4.0;
    let mut rig = Rig::new();
    look_orthographically(&mut rig, HEIGHT, FAR);
    let mut lens = lens();
    lens.focal_length_mm = 100.0;
    lens.f_number = 1.4;
    lens.focus_distance_m = 6.0;
    lens.tilt_angle = 30f32.to_radians();
    lens.tilt_axis = 0.0;
    // A wall that lies in the tilted plane is sharp from edge to edge.
    let slope = 30f32.to_radians().tan();
    let across = |x: u32| ((x as f32 + 0.5) / SIZE as f32 - 0.5) * HEIGHT;
    let wall = |sign: f32| {
        Scene::new(Scene::checker, move |x, _| {
            orthographic(6.0 + sign * slope * across(x), FAR)
        })
    };
    let blur = |rig: &mut Rig, sign: f32| {
        let frame = rig.record(&wall(sign), Some(&[lens]), None);
        (0..SIZE)
            .map(|x| frame.coc(x, SIZE / 2)[0].abs())
            .fold(0.0, f32::max)
    };
    let (in_plane, against) = (blur(&mut rig, -1.0), blur(&mut rig, 1.0));
    assert!(in_plane < 0.1, "the plane blurs by {in_plane} pixels");
    let edge = slope * across(SIZE - 1);
    let expected = expected_coc(&lens, 6.0 - edge, 6.0 + edge);
    assert!(
        (against - expected).abs() < 0.05,
        "a wall leaning the other way: {against}, not {expected}"
    );
}

/// The circle of confusion is a share of the picture's width, so a scene looks
/// the same in a small panel, a wide window and a square one.
#[test]
fn blur_is_the_same_share_of_a_picture_of_any_size() {
    let mut rig = Rig::new();
    let mut lens = lens();
    lens.focal_length_mm = 100.0;
    lens.f_number = 1.4;
    lens.focus_distance_m = 3.0;
    lens.max_coc_px = 128.0;
    let expected = expected_coc(&lens, 3.0, 9.0) / SIZE as f32;
    for size in [[64, 64], [128, 128], [320, 180], [512, 128], [96, 200]] {
        let scene = Scene::sized(size, Scene::checker, |_, _| 9.0);
        let frame = rig.record(&scene, Some(&[lens]), None);
        let circle = frame.coc(size[0] / 2, size[1] / 2)[0] / size[0] as f32;
        assert!(
            (circle - expected).abs() < 0.01 * expected,
            "{size:?}: {circle} of the width, not {expected}"
        );
    }
}

/// Opening the aperture blurs more and does not make the picture brighter:
/// exposure is the post-process settings', not the lens's.
#[test]
fn the_aperture_changes_the_blur_and_not_the_brightness() {
    let mut rig = Rig::new();
    let grey = [0.4, 0.5, 0.6];
    let scene = Scene::new(|_, _| grey, |_, _| 9.0);
    let mut lens = lens();
    lens.focal_length_mm = 100.0;
    lens.focus_distance_m = 3.0;
    let mut last = f32::INFINITY;
    for f_number in [1.4, 2.8, 5.6, 11.0] {
        (lens.f_number, lens.t_stop) = (f_number, f_number);
        let frame = rig.record(&scene, Some(&[lens]), None);
        let circle = frame.coc(SIZE / 2, SIZE / 2)[0];
        assert!(circle < 0.6 * last, "f/{f_number}: {circle} after {last}");
        last = circle;
        for (seen, wanted) in frame.pixel(SIZE / 2, SIZE / 2).iter().zip(grey) {
            assert!(
                (seen / wanted - 1.0).abs() < 0.01,
                "f/{f_number}: {seen} for {wanted}"
            );
        }
    }
}
