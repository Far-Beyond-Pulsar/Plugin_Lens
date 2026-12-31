//! A camera lens authored as a component instance reaches the buffers the
//! lens pass reads: the environment join gates its source row and publishes
//! it as `camera_lenses`, and its elements sit in a compact block of
//! `lens_elements`. Edits, presets, the instance switch and removal rewrite
//! them. Needs a GPU adapter (lavapipe works); skips without one.

// The plugin as a game links it: its root, with every registration.
use lens_plugin as _;

use std::sync::Arc;

use engine_backend::scene::TransformValue;
use engine_backend::scene::{SceneWorldExt, SpawnObject, attachments};
use engine_backend::subsystems::render::ViewCamera;
use helio_core::ENTITY_GENERATIONS_KEY;
use helio_pass_lens::{LensBlend, LensElementRow, LensRow, element_kind};
use helio_scene_join::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use lens_component::{
    CameraLensComponent, LENS_ELEMENT_SLOTS, LensElementKind, LensElementProps, LensFocusMode,
    LensPreset, LensProjectionModel, LensRegionShape, camera_lens_selected_row,
    camera_lens_view_fov, camera_lens_view_fov_source, camera_lens_view_overscan,
    camera_lens_view_ray_map,
};
use pulsar_scenedb::{Entity, SceneDb};

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    join: Box<dyn SceneDerivation>,
}

impl Gpu {
    /// Steps the scene and runs the environment join, as the renderer does.
    fn run(&mut self, scene: &mut SceneDb) -> SceneBufferProjection {
        scene.step();
        let mirror = scene.world.gpu_mirror().expect("mirror attached").clone();
        let mut inputs = SceneBufferProjection::from_store_all(mirror.store());
        let mut generations = None;
        mirror
            .generations()
            .with_buffer(&mut |buffer| generations = Some(buffer.clone()));
        inputs.insert(
            ENTITY_GENERATIONS_KEY,
            BufferHandle {
                buffer: generations.unwrap(),
                epoch: mirror.generations().epoch(),
                row_bytes: 4,
                content_generation: 0,
            },
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let output = self.join.derive(
            &SceneDerivationContext {
                device: &self.device,
                queue: &self.queue,
                inputs: &inputs,
                world_origin: glam::DVec3::ZERO,
            },
            &mut encoder,
        );
        self.queue.submit([encoder.finish()]);
        for (key, handle) in output.buffers {
            inputs.insert(key, handle);
        }
        inputs
    }

    fn read<T: bytemuck::Pod>(&self, out: &SceneBufferProjection, key: &'static str) -> Vec<T> {
        let buffer = &out
            .get(BufferKey::of(key))
            .unwrap_or_else(|| panic!("{key} is published"))
            .buffer;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        out
    }

    fn lens(&mut self, scene: &mut SceneDb, instance: Entity) -> LensRow {
        let out = self.run(scene);
        self.read::<LensRow>(&out, "camera_lenses")[instance.index() as usize]
    }

    fn elements(&mut self, scene: &mut SceneDb, first: u32) -> Vec<LensElementRow> {
        let out = self.run(scene);
        self.read::<LensElementRow>(&out, "lens_elements")
            [first as usize..first as usize + LENS_ELEMENT_SLOTS]
            .to_vec()
    }
}

fn camera(scene: &mut SceneDb, lens: CameraLensComponent) -> Entity {
    let object = scene
        .world
        .spawn_object(SpawnObject::new("camera"))
        .expect("spawn object");
    pulsar_world_registry::attach_value(&mut scene.world, object, lens).unwrap()
}

/// The editor's view, 3:2: no scene camera, so lenses are matched by view id.
fn editor_view() -> ViewCamera {
    ViewCamera {
        view_id: 0,
        object: None,
        aspect: 1.5,
        eye: glam::DVec3::ZERO,
        forward: glam::Vec3::NEG_Z,
        shares: Default::default(),
    }
}

/// A view looking through a camera takes the lens on that camera's object,
/// over a lens that names the view, in everything the CPU decides and in the
/// row it hands the pass; an object without one leaves the view's.
#[test]
fn the_lens_on_the_views_camera_wins_over_the_views_lens() {
    let mut scene = SceneDb::new();
    let mut wide = CameraLensComponent::default();
    wide.focal_length_mm = 24.0;
    let by_view = camera(&mut scene, wide);
    let mut long = CameraLensComponent::default();
    long.focal_length_mm = 85.0;
    long.view_id = 4;
    let on_camera = camera(&mut scene, long);
    let object = attachments::owner_of(&scene.world, on_camera).expect("attached");
    let bare = scene
        .world
        .spawn_object(SpawnObject::new("bare camera"))
        .expect("spawn object");

    let fov = |object| camera_lens_view_fov(&scene.world, 0, object, 1.5);
    assert_fov(fov(None), fov_y_of(24.0, 1.5));
    assert_fov(fov(Some(object)), fov_y_of(85.0, 1.5));
    assert_fov(fov(Some(bare)), fov_y_of(24.0, 1.5));
    assert_eq!(
        camera_lens_view_fov_source(&scene.world, 0, Some(object)),
        Some(on_camera)
    );
    assert_eq!(
        camera_lens_view_fov_source(&scene.world, 0, Some(bare)),
        Some(by_view)
    );
    assert_eq!(
        camera_lens_selected_row(&scene.world, object),
        Some(on_camera.index())
    );
    assert_eq!(camera_lens_selected_row(&scene.world, bare), None);
}

#[test]
fn an_authored_lens_reaches_the_passes_buffers_and_follows_edits_and_removal() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    // Authored before the mirror attaches: SceneDB replays it.
    let mut portrait = CameraLensComponent::default();
    portrait.view_id = 4;
    portrait.preset = LensPreset::Portrait85mmF1_4;
    let first = camera(&mut scene, portrait);
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut gpu = Gpu {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };

    let row = gpu.lens(&mut scene, first);
    assert_eq!((row.enabled, row.view_id), (1, 4));
    assert_eq!((row.focal_length_mm, row.f_number), (85.0, 1.4));
    assert_eq!(row.element_count, 0);

    // Authored after: a 3-way split diopter, in the first element block.
    let mut split = CameraLensComponent::default();
    split.view_id = 0;
    split.preset = LensPreset::SplitDiopter3Way;
    let second = camera(&mut scene, split);
    let row = gpu.lens(&mut scene, second);
    assert_eq!((row.enabled, row.view_id, row.element_count), (1, 0, 2));
    let elements = gpu.elements(&mut scene, row.element_first);
    assert_eq!(elements[0].kind, element_kind::DIOPTER);
    assert_eq!(elements[0].params[0], 0.5);
    assert_eq!(elements[1].params[0], 1.1);
    assert!(elements[2..].iter().all(|e| e.kind == element_kind::NONE));
    let block = row.element_first;

    // An edit rewrites the row: Custom with one fewer element.
    {
        let mut lens = scene.world.get_mut::<CameraLensComponent>(second).unwrap();
        lens.bake_preset(LensPreset::SplitDiopter3Way);
        lens.elements.truncate(1);
        lens.f_number = 8.0;
    }
    let row = gpu.lens(&mut scene, second);
    assert_eq!(
        (row.f_number, row.element_count, row.element_first),
        (8.0, 1, block)
    );
    let elements = gpu.elements(&mut scene, block);
    assert_eq!(elements[0].kind, element_kind::DIOPTER);
    assert_eq!(
        elements[1].kind,
        element_kind::NONE,
        "the dropped element is zeroed"
    );

    // A third lens with a longer stack keeps to its own block.
    let mut third = CameraLensComponent::default();
    third.elements = vec![LensElementProps::default(); 3];
    let third = camera(&mut scene, third);
    let third_row = gpu.lens(&mut scene, third);
    assert_ne!(third_row.element_first, block);
    assert_eq!(third_row.element_count, 3);

    // The instance's enabled switch (the inspector's) turns the lens off
    // and back on, without touching the authored value.
    attachments::set_enabled(&mut scene.world, third, false);
    assert_eq!(gpu.lens(&mut scene, third).enabled, 0);
    attachments::set_enabled(&mut scene.world, third, true);
    assert_eq!(gpu.lens(&mut scene, third).enabled, 1);

    // The component's own switch does too.
    scene
        .world
        .get_mut::<CameraLensComponent>(third)
        .unwrap()
        .enabled = false;
    assert_eq!(gpu.lens(&mut scene, third).enabled, 0);

    // Removal zeroes the lens and its block (a stale row would keep a
    // deleted lens alive: the shader scans capacity).
    attachments::detach(&mut scene.world, second);
    let row = gpu.lens(&mut scene, second);
    assert_eq!((row.enabled, row.element_count), (0, 0));
    assert!(
        gpu.elements(&mut scene, block)
            .iter()
            .all(|e| e.kind == element_kind::NONE)
    );
}

/// A 35 mm lens with an equidistant fisheye projection over the frame: a map
/// that looks a little past it, by an amount that depends on the aspect.
fn fisheye_35mm() -> CameraLensComponent {
    let mut lens = CameraLensComponent::default();
    lens.focal_length_mm = 35.0;
    lens.elements = vec![LensElementProps {
        kind: LensElementKind::Projection,
        shape: LensRegionShape::FullFrame,
        projection_model: LensProjectionModel::Equidistant,
        ..LensElementProps::default()
    }];
    lens
}

#[test]
fn the_cameras_overscan_is_the_one_the_lens_row_carries() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, fisheye_35mm());
    // A lens of another view and the neutral 50 mm lens.
    let mut other = fisheye_35mm();
    other.view_id = 3;
    camera(&mut scene, other);
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut gpu = Gpu {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };

    let overscan = camera_lens_view_overscan(&scene.world, 0, None, 1.5);
    assert!(overscan > 1.05 && overscan <= 2.0, "{overscan}");
    let row = gpu.lens(&mut scene, lens);
    assert_eq!(
        row.overscan, overscan,
        "the pass crops by what the camera widened"
    );
    // The camera widens its tangent extent by exactly that.
    let plain = helio::Camera::perspective_look_at(
        glam::Vec3::ZERO,
        glam::Vec3::NEG_Z,
        glam::Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        1.5,
        0.1,
        100.0,
    );
    let wide = plain.clone().with_overscan(overscan);
    assert!((plain.proj.y_axis.y / wide.proj.y_axis.y - overscan).abs() < 1e-5);

    // Another aspect is another view of the same lens: the row follows it.
    let wider = camera_lens_view_overscan(&scene.world, 0, None, 16.0 / 9.0);
    assert_ne!(wider, overscan);
    assert_eq!(gpu.lens(&mut scene, lens).overscan, wider);
    assert_eq!(
        camera_lens_view_overscan(&scene.world, 0, None, 16.0 / 9.0),
        wider,
        "cached"
    );

    // An edit of the lens re-derives the row at the aspect last given.
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .focal_length_mm = 50.0;
    let edited = camera_lens_view_overscan(&scene.world, 0, None, 16.0 / 9.0);
    assert!(
        edited < wider,
        "a longer lens looks less far past the frame"
    );
    assert_eq!(gpu.lens(&mut scene, lens).overscan, edited);

    // A view without a lens, a disabled lens and a lens that is off: no overscan.
    assert_eq!(camera_lens_view_overscan(&scene.world, 9, None, 1.5), 1.0);
    attachments::set_enabled(&mut scene.world, lens, false);
    assert_eq!(camera_lens_view_overscan(&scene.world, 0, None, 1.5), 1.0);
    attachments::set_enabled(&mut scene.world, lens, true);
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .enabled = false;
    assert_eq!(camera_lens_view_overscan(&scene.world, 0, None, 1.5), 1.0);
    // A world without a GPU mirror has no lens pass to crop.
    let mut bare = SceneDb::new();
    camera(&mut bare, fisheye_35mm());
    assert_eq!(camera_lens_view_overscan(&bare.world, 0, None, 1.5), 1.0);
}

/// The vertical field of view of `focal` mm on a 36 mm wide sensor across an
/// image of `aspect`.
fn fov_y_of(focal: f32, aspect: f32) -> f32 {
    2.0 * (18.0 / (focal * aspect)).atan()
}

fn assert_fov(got: Option<f32>, want: f32) {
    let got = got.expect("the lens drives the field of view");
    assert!(
        (got - want).abs() < 1.0e-6,
        "{} vs {} degrees",
        got.to_degrees(),
        want.to_degrees()
    );
}

#[test]
fn an_enabled_lens_sets_its_views_field_of_view_from_focal_length_and_sensor() {
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, CameraLensComponent::default());
    // 50 mm on 36 x 24: 39.6 degrees across, 27.0 up at 3:2, 22.9 at 16:9.
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 1.5),
        fov_y_of(50.0, 1.5),
    );
    assert!((fov_y_of(50.0, 1.5).to_degrees() - 26.9915).abs() < 1.0e-3);
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 16.0 / 9.0),
        fov_y_of(50.0, 16.0 / 9.0),
    );
    // Through the engine's registration, as the frame camera reads it.
    assert_fov(
        engine_backend::subsystems::render::helio_renderer::render_features::view_field_of_view(
            &scene.world,
            &editor_view(),
        ),
        fov_y_of(50.0, 1.5),
    );
    // A preset's focal length applies.
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .preset = LensPreset::Portrait85mmF1_4;
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 1.5),
        fov_y_of(85.0, 1.5),
    );
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .preset = LensPreset::Custom;

    // No lens for the view, a disabled instance, a lens that is off and a
    // lens that opts out: the camera keeps its own field of view.
    assert_eq!(camera_lens_view_fov(&scene.world, 9, None, 1.5), None);
    attachments::set_enabled(&mut scene.world, lens, false);
    assert_eq!(camera_lens_view_fov(&scene.world, 0, None, 1.5), None);
    attachments::set_enabled(&mut scene.world, lens, true);
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .enabled = false;
    assert_eq!(camera_lens_view_fov(&scene.world, 0, None, 1.5), None);
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .enabled = true;
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .drive_field_of_view = false;
    assert_eq!(camera_lens_view_fov(&scene.world, 0, None, 1.5), None);
    assert_eq!(
        engine_backend::subsystems::render::helio_renderer::render_features::view_field_of_view(
            &scene.world,
            &editor_view(),
        ),
        None
    );
    let bare = SceneDb::new();
    assert_eq!(camera_lens_view_fov(&bare.world, 0, None, 1.5), None);
}

#[test]
fn the_mirrored_field_of_view_follows_the_aspect_and_edits() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, fisheye_35mm());
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 1.5),
        fov_y_of(35.0, 1.5),
    );
    // The camera's field of view comes first, then the overscan widens it.
    let overscan = camera_lens_view_overscan(&scene.world, 0, None, 1.5);
    assert!(overscan > 1.0);
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 16.0 / 9.0),
        fov_y_of(35.0, 16.0 / 9.0),
    );
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .focal_length_mm = 50.0;
    assert_fov(
        camera_lens_view_fov(&scene.world, 0, None, 16.0 / 9.0),
        fov_y_of(50.0, 16.0 / 9.0),
    );
}

/// A lens that focuses on an object says how far ahead of the view it is, in
/// every frame it is there, and nothing when it is gone or behind the view.
#[test]
fn a_lens_on_an_object_gives_the_pass_its_distance() {
    use engine_backend::subsystems::render::helio_renderer::render_features::view_selections;
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let mut lens = CameraLensComponent::default();
    lens.focus_mode = LensFocusMode::Object;
    lens.focus_target = "actor".into();
    let lens = camera(&mut scene, lens);
    engine_backend::scene::ensure_gpu_mirror(&mut scene, device, queue);
    let actor_at = |scene: &mut SceneDb, position: [f64; 3]| {
        scene
            .world
            .spawn_object(SpawnObject::new("actor").with_transform(TransformValue {
                position,
                ..TransformValue::default()
            }))
            .expect("spawn object")
    };
    // On a planet, a metre up from the ground and looking along +X.
    let mut view = editor_view();
    view.eye = glam::DVec3::new(6.0e6, 1.0, 0.0);
    view.forward = glam::Vec3::X;
    let distance = |scene: &SceneDb, view: &ViewCamera| {
        let mut payloads = helio_core::ScenePayloads::default();
        view_selections(&scene.world, view, &mut payloads);
        let target = payloads.get(&helio_pass_lens::FOCUS_TARGET)?;
        assert_eq!(target.view_id, view.view_id);
        Some(target.distance_m)
    };
    assert_eq!(distance(&scene, &view), None, "there is no actor yet");
    let actor = actor_at(&mut scene, [6.0e6 + 4.0, 1.0, 3.0]);
    // The name is looked for again within half a second of frames.
    let found = (0..60).find_map(|_| distance(&scene, &view));
    assert_eq!(found, Some(4.0), "the distance along the view, not to it");
    view.eye.x -= 2.5;
    assert_eq!(distance(&scene, &view), Some(6.5), "it follows the camera");
    view.forward = glam::Vec3::NEG_X;
    assert_eq!(distance(&scene, &view), None, "behind the camera");
    view.forward = glam::Vec3::X;
    scene.world.despawn(actor);
    assert_eq!(distance(&scene, &view), None, "the actor is gone");
    actor_at(&mut scene, [6.0e6 + 10.0, 1.0, 0.0]);
    let found = (0..60).find_map(|_| distance(&scene, &view));
    assert_eq!(found, Some(12.5), "another actor of that name");
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .focus_mode = LensFocusMode::Manual;
    assert_eq!(distance(&scene, &view), None);
}

/// The map a click is taken through is the pass's own ray map for the view's
/// lens, and there is none where nothing bends the picture.
#[test]
fn a_bending_lens_says_what_each_place_of_the_picture_shows() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, fisheye_35mm());
    assert!(
        camera_lens_view_ray_map(&scene.world, 0, None, 1.5).is_none(),
        "nothing draws a world with no GPU mirror"
    );
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let map = camera_lens_view_ray_map(&scene.world, 0, None, 1.5).expect("a fisheye bends");
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1.0e-4;
    assert!(near(map([0.5, 0.5]), [0.5, 0.5]));
    // An equidistant fisheye: the angle grows with the distance on the sensor,
    // and a straight picture has the angle's tangent. The sensor is 36 mm wide.
    for x in [0.7, 1.0] {
        let angle: f32 = (x - 0.5) * 36.0 / 35.0;
        let expected = 0.5 + angle.tan() * 35.0 / 36.0;
        let seen = map([x, 0.5]);
        assert!(
            near(seen, [expected, 0.5]),
            "{x} shows {seen:?}, not {expected}"
        );
    }
    // Through the engine's registration, as the frame reads it.
    let view_map = || {
        engine_backend::subsystems::render::helio_renderer::render_features::view_ray_map(
            &scene.world,
            &editor_view(),
        )
    };
    assert!(near(
        view_map().expect("registered")([0.1, 0.8]),
        map([0.1, 0.8])
    ));
    // It follows the aspect, and an edit that takes the bending away.
    let wide = camera_lens_view_ray_map(&scene.world, 0, None, 3.0).expect("still bends");
    assert!(!near(wide([0.5, 1.0]), map([0.5, 1.0])));
    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .elements
        .clear();
    assert!(camera_lens_view_ray_map(&scene.world, 0, None, 1.5).is_none());
}

#[test]
fn a_driving_lens_names_its_object_and_the_setting_it_overrides() {
    use engine_backend::subsystems::render::helio_renderer::render_features::{
        view_field_of_view_override, view_optics_field_of_view,
    };
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, CameraLensComponent::default());
    let drawn =
        view_optics_field_of_view(&scene.world, &editor_view()).expect("the lens drives the view");
    let found =
        view_field_of_view_override(&scene.world, &editor_view(), drawn).expect("an override");
    assert_eq!(found.object, "camera");
    assert_eq!(found.value, "27.0°");
    assert_eq!(found.setting.owner, "rendering");
    assert_eq!(found.setting.key, "camera_fov_y_degrees");

    scene
        .world
        .get_mut::<CameraLensComponent>(lens)
        .unwrap()
        .drive_field_of_view = false;
    assert_eq!(
        view_field_of_view_override(&scene.world, &editor_view(), drawn),
        None
    );
}

#[test]
fn a_focal_length_under_8_mm_is_warned_on_the_component() {
    let check = pulsar_world_registry::component_warning_check("CameraLensComponent")
        .expect("the lens registers a check");
    let mut lens = CameraLensComponent::default();
    assert_eq!(check(&lens), None);
    lens.focal_length_mm = 8.0;
    assert_eq!(check(&lens), None, "an 8 mm fisheye is a real lens");
    lens.focal_length_mm = 1.0;
    assert!(check(&lens).is_some_and(|text| text.contains("1 mm")));
    // A preset's focal length is the one in effect.
    lens.preset = LensPreset::Portrait85mmF1_4;
    assert_eq!(check(&lens), None);
}

/// While a view blends between two cameras its lens stands between theirs:
/// nothing jumps on the way, also not where the nearer camera changes, and
/// both ends are the cameras' own.
#[test]
fn a_blend_between_cameras_moves_from_one_lens_to_the_other() {
    use lens_component::{BlendingView, camera_lens_blend};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    engine_backend::scene::ensure_gpu_mirror(&mut scene, device, queue);
    let mut wide = CameraLensComponent::default();
    (wide.focal_length_mm, wide.f_number, wide.focus_distance_m) = (24.0, 8.0, 10.0);
    wide.view_id = 7;
    let mut long = CameraLensComponent::default();
    (long.focal_length_mm, long.f_number, long.focus_distance_m) = (85.0, 1.4, 1.0);
    long.view_id = 7;
    let (wide, long) = (camera(&mut scene, wide), camera(&mut scene, long));
    let object = |lens| attachments::owner_of(&scene.world, lens).expect("attached");
    let (from, to) = (object(wide), object(long));
    let bare = scene
        .world
        .spawn_object(SpawnObject::new("bare camera"))
        .expect("spawn object");

    let world = &scene.world;
    let at = |from, to, arrived: f32| {
        let view = BlendingView {
            view_id: 0,
            nearest: Some(if arrived < 0.5 { from } else { to }),
            aspect: 1.5,
            eye: glam::DVec3::ZERO,
            forward: glam::Vec3::NEG_Z,
        };
        let cameras = [(Some(from), 1.0 - arrived), (Some(to), arrived)];
        camera_lens_blend(world, &view, cameras.into_iter())
    };
    const STEPS: usize = 100;
    let near = |a: f32, b: f32| (a - b).abs() < 1.0e-3 * b.abs();
    let mut last: Option<LensBlend> = None;
    for step in 1..STEPS {
        let arrived = step as f32 / STEPS as f32;
        let (row, blend) = at(from, to, arrived).expect("two lenses blend");
        assert_eq!(row, if arrived < 0.5 { wide } else { long }.index());
        assert_eq!(blend.is_nearest, 1);
        // The picture is blurred for the field of view the camera has.
        let fov = fov_y_of(24.0, 1.5) * (1.0 - arrived) + fov_y_of(85.0, 1.5) * arrived;
        assert!(near(fov_y_of(blend.focal_length_mm, 1.5), fov), "{arrived}");
        if let Some(last) = last {
            for (name, was, is, whole) in [
                (
                    "aperture",
                    last.aperture,
                    blend.aperture,
                    1.0 / 1.4 - 1.0 / 8.0,
                ),
                ("focus", last.manual_dpt, blend.manual_dpt, 1.0 - 0.1),
            ] {
                let moved = (is - was) * STEPS as f32;
                assert!((moved - whole).abs() < 0.01 * whole, "{name} at {arrived}");
            }
        }
        last = Some(blend);
    }
    // One camera, or two looking through the same lens, are no blend.
    assert!(at(from, from, 0.5).is_none());
    assert!(at(bare, bare, 0.5).is_none());
    // A camera with no lens closes the other's aperture, on that lens's row.
    let (row, blend) = at(from, bare, 0.75).expect("one lens fades");
    assert_eq!((row, blend.is_nearest), (wide.index(), 0));
    assert!(near(blend.aperture, 0.25 / 8.0));
    assert!(near(blend.focal_length_mm, 24.0));
}

/// A track that moves a lens's values reaches the pass and the camera in the
/// same frame, on the same row: nothing is made anew, so nothing is dropped.
#[test]
fn animated_lens_values_reach_the_row_and_the_field_of_view_every_frame() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let lens = camera(&mut scene, CameraLensComponent::default());
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut gpu = Gpu {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    for frame in 0..4 {
        let (focal, stop, focus) = (
            35.0 + 5.0 * frame as f32,
            2.0 + 0.5 * frame as f32,
            1.0 + 2.0 * frame as f32,
        );
        {
            let mut value = scene
                .world
                .get_mut::<CameraLensComponent>(lens)
                .expect("the lens is there");
            (
                value.focal_length_mm,
                value.f_number,
                value.focus_distance_m,
            ) = (focal, stop, focus);
        }
        let fov = camera_lens_view_fov(&scene.world, 0, None, 1.5);
        assert_fov(fov, fov_y_of(focal, 1.5));
        let row = gpu.lens(&mut scene, lens);
        assert_eq!(
            (row.focal_length_mm, row.f_number, row.focus_distance_m),
            (focal, stop, focus)
        );
    }
}
