//! Lens reference: a small photographic scene and one picture for each lens
//! and exposure case, always the same way.
//!
//! The scene is what a photographer would set up to check a camera:
//!
//! - a **step wedge**, eight grey patches that shine and are one stop apart,
//! - a **colour row** under it,
//! - three **line targets** near (3 m), at the wedge (6 m) and far (13 m),
//! - a row of **small lamps** behind the wedge, for the blur's shape,
//! - a **grid** on the back wall, for distortion.
//!
//! ```text
//! lens_reference --output-dir <folder> [--only <case>[,<case>...]]
//! ```
//!
//! Each case writes `<case>.png` (1280 by 720) and one `[stats]` line for each
//! number that can be checked without an eye:
//!
//! - `<case>_wedge_error`: how far the wedge is from where the case should put
//!   it, in 8-bit steps. A stop more light must move every patch to where its
//!   brighter neighbour was, and the aperture must move none, because the
//!   engine's exposure does not depend on it.
//! - `<case>_lines_near`, `_mid`, `_far`: how much contrast the line targets
//!   keep, which is highest where the lens is focused.

mod common;

use common::{
    box_mesh, flush_scene_db, make_material, new_scene_db_with_gpu_mirror, scene_db_handle,
    spawn_light, spawn_material, spawn_mesh, spawn_object, sphere_mesh, LensComponent,
    LensElementComponent,
};
use glam::{Mat4, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_light_api::{GpuLight, LightType};
use helio_pass_lens::{LensElementRow, LensRegion, LensRow};
use pulsar_scenedb::{Entity, SceneDb, World};
use std::path::Path;
use std::sync::Arc;

const SIZE: (u32, u32) = (1280, 720);
/// Frames before a picture, once everything in it is drawn: the temporal
/// history has settled.
const FRAMES: u32 = 32;
/// The camera's vertical field of view, and its height over the floor.
const FIELD: f32 = std::f32::consts::FRAC_PI_4;
const EYE: Vec3 = Vec3::new(0.0, 1.6, 0.0);

/// The patches of the wedge, each twice as bright as the one before.
const PATCHES: usize = 8;
const DARKEST: f32 = 0.02;
const WEDGE_DISTANCE: f32 = 6.0;
const PATCH_HALF: f32 = 0.22;

/// The line targets: name, centre and half height (their distance is to the
/// camera's plane, and they look alike in size).
const TARGETS: [(&str, Vec3); 3] = [
    ("near", Vec3::new(-0.95, 1.2, -3.0)),
    ("mid", Vec3::new(0.0, 0.85, -WEDGE_DISTANCE)),
    ("far", Vec3::new(5.6, 1.0, -13.0)),
];

/// One picture: the exposure in stops, the lens and what it carries.
struct Case {
    name: &'static str,
    stops: f32,
    lens: LensRow,
    elements: Vec<LensElementRow>,
}

fn cases() -> Vec<Case> {
    let lens = |f_number: f32, focus: f32| {
        let mut lens = LensRow::new(0);
        lens.f_number = f_number;
        lens.focus_distance_m = focus;
        lens.quality = 2;
        lens
    };
    let case = |name, stops, lens, elements| Case {
        name,
        stops,
        lens,
        elements,
    };
    let whole = LensRegion::FullFrame;
    let normal = || lens(5.6, WEDGE_DISTANCE);
    vec![
        // The one the others are compared with, so it always comes first.
        case("reference", 0.0, normal(), vec![]),
        case("exposure-minus-1", -1.0, normal(), vec![]),
        case("exposure-plus-1", 1.0, normal(), vec![]),
        case("aperture-f1.4", 0.0, lens(1.4, WEDGE_DISTANCE), vec![]),
        case("aperture-f16", 0.0, lens(16.0, WEDGE_DISTANCE), vec![]),
        case("focus-near", 0.0, lens(1.4, 3.0), vec![]),
        case("focus-far", 0.0, lens(1.4, 13.0), vec![]),
        case(
            "anamorphic",
            0.0,
            lens(1.4, 3.0),
            vec![LensElementRow::pupil(whole).with_anamorphic(1.8)],
        ),
        case(
            "barrel",
            0.0,
            normal(),
            vec![LensElementRow::brown_conrady(
                [-0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0; 2],
                whole,
            )],
        ),
        case(
            "vignette",
            0.0,
            normal(),
            vec![LensElementRow::natural_vignette(1.0, whole)],
        ),
    ]
}

/// Cases whose wedge must stay where the exposure puts it: nothing in the lens
/// moves or darkens it, and it is in focus.
const WEDGE_CASES: [&str; 5] = [
    "reference",
    "exposure-minus-1",
    "exposure-plus-1",
    "aperture-f1.4",
    "aperture-f16",
];

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let after = |flag: &str| args.windows(2).find(|pair| pair[0] == flag).map(|p| &p[1]);
    let folder = Path::new(after("--output-dir").expect("--output-dir <folder>"));
    std::fs::create_dir_all(folder).expect("create the output folder");
    let only: Option<Vec<&str>> = after("--only").map(|names| names.split(',').collect());

    let mut camera = Bench::new();
    let mut reference = [0.0; PATCHES];
    for case in cases() {
        // The reference is always taken: the wedge is measured against it.
        let wanted = only.as_ref().is_none_or(|names| names.contains(&case.name));
        if !wanted && case.name != "reference" {
            continue;
        }
        let picture = camera.take(&case);
        let wedge = std::array::from_fn(|patch| picture.patch(patch));
        if case.name == "reference" {
            reference = wedge;
        }
        if !wanted {
            continue;
        }
        let path = folder.join(format!("{}.png", case.name));
        image::save_buffer(&path, &picture.0, SIZE.0, SIZE.1, image::ColorType::Rgba8)
            .expect("save the picture");
        if WEDGE_CASES.contains(&case.name) {
            let error = wedge_error(&reference, &wedge, case.stops as i32);
            println!("[stats] {}_wedge_error {error:.3}", case.name);
        }
        for (target, centre) in TARGETS {
            let lines = picture.lines(centre);
            println!("[stats] {}_lines_{target} {lines:.3}", case.name);
        }
    }
}

/// The largest distance of a patch from the reference's patch `stops` further
/// up the wedge, over the patches that have one.
fn wedge_error(reference: &[f32; PATCHES], wedge: &[f32; PATCHES], stops: i32) -> f32 {
    (0..PATCHES as i32)
        .filter(|patch| (0..PATCHES as i32).contains(&(patch + stops)))
        .map(|patch| (wedge[patch as usize] - reference[(patch + stops) as usize]).abs())
        .fold(0.0, f32::max)
}

fn patch_centre(patch: usize) -> Vec3 {
    let x = (patch as f32 - (PATCHES as f32 - 1.0) * 0.5) * PATCH_HALF * 2.1;
    Vec3::new(x, 2.1, -WEDGE_DISTANCE)
}

/// A line target's half size at its distance: they look alike in size.
fn target_half(centre: Vec3) -> f32 {
    0.075 * -centre.z
}

/// An 8-bit RGBA picture of [`SIZE`].
struct Picture(Vec<u8>);

impl Picture {
    fn grey(&self, x: i32, y: i32) -> f32 {
        let x = x.clamp(0, SIZE.0 as i32 - 1) as usize;
        let y = y.clamp(0, SIZE.1 as i32 - 1) as usize;
        let at = (y * SIZE.0 as usize + x) * 4;
        self.0[at..at + 3]
            .iter()
            .map(|&c| f32::from(c))
            .sum::<f32>()
            / 3.0
    }

    /// The pixel a point of the scene lies at through a lens without
    /// distortion, and pixels a metre there.
    fn pixel(point: Vec3) -> (f32, f32, f32) {
        let seen = point - EYE;
        let scale = SIZE.1 as f32 * 0.5 / (FIELD * 0.5).tan() / -seen.z;
        let (x, y) = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
        (x + seen.x * scale, y - seen.y * scale, scale)
    }

    /// The mean of a patch's middle, in 8-bit steps.
    fn patch(&self, patch: usize) -> f32 {
        let (x, y, scale) = Self::pixel(patch_centre(patch));
        let half = (PATCH_HALF * scale * 0.4) as i32;
        let mut sum = 0.0;
        for dy in -half..=half {
            for dx in -half..=half {
                sum += self.grey(x as i32 + dx, y as i32 + dy);
            }
        }
        sum / ((2 * half + 1) * (2 * half + 1)) as f32
    }

    /// The mean step from one pixel to the next across a line target, in
    /// 8-bit steps.
    fn lines(&self, centre: Vec3) -> f32 {
        let (x, y, scale) = Self::pixel(centre);
        let half = (target_half(centre) * scale * 0.7) as i32;
        let mut sum = 0.0;
        for dy in -half..=half {
            for dx in -half..half {
                let (x, y) = (x as i32 + dx, y as i32 + dy);
                sum += (self.grey(x + 1, y) - self.grey(x, y)).abs();
            }
        }
        sum / ((2 * half + 1) * 2 * half) as f32
    }
}

/// The scene in front of a camera whose lens and exposure change.
struct Bench {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: SceneDb,
    renderer: Renderer,
    target: wgpu::Texture,
}

impl Bench {
    fn new() -> Self {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("adapter");
        let features = adapter.features();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Lens reference"),
            required_features: helio::required_wgpu_features(features),
            required_limits: helio::required_wgpu_limits(adapter.limits()),
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        }))
        .expect("device");
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| panic!("[gpu] {error}")));
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;

        let mut scene = new_scene_db_with_gpu_mirror(&device, &queue);
        let mut renderer = RendererBuilder::new(
            RendererConfig::new(SIZE.0, SIZE.1, format),
            scene_db_handle(&scene),
        )
        .with_graph(common::preset())
        .build(device.clone(), queue.clone(), SIZE.0, SIZE.1, format);
        build_scene(&mut scene.world);
        renderer.set_feature_live(helio::AmbientLight {
            color: [1.0; 3],
            intensity: 0.05,
        });
        renderer.set_clear_color([0.0, 0.0, 0.0, 1.0]);
        // A slow frame must not change how much history a picture has.
        renderer.set_frame_delta_override(Some(1.0 / 60.0));

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Lens reference picture"),
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            device,
            queue,
            scene,
            renderer,
            target,
        }
    }

    fn take(&mut self, case: &Case) -> Picture {
        let world = &mut self.scene.world;
        // Exposure is set by hand and nothing adds light of its own, so a
        // patch's brightness is its own and the exposure's.
        let mut post = helio_pass_postprocess::PostProcessSettings::default();
        post.tonemap_operator = helio::TonemapOperator::Aces;
        post.exposure_mode = helio_pass_postprocess::ExposureMode::Manual;
        post.exposure_compensation = case.stops;
        post.bloom_enabled = false;
        common::set_camera_postprocess(world, 0, &post);
        let mut elements: Vec<_> = world
            .query::<&LensElementComponent>()
            .map(|(entity, _)| entity)
            .collect();
        elements.sort_by_key(|entity| entity.index());
        for (at, entity) in elements.iter().enumerate() {
            let element = case.elements.get(at).copied();
            let element =
                element.map_or_else(bytemuck::Zeroable::zeroed, LensElementComponent::from);
            world.insert(*entity, element);
        }
        let mut lens = case.lens;
        lens.element_first = elements[0].index();
        lens.element_count = case.elements.len() as u32;
        common::set_camera_lens(world, LensComponent::from(lens));

        let camera = Camera::perspective_look_at(
            EYE,
            EYE + Vec3::NEG_Z,
            Vec3::Y,
            FIELD,
            SIZE.0 as f32 / SIZE.1 as f32,
            0.05,
            100.0,
        );
        let view = self.target.create_view(&Default::default());
        let (scene, queue) = (&self.scene, &self.queue);
        let draw = |renderer: &mut Renderer| {
            flush_scene_db(scene, queue);
            renderer.render(&camera, &view)
        };
        // On a first run the material pipelines take seconds to compile, and
        // nothing is drawn until they are there.
        helio_capture::settle(&mut self.renderer, draw).expect("the renderer settles");
        for _ in 0..FRAMES {
            draw(&mut self.renderer).expect("frame");
        }
        Picture(self.read())
    }

    fn read(&self) -> Vec<u8> {
        let row = SIZE.0 * 4;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lens reference readback"),
            size: u64::from(row * SIZE.1),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(SIZE.1),
                },
            },
            self.target.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |mapped| {
            mapped.expect("map the picture")
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("wait for the picture");
        let bytes = buffer.slice(..).get_mapped_range().expect("mapped");
        bytes.to_vec()
    }
}

fn build_scene(world: &mut World) {
    let paint = |world: &mut World, colour: [f32; 3], glow: f32| {
        // What shines reflects nothing (a black metal): the studio lights must
        // not add to it.
        let base = if glow > 0.0 { [0.0; 3] } else { colour };
        let metal = if glow > 0.0 { 1.0 } else { 0.0 };
        let base = [base[0], base[1], base[2], 1.0];
        let material = make_material(base, 0.9, metal, colour, glow);
        spawn_material(world, material)
    };
    let cube = spawn_mesh(world, box_mesh([0.0; 3], [1.0; 3]));
    let ball = spawn_mesh(world, sphere_mesh([0.0; 3], 1.0));
    let put = |world: &mut World, mesh: Entity, material: Entity, centre: Vec3, half: Vec3| {
        let place = Mat4::from_translation(centre) * Mat4::from_scale(half);
        spawn_object(world, mesh, material, place, half.length()).expect("resident mesh");
    };

    // The room, and the grid on its back wall.
    let grey = paint(world, [0.18; 3], 0.0);
    let line = paint(world, [0.7; 3], 0.0);
    put(
        world,
        cube,
        grey,
        Vec3::new(0.0, -0.05, -10.0),
        Vec3::new(12.0, 0.05, 12.0),
    );
    put(
        world,
        cube,
        grey,
        Vec3::new(0.0, 5.0, -18.1),
        Vec3::new(14.0, 6.0, 0.1),
    );
    for step in -9..=9 {
        let x = step as f32 * 1.4;
        put(
            world,
            cube,
            line,
            Vec3::new(x, 5.0, -18.0),
            Vec3::new(0.03, 6.0, 0.03),
        );
    }
    for step in 0..8 {
        let y = 0.4 + step as f32 * 1.4;
        put(
            world,
            cube,
            line,
            Vec3::new(0.0, y, -18.0),
            Vec3::new(14.0, 0.03, 0.03),
        );
    }

    // The wedge on its black board, and the colour row.
    let black = paint(world, [0.01; 3], 0.0);
    let board = Vec3::new(0.0, 1.9, -WEDGE_DISTANCE - 0.12);
    put(world, cube, black, board, Vec3::new(2.05, 0.55, 0.04));
    for patch in 0..PATCHES {
        let glow = paint(world, [1.0; 3], DARKEST * (1 << patch) as f32);
        let half = Vec3::new(PATCH_HALF, PATCH_HALF, 0.02);
        put(world, cube, glow, patch_centre(patch), half);
    }
    for (at, colour) in [
        [0.45, 0.08, 0.05],
        [0.75, 0.3, 0.04],
        [0.8, 0.65, 0.05],
        [0.1, 0.42, 0.12],
        [0.06, 0.3, 0.6],
        [0.28, 0.09, 0.45],
        [0.62, 0.38, 0.28],
        [0.8, 0.8, 0.8],
    ]
    .into_iter()
    .enumerate()
    {
        let card = paint(world, colour, 0.0);
        let centre = patch_centre(at) - Vec3::Y * PATCH_HALF * 2.1;
        let half = Vec3::new(PATCH_HALF, PATCH_HALF * 0.9, 0.02);
        put(world, cube, card, centre, half);
    }

    // The line targets: white lines on black, as fine at every distance.
    let white = paint(world, [0.85; 3], 0.0);
    for (_, centre) in TARGETS {
        let half = target_half(centre);
        let behind = centre - Vec3::Z * 0.06;
        put(world, cube, black, behind, Vec3::new(half, half, 0.02));
        for bar in -4..=4 {
            let x = bar as f32 * half * 0.21;
            let thin = Vec3::new(half * 0.05, half * 0.88, 0.02);
            put(world, cube, white, centre + Vec3::X * x, thin);
        }
        // Its stand.
        let foot = (centre.y - half) * 0.5;
        put(
            world,
            cube,
            grey,
            Vec3::new(centre.x, foot, behind.z),
            Vec3::new(0.03, foot, 0.03),
        );
    }

    // Small lamps, white and coloured, well behind the focus.
    for (at, colour) in [
        [1.0, 0.85, 0.6],
        [1.0, 0.25, 0.15],
        [1.0, 0.85, 0.6],
        [0.3, 1.0, 0.45],
        [1.0, 0.85, 0.6],
        [0.25, 0.5, 1.0],
        [1.0, 0.85, 0.6],
    ]
    .into_iter()
    .enumerate()
    {
        let lamp = paint(world, colour, 30.0);
        let place = Vec3::new((at as f32 - 3.0) * 1.9, 4.6, -14.0);
        put(world, ball, lamp, place, Vec3::splat(0.07));
    }

    // Two soft studio lights from the camera's side.
    for (x, strength) in [(-4.0, 60.0), (4.0, 40.0)] {
        let light = GpuLight {
            position_range: [x, 4.5, 0.5, 40.0],
            direction_outer: [0.0, -1.0, 0.0, 0.0],
            color_intensity: [1.0, 1.0, 1.0, strength],
            shadow_index: u32::MAX,
            light_type: LightType::Point as u32,
            ..Default::default()
        };
        spawn_light(world, light);
    }

    // The renderer reads a lens's elements as neighbouring rows, so they are
    // made at once and filled for each case.
    for _ in 0..2 {
        let entity = world.spawn();
        world.insert(
            entity,
            <LensElementComponent as bytemuck::Zeroable>::zeroed(),
        );
    }
}
