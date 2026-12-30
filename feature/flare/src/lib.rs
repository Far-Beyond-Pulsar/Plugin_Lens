//! Scene-linear lens response: image-based scattering of everything bright in
//! the frame plus analytic lens sources from scene lights. See README.md for
//! the optical model and the `lens_flare_settings` -> scene colour chain contract.

pub mod feature;
pub use feature::LensFlareFeature;

use helio_core::graph::ports::{
    Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, TextureType, Value,
};
use helio_core::shader::ShaderSnippet;
use helio_core::{
    CommandRecorder, Demands, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::{color, gbuffer};
use helio_mesh_api::{OccluderAlpha, OccluderScene, RayOccluderPorts, RayOccluders};
use helio_pass_lens::{ResolvedLens, RESOLVED};
use wgpu::util::DeviceExt;

pub mod gpu_types;
pub use gpu_types::*;

/// Optional host texture replacing the built-in procedural lens dirt.
pub const DIRT: Contract<Texture> = Contract::texture(
    "lens_dirt",
    TextureType::internal(wgpu::TextureFormat::Rgba8Unorm),
);
pub const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Mip levels of the extracted-light pyramid; must equal `LEVELS` in the WGSL.
const LEVELS: u32 = 5;
const DIRT_SIZE: u32 = 512;

struct Image {
    texture: wgpu::Texture,
    /// All mip levels, for sampling.
    view: wgpu::TextureView,
    /// One single-level view per mip, for storage writes and downsampling.
    levels: Vec<wgpu::TextureView>,
}

impl Image {
    fn new(device: &wgpu::Device, width: u32, height: u32, label: &str) -> Self {
        Self::with_levels(device, width, height, 1, label)
    }

    fn with_levels(device: &wgpu::Device, width: u32, height: u32, mips: u32, label: &str) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTPUT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let levels = (0..mips)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            texture,
            view,
            levels,
        }
    }
}

/// Scene inputs for analytic lens sources. Every field is optional: missing
/// producers fall back to neutral stand-ins (no lights, no occluders).
#[derive(Default, Clone, Copy)]
pub struct OpticsInputs<'a> {
    pub camera: Option<&'a wgpu::Buffer>,
    pub lights: Option<&'a wgpu::Buffer>,
    pub depth: Option<&'a wgpu::TextureView>,
    pub aperture_mask: Option<&'a wgpu::TextureView>,
    pub shadow_matrices: Option<&'a wgpu::Buffer>,
    pub shadow_atlas: Option<&'a wgpu::TextureView>,
    /// What the lights' rays meet, for a pass that traces them
    /// ([`LensFlarePass::traced`]), which needs it: `RayOccluders::bind_group`.
    pub occluders: Option<&'a wgpu::BindGroup>,
    pub dirt: Option<&'a wgpu::TextureView>,
    /// The camera's optics: the lens pass's `ResolvedLens`.
    pub lens: Option<&'a wgpu::Buffer>,
}

type BindingKey = [Option<wgpu::TextureView>; 6];

/// All persistent state is derived GPU machinery; no CPU copy of settings or lights.
/// Frames without an enabled lens after which the flare pass has faded and
/// stops recording.
const QUIET_FRAMES: u32 = 8;

/// The pass's ports. Declared the same for both ways a light reaches the lens:
/// the shadow maps stay unbound where rays say it, the occluders' rows where
/// the maps do.
#[derive(Clone, Copy)]
pub struct FlarePorts {
    color: Port<Texture>,
    depth: Port<Texture>,
    lenses: Port<Buffer>,
    lights: Port<Buffer>,
    settings: Opt<Buffer>,
    resolved: Opt<Buffer>,
    atlas: Opt<Texture>,
    matrices: Opt<Buffer>,
    aperture: Opt<Texture>,
    dirt: Opt<Texture>,
    sun_maps: Port<Value<()>>,
    occluders: RayOccluderPorts,
    glare: Port<Texture>,
}

impl Ports for FlarePorts {
    fn declare(io: &mut Io) -> Self {
        let color = io.read("pre_aa", color::SCENE_COLOR);
        io.any_extent();
        let depth = io.read("depth", gbuffer::DEPTH);
        io.any_extent();
        let lenses = io.scene(helio_pass_lens::CAMERA_LENSES);
        let lights = io.scene(helio_light_api::SCENE_LIGHTS);
        let settings = io.maybe("flare_settings", helio_lens_api::FLARE_SETTINGS);
        let resolved = io.maybe("resolved", RESOLVED);
        let atlas = io.maybe("shadow_atlas", helio_light_api::SHADOW_ATLAS);
        let matrices = io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES);
        let aperture = io.maybe("portal_mask", helio_portal_api::PORTAL_MASK);
        io.any_extent();
        let dirt = io.host_maybe("dirt", DIRT);
        io.any_extent();
        let sun_maps = io.optional("sun_shadow_maps", helio_light_api::SUN_SHADOW_MAPS);
        let scene = OccluderScene::declare(io);
        let occluders = RayOccluderPorts::declare(io, scene);
        let glare = io.publish("glare", color::GLARE);
        Self {
            color,
            depth,
            lenses,
            lights,
            settings,
            resolved,
            atlas,
            matrices,
            aperture,
            dirt,
            sun_maps,
            occluders,
            glare,
        }
    }
}

pub struct LensFlarePass {
    decls: Vec<PortDecl>,
    io: FlarePorts,
    /// Whether any `camera_lenses` row enables a lens (read back when the rows
    /// change; live until known), and the frames since none did: with no
    /// lens the passes below dispatch zero groups, each a compute pass of its
    /// own, so after the flare has faded the pass records nothing.
    liveness: helio_core::SceneBufferLiveness,
    quiet_frames: u32,
    control: helio_core::shader::DeferredCompute,
    extract: helio_core::shader::DeferredCompute,
    downsample: helio_core::shader::DeferredCompute,
    sources_pipeline: helio_core::shader::DeferredCompute,
    response: helio_core::shader::DeferredCompute,
    temporal: helio_core::shader::DeferredCompute,
    control_layout: wgpu::BindGroupLayout,
    image_layout: wgpu::BindGroupLayout,
    optics_layout: wgpu::BindGroupLayout,
    temporal_layout: wgpu::BindGroupLayout,
    dispatch: wgpu::Buffer,
    sources: wgpu::Buffer,
    bright: Image,
    output: Image,
    /// This frame's response before temporal filtering.
    raw: Image,
    /// Last frame's filtered output (copied after the temporal pass).
    history: wgpu::Texture,
    history_view: wgpu::TextureView,
    /// dt seconds, history validity and what brings the history's pre-exposure
    /// to the frame's, written in prepare().
    temporal_params: wgpu::Buffer,
    /// The camera-cut count of the last frame prepared.
    cut_count: u32,
    /// The pre-exposure the history was stored with, in stops.
    history_ev: i32,
    dirt: wgpu::TextureView,
    dirt_texture: wgpu::Texture,
    /// Procedural dirt pixels, uploaded by the first recorded frame (the
    /// constructor has no queue).
    dirt_upload: Option<wgpu::Buffer>,
    dirt_sampler: wgpu::Sampler,
    /// What the lights' rays meet, where they say what reaches the lens
    /// ([`Self::traced`]); without, the shadow maps do.
    occluders: Option<Box<RayOccluders>>,
    shadow_sampler: wgpu::Sampler,
    fallback_camera: wgpu::Buffer,
    fallback_lights: wgpu::Buffer,
    fallback_matrices: wgpu::Buffer,
    /// The neutral 50 mm f/2.8 lens, for graphs without a lens pass.
    fallback_lens: wgpu::Buffer,
    fallback_depth: wgpu::TextureView,
    fallback_aperture: wgpu::TextureView,
    fallback_shadow: wgpu::TextureView,
    bindings: Option<(
        (BindingKey, [Option<wgpu::Buffer>; 5]),
        wgpu::BindGroup,
        Vec<wgpu::BindGroup>,
        wgpu::BindGroup,
        wgpu::BindGroup,
    )>,
}

/// The bind group of what the lights' rays meet.
const OCCLUDERS_GROUP: u32 = 2;

/// `shadow_visibility` from the shadow maps, and by rays.
const MAPS_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use lens_light_reach", "../shaders/lens_reach_maps.wgsl");
const RAYS_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use lens_light_reach", "../shaders/lens_reach_rays.wgsl");

/// The response shader's snippets, its lights cut by the shadow maps.
pub fn response_snippets() -> [ShaderSnippet; 5] {
    [
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_lens_api::FLARE_SNIPPET,
        helio_light_api::SHADOW_ATLAS_SNIPPET,
        helio_light_api::SHADOW_LOOKUP_SNIPPET,
        MAPS_SNIPPET,
    ]
}

/// The response shader with its lights traced
/// ([`traced_response_snippets`]), declaring what the rays meet, on a device
/// whose material textures are bound as `binding`.
pub fn traced_response_source(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n{}\n{}",
        helio_mats::vg_alpha::module_header(binding),
        RayOccluders::bindings_wgsl(binding, OccluderAlpha::OwnTable, OCCLUDERS_GROUP),
        include_str!("../shaders/lens_response.wgsl"),
    )
}

/// The snippets of [`traced_response_source`].
pub fn traced_response_snippets() -> Vec<ShaderSnippet> {
    let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
    snippets.extend([
        helio_light_api::LIGHT_LIST_SNIPPET,
        helio_lens_api::FLARE_SNIPPET,
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_RAY_SNIPPET,
        RAYS_SNIPPET,
    ]);
    snippets
}

impl LensFlarePass {
    /// Compatibility constructor: lights, queue and display format are unused.
    pub fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _lights_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        _surface_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_hdr(device, width, height)
    }

    /// A light reaches the lens past the shadow maps the frame publishes.
    pub fn new_hdr(device: &wgpu::Device, width: u32, height: u32) -> Self {
        Self::build(device, width, height, None)
    }

    /// A light reaches the lens past the frame's meshes, by rays, for a graph
    /// that draws no shadow maps (`helio_light_api::shadows_traced`). The device
    /// has ray queries.
    pub fn traced(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        let occluders = RayOccluders::new(
            device,
            queue,
            wgpu::ShaderStages::COMPUTE,
            OccluderAlpha::OwnTable,
        );
        Self::build(device, width, height, Some(Box::new(occluders)))
    }

    fn build(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        occluders: Option<Box<RayOccluders>>,
    ) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let uniform = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(FLARE_BINDING_SIZE),
            },
            count: None,
        };
        let sampled = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Lens image layout"),
            entries: &[
                uniform,
                sampled,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: OUTPUT_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let control_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Lens dispatch layout"),
            entries: &[
                uniform,
                sampled,
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(12 * LEVELS as u64),
                    },
                    count: None,
                },
            ],
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let mut optics_entries = vec![
            storage(0, true),
            storage(1, true),
            texture(
                2,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2,
            ),
            storage(6, false),
            texture(
                7,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D2,
            ),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: compute,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage(9, true),
            texture(
                10,
                wgpu::TextureSampleType::Uint,
                wgpu::TextureViewDimension::D2,
            ),
        ];
        if occluders.is_none() {
            optics_entries.extend([
                storage(3, true),
                texture(
                    4,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2Array,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: compute,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ]);
        }
        let optics_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Lens optics layout"),
            entries: &optics_entries,
        });
        let temporal_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Lens temporal layout"),
            entries: &[
                uniform,
                sampled,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: OUTPUT_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                texture(
                    4,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let label = "Physical lens response";
        let shader = match &occluders {
            None => helio_core::shader::module_with(
                device,
                label,
                helio_core::include_wgsl!("../shaders/lens_response.wgsl"),
                &response_snippets(),
            ),
            Some(_) => helio_core::shader::module_with(
                device,
                label,
                &traced_response_source(helio_mats::MaterialBindingConfig::for_device(device)),
                &traced_response_snippets(),
            ),
        };
        let pipeline = |entry, layouts: &[Option<&wgpu::BindGroupLayout>]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline_deferred(
                &device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let depth_texture = |label, layers: bool| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(if layers {
                        wgpu::TextureViewDimension::D2Array
                    } else {
                        wgpu::TextureViewDimension::D2
                    }),
                    ..Default::default()
                })
        };
        let (dirt_texture, dirt_upload) = procedural_dirt(device);
        let (w, h) = reduced_size(width, height);
        let history = history_texture(device, w, h);
        let (decls, io) = FlarePorts::declared(Vec::new());
        Self {
            decls,
            io,
            liveness: helio_core::SceneBufferLiveness::with_row_predicate(|row| {
                row.get(4..8).is_some_and(|word| word != [0, 0, 0, 0])
            }),
            quiet_frames: 0,
            control: pipeline("cs_control", &[Some(&control_layout)]),
            extract: pipeline("cs_extract", &[Some(&image_layout), Some(&optics_layout)]),
            downsample: pipeline("cs_downsample", &[Some(&image_layout)]),
            sources_pipeline: match &occluders {
                None => pipeline("cs_sources", &[Some(&image_layout), Some(&optics_layout)]),
                Some(rays) => pipeline(
                    "cs_sources",
                    &[
                        Some(&image_layout),
                        Some(&optics_layout),
                        Some(rays.layout()),
                    ],
                ),
            },
            response: pipeline("cs_response", &[Some(&image_layout), Some(&optics_layout)]),
            temporal: pipeline(
                "cs_temporal",
                &[Some(&temporal_layout), Some(&optics_layout)],
            ),
            control_layout,
            image_layout,
            optics_layout,
            temporal_layout,
            dispatch: buffer(
                "Lens indirect dispatch",
                12 * LEVELS as u64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            sources: buffer(
                "Lens analytic sources",
                LENS_SOURCES_SIZE,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            bright: Image::with_levels(device, w, h, LEVELS, "Lens reduced radiance"),
            output: Image::new(device, w, h, "Lens response HDR"),
            raw: Image::new(device, w, h, "Lens response raw"),
            history: history.0,
            history_view: history.1,
            cut_count: 0,
            history_ev: 0,
            temporal_params: buffer(
                "Lens temporal params",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            dirt: dirt_texture.create_view(&Default::default()),
            dirt_texture,
            dirt_upload: Some(dirt_upload),
            occluders,
            dirt_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Lens dirt sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            shadow_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Lens shadow sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            }),
            // Zero cameras/lights: the source scan finds no light and exits.
            fallback_camera: buffer(
                "Lens neutral camera",
                2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            fallback_lights: buffer(
                "Lens no lights",
                helio_light_api::GPU_LIGHT_BYTES as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            fallback_matrices: buffer("Lens no shadow matrices", 96, wgpu::BufferUsages::STORAGE),
            fallback_lens: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Lens neutral optics"),
                contents: bytemuck::bytes_of(&ResolvedLens::default()),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            fallback_depth: depth_texture("Lens neutral depth", false),
            fallback_aperture: helio_portal_api::empty_aperture_mask(device),
            fallback_shadow: depth_texture("Lens empty shadow atlas", true),
            bindings: None,
        }
    }

    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.output.view
    }

    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let (w, h) = reduced_size(width, height);
        if (self.output.texture.width(), self.output.texture.height()) != (w, h) {
            self.bright = Image::with_levels(device, w, h, LEVELS, "Lens reduced radiance");
            self.output = Image::new(device, w, h, "Lens response HDR");
            self.raw = Image::new(device, w, h, "Lens response raw");
            (self.history, self.history_view) = history_texture(device, w, h);
            self.bindings = None;
        }
    }

    /// This frame's filtered source image (pyramid level 0) becomes next
    /// frame's reprojected history.
    fn store_history(&self, cmds: &mut CommandRecorder<'_>) {
        cmds.copy_texture_to_texture(
            self.bright.texture.as_image_copy(),
            self.history.as_image_copy(),
            self.history.size(),
        );
    }

    fn clear(&self, cmds: &mut CommandRecorder<'_>) {
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &self.output.view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })];
        // Fast clear guarantees no stale response when disabled or resources vanish.
        let _pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Lens clear"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        input: Option<&wgpu::TextureView>,
        settings: Option<&wgpu::Buffer>,
        optics: OpticsInputs<'_>,
    ) {
        if let Some(upload) = self.dirt_upload.take() {
            cmds.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &upload,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(DIRT_SIZE * 4),
                        rows_per_image: Some(DIRT_SIZE),
                    },
                },
                self.dirt_texture.as_image_copy(),
                wgpu::Extent3d {
                    width: DIRT_SIZE,
                    height: DIRT_SIZE,
                    depth_or_array_layers: 1,
                },
            );
        }
        if let Some(input) = input {
            self.resize(device, input.texture().width(), input.texture().height());
        }
        self.clear(cmds);
        // A short settings buffer fails closed without an out-of-bounds uniform binding.
        let (Some(input), Some(settings)) = (
            input,
            settings.filter(|b| {
                b.size() >= FLARE_BINDING_SIZE && b.usage().contains(wgpu::BufferUsages::UNIFORM)
            }),
        ) else {
            return;
        };
        let camera = optics.camera.unwrap_or(&self.fallback_camera);
        let lights = optics.lights.unwrap_or(&self.fallback_lights);
        let matrices = optics.shadow_matrices.unwrap_or(&self.fallback_matrices);
        let depth = optics.depth.unwrap_or(&self.fallback_depth);
        let aperture = optics.aperture_mask.unwrap_or(&self.fallback_aperture);
        let shadow = optics.shadow_atlas.unwrap_or(&self.fallback_shadow);
        let dirt = optics.dirt.unwrap_or(&self.dirt);
        let lens = optics.lens.unwrap_or(&self.fallback_lens);
        // Bind groups are cached per GPU handle; comparing handles, not
        // pointers, is safe across TSR's rotating outputs and resize.
        let key = (
            [
                Some(input.clone()),
                Some(self.output.view.clone()),
                Some(depth.clone()),
                Some(shadow.clone()),
                Some(dirt.clone()),
                Some(aperture.clone()),
            ],
            [
                Some(settings.clone()),
                Some(camera.clone()),
                Some(lights.clone()),
                Some(matrices.clone()),
                Some(lens.clone()),
            ],
        );
        if self.bindings.as_ref().map(|(k, ..)| k) != Some(&key) {
            let uniform = || {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: settings,
                    offset: 0,
                    size: wgpu::BufferSize::new(FLARE_BINDING_SIZE),
                })
            };
            let control = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lens control bindings"),
                layout: &self.control_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.bright.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.dispatch.as_entire_binding(),
                    },
                ],
            });
            let images = |src, dst| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lens image bindings"),
                    layout: &self.image_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(src),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(dst),
                        },
                    ],
                })
            };
            // Extract, blend with reprojected history into level 0, build the
            // pyramid, then respond from it.
            let mut steps = vec![images(input, &self.raw.view)];
            for level in 1..LEVELS as usize {
                steps.push(images(
                    &self.bright.levels[level - 1],
                    &self.bright.levels[level],
                ));
            }
            steps.push(images(&self.bright.view, &self.output.view));
            let mut optics_entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.sources.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(dirt),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&self.dirt_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: lens.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(aperture),
                },
            ];
            if self.occluders.is_none() {
                optics_entries.extend([
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: matrices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(shadow),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                ]);
            }
            let optics_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lens optics bindings"),
                layout: &self.optics_layout,
                entries: &optics_entries,
            });
            let temporal_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lens temporal bindings"),
                layout: &self.temporal_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.raw.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.bright.levels[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.history_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.temporal_params.as_entire_binding(),
                    },
                ],
            });
            self.bindings = Some((key, control, steps, optics_group, temporal_group));
        }
        let (_, control, steps, optics_group, temporal_group) = self.bindings.as_ref().unwrap();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Lens enable dispatch"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.control);
            pass.set_bind_group(0, control, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let response_step = steps.len() - 1;
        {
            // Classify scene lights into analytic lens sources. One workgroup;
            // it writes an empty list when the lens or light sources are off.
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Lens light sources"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sources_pipeline);
            pass.set_bind_group(0, &steps[response_step], &[]);
            pass.set_bind_group(1, optics_group, &[]);
            if let Some(occluders) = optics.occluders {
                pass.set_bind_group(OCCLUDERS_GROUP, occluders, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        // Every dispatch is GPU-sized: zero groups when the lens is off.
        for (step, bindings) in steps.iter().enumerate() {
            let (pipeline, offset, label) = if step == 0 {
                (&self.extract, 0, "Lens HDR extraction")
            } else if step < response_step {
                (&self.downsample, 12 * step as u64, "Lens pyramid")
            } else {
                (&self.response, 0, "Lens optical response")
            };
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            if step == 0 || step == response_step {
                pass.set_bind_group(1, optics_group, &[]);
            }
            pass.dispatch_workgroups_indirect(&self.dispatch, offset);
            drop(pass);
            if step == 0 {
                // Blend this frame's extracted light with the reprojected
                // history into pyramid level 0, then keep it as next history.
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Lens temporal source"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal);
                pass.set_bind_group(0, temporal_group, &[]);
                pass.set_bind_group(1, optics_group, &[]);
                pass.dispatch_workgroups_indirect(&self.dispatch, 0);
                drop(pass);
                self.store_history(cmds);
            }
        }
    }
}

/// Zero-initialised, so the first frame fades in from black.
fn history_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Lens response history"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OUTPUT_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// Quarter resolution, but never below what the `LEVELS`-deep radiance
/// pyramid needs (16 px per side): tiny targets otherwise request more mips
/// than the texture can hold, which is a validation error.
fn reduced_size(width: u32, height: u32) -> (u32, u32) {
    let min_side = 1 << (LEVELS - 1);
    (
        width.max(1).div_ceil(4).max(min_side),
        height.max(1).div_ceil(4).max(min_side),
    )
}

/// Deterministic procedural front-element dirt: soft smudges and fine specks
/// on a faint haze, luminance roughly 0..1. Replace with [`DIRT`].
fn procedural_dirt(device: &wgpu::Device) -> (wgpu::Texture, wgpu::Buffer) {
    let size = DIRT_SIZE as usize;
    let mut value = vec![0.04f32; size * size];
    let mut state: u64 = 0x5eed_1e45_c0ff_ee01;
    let mut random = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32) / (1u64 << 31) as f32
    };
    // (count, min radius, max radius, strength): smudges, then specks.
    for (count, r_min, r_max, strength) in [(28, 18.0, 70.0, 0.35), (140, 1.5, 5.0, 0.6)] {
        for _ in 0..count {
            let (cx, cy) = (random() * size as f32, random() * size as f32);
            let radius = r_min + (r_max - r_min) * random();
            let amount = strength * (0.4 + 0.6 * random());
            let r = radius.ceil() as i32 + 1;
            for dy in -r..=r {
                for dx in -r..=r {
                    let d = ((dx * dx + dy * dy) as f32).sqrt() / radius;
                    if d >= 1.0 {
                        continue;
                    }
                    let x = (cx as i32 + dx).rem_euclid(size as i32) as usize;
                    let y = (cy as i32 + dy).rem_euclid(size as i32) as usize;
                    let falloff = (1.0 - d * d).powi(2);
                    value[y * size + x] += amount * falloff;
                }
            }
        }
    }
    let texels: Vec<u8> = value
        .iter()
        .flat_map(|v| {
            let c = (v.min(1.0) * 255.0) as u8;
            [c, c, c, 255]
        })
        .collect();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Lens procedural dirt"),
        size: wgpu::Extent3d {
            width: DIRT_SIZE,
            height: DIRT_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let upload = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Lens dirt upload"),
        size: texels.len() as u64,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    upload
        .slice(..)
        .get_mapped_range_mut()
        .expect("mapped at creation")
        .copy_from_slice(&texels);
    upload.unmap();
    (texture, upload)
}

impl RenderPass for LensFlarePass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        // A live lens occludes its flare through the maps.
        if self.quiet_frames <= QUIET_FRAMES && self.occluders.is_none() {
            demands.demand(self.io.sun_maps);
        }
    }

    fn name(&self) -> &'static str {
        "LensFlare"
    }
    fn prepare(&mut self, ctx: &helio_core::PrepareContext) -> HelioResult<()> {
        // History starts black and stays valid, so the lens fades in rather
        // than popping on the first frame or after being enabled.
        let rows = ctx.rows(self.io.lenses);
        self.liveness.update(ctx.device, ctx.queue, rows.as_ref());
        let live = rows.is_some_and(|handle| self.liveness.maybe_live(&handle));
        self.quiet_frames = if live {
            0
        } else {
            self.quiet_frames.saturating_add(1)
        };
        // The response history of before a camera cut is another shot's.
        let cuts = ctx.camera_data.cut_count();
        let valid = std::mem::replace(&mut self.cut_count, cuts) == cuts;
        let ev = ctx.camera_data.pre_exposure_ev();
        let params = [
            ctx.delta_time.max(0.0),
            f32::from(u8::from(valid)),
            ((ev - self.history_ev) as f32).exp2(),
            0.0,
        ];
        // A frame that is not drawn stores no history.
        if self.quiet_frames <= QUIET_FRAMES {
            self.history_ev = ev;
        }
        ctx.queue
            .write_buffer(&self.temporal_params, 0, bytemuck::cast_slice(&params));
        Ok(())
    }
    fn on_resize(&mut self, device: &wgpu::Device, size: helio_core::RenderSize) {
        let [width, height] = size.internal;
        self.resize(device, width, height);
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.io.glare, &self.output.view);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.quiet_frames > QUIET_FRAMES {
            return Ok(());
        }
        let input = ctx.view(self.io.color);
        let depth = ctx.view(self.io.depth);
        let lights = ctx.buffer(self.io.lights);
        let settings = ctx.try_buffer(self.io.settings);
        let lens = ctx.try_buffer(self.io.resolved);
        let aperture = ctx.try_view(self.io.aperture);
        let atlas = ctx.try_view(self.io.atlas);
        let matrices = ctx.try_buffer(self.io.matrices);
        let dirt = ctx.try_view(self.io.dirt);
        let occluders = self
            .occluders
            .as_ref()
            .map(|rays| rays.bind_group(ctx, &self.io.occluders));
        let optics = OpticsInputs {
            occluders: occluders.as_ref(),
            camera: Some(ctx.camera),
            lights: Some(&lights),
            depth: Some(&depth),
            aperture_mask: aperture.as_ref(),
            shadow_matrices: matrices.as_ref(),
            shadow_atlas: atlas.as_ref(),
            dirt: dirt.as_ref(),
            lens: lens.as_ref(),
        };
        // Must follow fog/TSR on the graphics encoder. The separate compute
        // encoder is submitted BEFORE graphics and would sample stale HDR.
        self.record(
            ctx.device,
            &mut ctx.graphics_cmds(),
            Some(&input),
            settings.as_ref(),
            optics,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
