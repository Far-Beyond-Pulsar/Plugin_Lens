//! The GPU half of a camera's lens: its rows, the element blocks it owns, and the view optics the renderer asks for.

use super::*;

use helio_pass_lens::ray_map::{RayMap, applied_overscan, field_of_view_y};
use helio_pass_lens::{
    BundledLens, FOCUS_AUTO_POINT, FOCUS_MANUAL, FOCUS_ON_TARGET, LensElementRow, LensRegion,
    LensRow, MAX_LENS_ELEMENTS, ProjectionModel, bundled_rays, element_kind, user,
};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scene_model::object_ref::NamedObject;
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const _: () = assert!(LENS_ELEMENT_SLOTS as u32 <= MAX_LENS_ELEMENTS);

/// The SceneDB buffers this component writes: the lens source rows and the
/// lens pass's element rows.
/// The authored lens's source rows, which the environment join publishes as
/// the `camera_lenses` the pass reads.
pub const CAMERA_LENS_SOURCES_BUFFER: &str = "camera_lens_sources";

pub const LENS_ELEMENTS_BUFFER: &str = "lens_elements";

/// Registers the lens GPU columns on the host's store; the lens stays off
/// without this.
pub fn register_lens_gpu_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    CameraLensSourceRow::register_gpu_columns_growable(store, 4, device);
    LensElementGpuRow::register_gpu_columns_growable(store, 4 * LENS_ELEMENT_SLOTS as u32, device);
}

/// The packed GPU component a lens buffer holds, for a host that checks its
/// registered buffers' schemas; `None` for any other key.
pub fn lens_buffer_component_id(key: &str) -> Option<pulsar_scenedb::component::ComponentId> {
    match key {
        CAMERA_LENS_SOURCES_BUFFER => Some(CameraLensSourceRow::packed_gpu_component_id()),
        LENS_ELEMENTS_BUFFER => Some(LensElementGpuRow::packed_gpu_component_id()),
        _ => None,
    }
}

/// The lens pass's element row ([`LensElementRow`], the
/// [`helio_pass_lens::LENS_ELEMENTS`] contract) as the SceneDB record this
/// component's dispatch writes into `lens_elements`. Helio defines rows, not
/// components; this is Pulsar's producer for that contract, field for field.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "lens_elements")]
pub struct LensElementGpuRow {
    #[gpu]
    pub kind: u32,
    #[gpu]
    pub region_kind: u32,
    #[gpu]
    pub region_count: u32,
    #[gpu]
    pub flags: u32,
    #[gpu]
    pub feather: f32,
    #[gpu]
    pub _pad0: f32,
    #[gpu]
    pub _pad1: f32,
    #[gpu]
    pub _pad2: f32,
    #[gpu]
    pub params: [f32; 16],
    #[gpu]
    pub region: [f32; 16],
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<LensElementGpuRow>() == size_of::<LensElementRow>());
    assert!(align_of::<LensElementGpuRow>() == align_of::<LensElementRow>());
    assert!(offset_of!(LensElementGpuRow, kind) == offset_of!(LensElementRow, kind));
    assert!(offset_of!(LensElementGpuRow, region_kind) == offset_of!(LensElementRow, region_kind));
    assert!(
        offset_of!(LensElementGpuRow, region_count) == offset_of!(LensElementRow, region_count)
    );
    assert!(offset_of!(LensElementGpuRow, flags) == offset_of!(LensElementRow, flags));
    assert!(offset_of!(LensElementGpuRow, feather) == offset_of!(LensElementRow, feather));
    assert!(offset_of!(LensElementGpuRow, params) == offset_of!(LensElementRow, params));
    assert!(offset_of!(LensElementGpuRow, region) == offset_of!(LensElementRow, region));
    helio_pass_lens::LENS_ELEMENTS.assert_producer::<LensElementGpuRow>(LENS_ELEMENTS_BUFFER);
};

impl From<LensElementRow> for LensElementGpuRow {
    fn from(row: LensElementRow) -> Self {
        bytemuck::cast(row)
    }
}

/// A camera lens's source row: the pass's [`LensRow`] row, bit for
/// bit (`enabled` 0 when the authored component is disabled). The
/// environment join places it into `camera_lenses`.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "camera_lens_sources")]
pub struct CameraLensSourceRow {
    /// The 192 bytes of the row, in twelve four-word groups (reflection
    /// registers only these array shapes).
    #[gpu]
    pub words0: [u32; 4],
    #[gpu]
    pub words1: [u32; 4],
    #[gpu]
    pub words2: [u32; 4],
    #[gpu]
    pub words3: [u32; 4],
    #[gpu]
    pub words4: [u32; 4],
    #[gpu]
    pub words5: [u32; 4],
    #[gpu]
    pub words6: [u32; 4],
    #[gpu]
    pub words7: [u32; 4],
    #[gpu]
    pub words8: [u32; 4],
    #[gpu]
    pub words9: [u32; 4],
    #[gpu]
    pub words10: [u32; 4],
    #[gpu]
    pub words11: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<CameraLensSourceRow>() == std::mem::size_of::<LensRow>());

impl CameraLensSourceRow {
    pub fn of(lens: &LensRow) -> Self {
        bytemuck::pod_read_unaligned(bytemuck::bytes_of(lens))
    }
}

impl LensPrescriptionChoice {
    /// The bundled lens this chooses.
    pub fn bundled(self) -> BundledLens {
        match self {
            Self::ThinLens50F2 => BundledLens::ThinLens50F2,
            Self::CookeTriplet50F5 => BundledLens::CookeTriplet50F5,
            Self::DoubleGauss50F2 => BundledLens::DoubleGauss50F2,
        }
    }

    /// Its layer of the bundled bank, for the element's `params[0]`.
    pub fn layer(self) -> u32 {
        self.bundled().layer()
    }
}

impl LensProjectionModel {
    fn to_pass(self) -> ProjectionModel {
        match self {
            Self::Rectilinear => ProjectionModel::Rectilinear,
            Self::Equidistant => ProjectionModel::Equidistant,
            Self::Equisolid => ProjectionModel::Equisolid,
            Self::Orthographic => ProjectionModel::Orthographic,
            Self::Stereographic => ProjectionModel::Stereographic,
            Self::KannalaBrandt => ProjectionModel::KannalaBrandt,
            Self::Panini => ProjectionModel::Panini,
            Self::Cylindrical => ProjectionModel::Cylindrical,
        }
    }
}

impl LensElementProps {
    /// The 16 parameters of a user element, in order.
    fn user_params(&self) -> [f32; 16] {
        [
            self.user_p0,
            self.user_p1,
            self.user_p2,
            self.user_p3,
            self.user_p4,
            self.user_p5,
            self.user_p6,
            self.user_p7,
            self.user_p8,
            self.user_p9,
            self.user_p10,
            self.user_p11,
            self.user_p12,
            self.user_p13,
            self.user_p14,
            self.user_p15,
        ]
    }

    fn region(&self) -> ([[f32; 2]; 4], usize) {
        (
            [
                [self.p0_x, self.p0_y],
                [self.p1_x, self.p1_y],
                [self.p2_x, self.p2_y],
                [self.p3_x, self.p3_y],
            ],
            self.polygon_vertices.clamp(3, 4) as usize,
        )
    }

    /// The pass row of this element. A disabled element is an inert row.
    pub fn to_row(&self) -> LensElementRow {
        if !self.enabled {
            return bytemuck::Zeroable::zeroed();
        }
        let (vertices, count) = self.region();
        let region = match self.shape {
            LensRegionShape::FullFrame => LensRegion::FullFrame,
            LensRegionShape::HalfPlane => LensRegion::HalfPlane {
                angle: self.angle_deg.to_radians(),
                offset: self.offset,
            },
            LensRegionShape::Ellipse => LensRegion::Ellipse {
                center: [self.center_x, self.center_y],
                radii: [self.radius_x, self.radius_y],
                rotation: self.angle_deg.to_radians(),
            },
            LensRegionShape::Polygon => LensRegion::Polygon(&vertices[..count]),
            LensRegionShape::RadialBand => LensRegion::RadialBand {
                r0: self.inner_radius,
                r1: self.outer_radius,
                center: [self.center_x, self.center_y],
            },
            LensRegionShape::Mask => LensRegion::MaskChannel {
                layer: self.mask_layer,
                channel: self.mask_channel.min(3),
                invert: self.mask_invert,
            },
        };
        let mut row = match self.kind {
            LensElementKind::Diopter => {
                let mut row = LensElementRow::diopter(self.focus_m, region)
                    .with_seam_darkening(self.seam_darkening);
                if self.mount_distance_m > 0.0 {
                    row = row.with_mount_distance(self.mount_distance_m);
                }
                row
            }
            LensElementKind::SweetSpot => LensElementRow::sweet_spot(self.extra_blur_px, region),
            LensElementKind::Pupil => {
                let mut row = LensElementRow::pupil(region);
                row = row.with_aperture_texture(
                    self.aperture_texture_layer,
                    self.aperture_texture_amount,
                );
                if !self.inherit_iris {
                    row = row.with_iris(
                        self.blades,
                        self.blade_curvature,
                        self.iris_rotation_deg.to_radians(),
                    );
                }
                row.with_f_number_rounding(self.round_until_f_number)
                    .with_anamorphic(self.squeeze.max(1.0))
                    .with_cats_eye(self.cats_eye, self.barrel_radius)
                    .with_swirl(self.swirl)
                    .with_spherical_aberration(self.spherical, self.spherical_asymmetry)
                    .with_onion_rings(self.onion_amplitude, self.onion_rings)
                    .with_apodization(self.apodization)
                    .with_central_obstruction(self.obstruction)
            }
            LensElementKind::LongitudinalCa => LensElementRow::longitudinal_ca(
                self.red_shift_dpt,
                self.green_shift_dpt,
                self.blue_shift_dpt,
                region,
            ),
            LensElementKind::Projection => {
                let mut row = LensElementRow::projection(self.projection_model.to_pass(), region);
                match self.projection_model {
                    LensProjectionModel::KannalaBrandt => {
                        row = row
                            .with_kannala_brandt([self.kb_k1, self.kb_k2, self.kb_k3, self.kb_k4]);
                    }
                    LensProjectionModel::Panini => {
                        row = row.with_panini(self.panini_distance, self.panini_compression);
                    }
                    _ => {}
                }
                row
            }
            LensElementKind::BrownConrady => LensElementRow::brown_conrady(
                [
                    self.bc_k1, self.bc_k2, self.bc_k3, self.bc_k4, self.bc_k5, self.bc_k6,
                ],
                [self.bc_p1, self.bc_p2],
                region,
            ),
            LensElementKind::Division => {
                LensElementRow::division(self.division_l1, self.division_l2, region)
            }
            LensElementKind::AnamorphicDistortion => LensElementRow::anamorphic_distortion(
                [self.mumps_kx1, self.mumps_kx2],
                [self.mumps_ky1, self.mumps_ky2],
                region,
            ),
            LensElementKind::AnamorphicSqueeze => {
                LensElementRow::anamorphic_squeeze(self.squeeze.max(0.1), region)
            }
            LensElementKind::Shift => LensElementRow::shift(self.shift_x, self.shift_y, region),
            LensElementKind::Keystone => {
                LensElementRow::keystone(self.keystone_x, self.keystone_y, region)
            }
            LensElementKind::FocusBreathing => {
                let mut row = LensElementRow::focus_breathing(self.breathing_per_dpt, region);
                row.params[helio_pass_lens::breathing::REFERENCE_DIOPTRES] =
                    self.breathing_reference_dpt;
                row
            }
            LensElementKind::Prism => {
                let mut row = LensElementRow::prism(
                    self.prism_count.clamp(2, 8),
                    self.prism_offset,
                    self.prism_angle_deg.to_radians(),
                    region,
                )
                .with_prism_spin(self.prism_spin_deg.to_radians())
                .with_prism_falloff(self.prism_falloff);
                if self.prism_ring {
                    row = row.with_prism_ring();
                }
                row
            }
            LensElementKind::LateralCa => {
                LensElementRow::lateral_ca(self.lateral_ca_d1, self.lateral_ca_d2, region)
            }
            LensElementKind::FlatPort => {
                LensElementRow::flat_port(self.port_index, self.port_dispersion, region)
            }
            LensElementKind::DomePort => {
                use helio_pass_lens::dome_port;
                let mut row =
                    LensElementRow::dome_port(self.dome_radius_m, self.dome_pupil_offset_m, region);
                row.params[dome_port::INDEX] = self.port_index;
                row.params[dome_port::DISPERSION] = self.port_dispersion;
                row.params[dome_port::CURVATURE] = self.dome_curvature;
                row
            }
            LensElementKind::NaturalVignette => {
                LensElementRow::natural_vignette(self.natural_vignette_amount, region)
            }
            LensElementKind::OpticalVignette => LensElementRow::optical_vignette(
                self.cats_eye,
                self.barrel_radius,
                self.vignette_reference_f_number,
                region,
            ),
            LensElementKind::MechanicalVignette => {
                if self.hood_rectangular {
                    LensElementRow::matte_box(
                        [self.hood_size_x, self.hood_size_y],
                        self.hood_rotation_deg.to_radians(),
                        self.hood_feather,
                        region,
                    )
                } else {
                    LensElementRow::circular_hood(self.hood_size_x, self.hood_feather, region)
                }
            }
            LensElementKind::NdFilter => LensElementRow::nd_filter(self.nd_stops, region),
            LensElementKind::GraduatedNd => LensElementRow::graduated_nd(
                self.grad_nd_stops,
                self.grad_nd_angle_deg.to_radians(),
                self.grad_nd_offset,
                self.grad_nd_softness,
                [self.tint_r, self.tint_g, self.tint_b],
                region,
            ),
            LensElementKind::ColorFilter => LensElementRow::color_filter(
                [self.tint_r, self.tint_g, self.tint_b],
                self.color_filter_amount,
                region,
            ),
            LensElementKind::TStopLoss => {
                LensElementRow::t_stop_loss(self.t_stop_loss_amount, region)
            }
            LensElementKind::SphericalGlow => {
                use helio_pass_lens::glow;
                let mut row = LensElementRow::spherical_glow(
                    self.glow_amount,
                    self.glow_reference_f_number,
                    self.glow_exponent,
                    self.glow_radius,
                    region,
                );
                row.params[glow::TAIL] = self.glow_tail;
                row
            }
            LensElementKind::Coma => {
                use helio_pass_lens::coma;
                let mut row = LensElementRow::coma(self.coma_amount, self.coma_length, region);
                row.params[coma::EXPONENT] = self.coma_exponent;
                row.params[coma::SHAPE] = self.coma_shape;
                row
            }
            LensElementKind::Astigmatism => {
                use helio_pass_lens::astigmatism;
                let mut row = LensElementRow::astigmatism(
                    self.astigmatism_amount,
                    self.astigmatism_minor_ratio,
                    region,
                );
                row.params[astigmatism::EXPONENT] = self.astigmatism_exponent;
                row
            }
            LensElementKind::CornerSoftness => {
                use helio_pass_lens::corner_softness;
                let mut row = LensElementRow::corner_softness(
                    self.corner_softness_sigma,
                    self.corner_softness_start,
                    region,
                );
                row.params[corner_softness::EXPONENT] = self.corner_softness_exponent;
                row
            }
            LensElementKind::Diffusion
            | LensElementKind::ProMist
            | LensElementKind::BlackProMist
            | LensElementKind::Glimmerglass
            | LensElementKind::Fog => {
                let (strength, radius) = (self.diffusion_strength, self.diffusion_radius);
                let mut row = match self.kind {
                    LensElementKind::ProMist => LensElementRow::pro_mist(strength, region),
                    LensElementKind::BlackProMist => {
                        LensElementRow::black_pro_mist(strength, region)
                    }
                    LensElementKind::Glimmerglass => LensElementRow::glimmerglass(strength, region),
                    LensElementKind::Fog => LensElementRow::fog(strength, region),
                    _ => LensElementRow::diffusion(strength, radius, region),
                };
                row.params[helio_pass_lens::diffusion::RADIUS] = radius;
                row = row.with_diffusion_tail(self.diffusion_tail);
                if self.kind == LensElementKind::Glimmerglass {
                    row = row.with_glint(self.glint_contrast);
                }
                row
            }
            LensElementKind::StarFilter => {
                let mut row = LensElementRow::star_filter(
                    self.star_points,
                    self.star_rotation_deg.to_radians(),
                    self.star_length,
                    self.star_intensity,
                    region,
                );
                row.params[helio_pass_lens::star::FALLOFF] = self.star_falloff;
                row
            }
            LensElementKind::Halation => {
                use helio_pass_lens::halation;
                let mut row =
                    LensElementRow::halation(self.halation_strength, self.halation_radius, region)
                        .with_halation_tint([
                            self.halation_tint_r,
                            self.halation_tint_g,
                            self.halation_tint_b,
                        ]);
                row.params[halation::TAIL] = self.halation_tail;
                row
            }
            LensElementKind::WaterDrops => LensElementRow::water_drops(
                self.drops_refraction,
                self.drops_normal_layer,
                self.drops_defocus,
                region,
            ),
            LensElementKind::Smear => LensElementRow::smear(
                self.smear_strength,
                self.smear_length,
                self.smear_angle_deg.to_radians(),
                region,
            ),
            LensElementKind::Dirt => {
                use helio_pass_lens::dirt;
                let mut row = LensElementRow::dirt(
                    self.dirt_strength,
                    self.dirt_radius,
                    self.dirt_loss,
                    region,
                );
                row.params[dirt::TAIL] = self.dirt_tail;
                row
            }
            LensElementKind::Prescription => {
                LensElementRow::prescription(self.prescription_lens.layer(), region)
                    .with_psf_amount(self.psf_amount)
            }
            LensElementKind::User => {
                let hooks = [
                    (self.user_map, user::MAP),
                    (self.user_transmission, user::TRANSMISSION),
                    (self.user_focus, user::FOCUS),
                    (self.user_spectral, user::SPECTRAL),
                ]
                .into_iter()
                .filter(|(on, _)| *on)
                .fold(0, |hooks, (_, bit)| hooks | bit);
                LensElementRow::user(hooks, self.user_params(), region)
            }
        };
        if self.shape == LensRegionShape::Mask {
            row = row.with_mask_transform(
                self.mask_scale,
                [self.mask_offset_u, self.mask_offset_v],
                self.mask_tile,
            );
        } else if !self.auto_feather {
            row = row.with_feather(self.feather.max(0.0));
        }
        debug_assert!(row.kind != element_kind::NONE);
        row
    }
}

impl CameraLensComponent {
    /// The pass rows: the lens, and its element rows from `element_first`
    /// (inert past the stack; at most [`LENS_ELEMENT_SLOTS`] elements).
    pub fn to_rows(&self, element_first: u32) -> (LensRow, [LensElementRow; LENS_ELEMENT_SLOTS]) {
        let lens = self.resolved();
        let mut elements = [bytemuck::Zeroable::zeroed(); LENS_ELEMENT_SLOTS];
        let mut row = LensRow::new(lens.view_id);
        row.enabled = u32::from(lens.enabled);
        if !lens.enabled {
            return (row, elements);
        }
        let count = lens.elements.len().min(LENS_ELEMENT_SLOTS);
        for (slot, element) in elements.iter_mut().zip(&lens.elements[..count]) {
            *slot = element.to_row();
        }
        row.focus_mode = match lens.focus_mode {
            LensFocusMode::Manual => FOCUS_MANUAL,
            LensFocusMode::AutoPoint => FOCUS_AUTO_POINT,
            LensFocusMode::Object => FOCUS_ON_TARGET,
        };
        row.quality = match lens.quality {
            LensGatherQuality::Economical => 0,
            LensGatherQuality::High => 1,
            LensGatherQuality::Ultra => 2,
        };
        row.focal_length_mm = lens.focal_length_mm.max(1.0);
        row.f_number = lens.f_number.max(0.5);
        row.t_stop = if lens.t_stop > 0.0 {
            lens.t_stop
        } else {
            row.f_number
        };
        row.sensor_width_mm = lens.sensor_width_mm.max(1.0);
        row.sensor_height_mm = lens.sensor_height_mm.max(0.0);
        row.focus_distance_m = lens.focus_distance_m.max(0.01);
        row.af_u = lens.af_u;
        row.af_v = lens.af_v;
        row.af_radius = lens.af_radius;
        row.af_speed = lens.af_speed;
        row.max_coc_px = lens.max_coc_px;
        row.element_first = element_first;
        row.element_count = count as u32;
        row.tilt_angle = lens.tilt_deg.to_radians();
        row.tilt_axis = lens.tilt_axis_deg.to_radians();
        row.field_curvature = lens.field_curvature_dpt;
        row.aperture_blades = lens.aperture_blades;
        row.aperture_rotation = lens.aperture_rotation_deg.to_radians();
        row.flare = lens.flare.to_row();
        (row, elements)
    }
}

/// Where each lens's element block lives in `lens_elements`: blocks of
/// [`LENS_ELEMENT_SLOTS`] rows from a free list, per GPU store. It also holds
/// what the lens's view optics were derived for, see
/// [`camera_lens_view_overscan`] and [`camera_lens_view_fov`].
#[derive(Default)]
struct ElementBlocks {
    next: u32,
    free: Vec<u32>,
    by_lens_row: HashMap<u32, u32>,
    /// By lens row: what its row was last derived with.
    optics: HashMap<u32, ViewOptics>,
    /// By lens row: the object its lens last focused on.
    targets: HashMap<u32, NamedObject>,
}

/// What a lens asks of its view's camera, for one image aspect.
#[derive(Clone, Debug)]
pub(super) struct ViewOptics {
    /// Image width over height these were derived for.
    aspect: f32,
    /// [`applied_overscan`]: what the camera widens by and the pass crops.
    overscan: f32,
    /// [`field_of_view_y`]: the vertical field of view, radians.
    pub(super) fov_y: f32,
    /// Where each place of the image looks; `None` for a lens that bends
    /// nothing and needs no overscan.
    ray_map: Option<Arc<RayMap>>,
}

impl ElementBlocks {
    fn block_of(&mut self, lens_row: u32) -> u32 {
        if let Some(&block) = self.by_lens_row.get(&lens_row) {
            return block;
        }
        let block = self.free.pop().unwrap_or_else(|| {
            let block = self.next;
            self.next += 1;
            block
        });
        self.by_lens_row.insert(lens_row, block);
        block
    }

    fn release(&mut self, lens_row: u32) -> Option<u32> {
        self.optics.remove(&lens_row);
        self.targets.remove(&lens_row);
        let block = self.by_lens_row.remove(&lens_row)?;
        self.free.push(block);
        Some(block)
    }
}

static BLOCKS: Mutex<Option<HashMap<usize, ElementBlocks>>> = Mutex::new(None);

fn with_blocks<T>(mirror: &GpuMirrorHandle, f: impl FnOnce(&mut ElementBlocks) -> T) -> T {
    let key = mirror.store() as *const SceneGpuStore as usize;
    let mut blocks = BLOCKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f(blocks
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_default())
}

fn camera_lens_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through `CameraLensComponent`'s own
    // `ComponentId`, with a pointer to a live value.
    let authored = unsafe { &*(data as *const CameraLensComponent) };
    let (block, aspect) = with_blocks(mirror, |blocks| {
        let aspect = blocks
            .optics
            .get(&row)
            .map_or(DEFAULT_ASPECT, |optics| optics.aspect);
        (blocks.block_of(row), aspect)
    });
    let first = block * LENS_ELEMENT_SLOTS as u32;
    let (mut lens, elements) = authored.to_rows(first);
    let optics = view_optics_of(&lens, &elements, aspect);
    // The camera widens its view by this much; the row tells the pass.
    lens.overscan = optics.overscan;
    with_blocks(mirror, |blocks| blocks.optics.insert(row, optics));
    pulsar_scenedb::gpu::write_derived_row(
        mirror,
        row,
        &CameraLensSourceRow::of(&lens),
        is_new_insert,
    );
    for (slot, element) in elements.iter().enumerate() {
        pulsar_scenedb::gpu::write_derived_row(
            mirror,
            first + slot as u32,
            &LensElementGpuRow::from(*element),
            is_new_insert,
        );
    }
}

/// The image aspect a lens row is derived for until the host says another
/// ([`camera_lens_view_overscan`]).
const DEFAULT_ASPECT: f32 = 16.0 / 9.0;

/// `aspect` when it is a usable width over height, else [`DEFAULT_ASPECT`].
pub(super) fn usable_aspect(aspect: f32) -> f32 {
    if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        DEFAULT_ASPECT
    }
}

/// What the lens `row` with its `elements` asks of the camera on an image of
/// the given width over height: its overscan and field of view. The bundled
/// prescriptions' ray maps are traced on first use (a lens with a
/// `Prescription` element waits for that once, in the background of the first
/// frames if the renderer started them, else here); a full-frame prescription's
/// effective focal length sets the field of view.
fn view_optics_of(row: &LensRow, elements: &[LensElementRow], aspect: f32) -> ViewOptics {
    let count = (row.element_count as usize).min(elements.len());
    let elements = &elements[..count];
    let rays = if elements
        .iter()
        .any(|e| e.kind == element_kind::PRESCRIPTION)
    {
        bundled_rays()
    } else {
        &[]
    };
    let overscan = applied_overscan(row, elements, aspect, rays);
    ViewOptics {
        aspect,
        overscan,
        fov_y: field_of_view_y(row, elements, aspect, rays),
        ray_map: (row.enabled != 0 && (overscan > 1.0 || elements.iter().any(bends)))
            .then(|| Arc::new(RayMap::with_rays(row, elements, aspect, rays))),
    }
}

/// Whether an element moves what the image shows. A prism does not here: it
/// shows several copies, and what is picked is the scene behind them.
fn bends(element: &LensElementRow) -> bool {
    (element_kind::PROJECTION..=element_kind::DOME_PORT).contains(&element.kind)
        && element.kind != element_kind::PRISM
        || element.kind == element_kind::PRESCRIPTION
}

/// The enabled lens on `object` itself (the lowest row, were there several):
/// the lens of a view whose camera is on it, whatever `view_id` it names.
fn object_lens(
    world: &pulsar_scenedb::World,
    object: pulsar_scenedb::Entity,
) -> Option<(pulsar_scenedb::Entity, &CameraLensComponent)> {
    pulsar_scene_model::attachments::enabled_components_of::<CameraLensComponent>(world, object)
        .into_iter()
        .filter(|(_, lens)| lens.enabled)
        .min_by_key(|(instance, _)| instance.index())
}

/// The lens of render view `view_id` looking through the camera on `object`,
/// with its row: the object's own, else the lowest enabled row of the view.
/// The pass picks the same one ([`camera_lens_selected_row`] tells it).
pub(super) fn view_lens(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
) -> Option<(pulsar_scenedb::Entity, &CameraLensComponent)> {
    object
        .and_then(|object| object_lens(world, object))
        .or_else(|| {
            pulsar_scene_model::attachments::enabled_components::<CameraLensComponent>(world)
                .filter(|(_, _, lens)| lens.enabled && lens.view_id == view_id)
                .min_by_key(|(instance, _, _)| instance.index())
                .map(|(instance, _, lens)| (instance, lens))
        })
}

/// The `camera_lenses` row of the lens on `object` (the view's camera), for
/// the pass to take before its `view_id` match; `None` where the object has
/// no enabled lens.
pub fn camera_lens_selected_row(
    world: &pulsar_scenedb::World,
    object: pulsar_scenedb::Entity,
) -> Option<u32> {
    object_lens(world, object).map(|(instance, _)| instance.index())
}

/// How far ahead of a view at `eye` looking along `forward` the object is that
/// the lens of render view `view_id` focuses on, in metres. `None` for a lens
/// with another focus mode, with a target that is not there (it is gone, or
/// was never named) or that is behind the view, and on a world with no GPU
/// mirror.
pub fn camera_lens_focus_target(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
    eye: glam::DVec3,
    forward: glam::Vec3,
) -> Option<f32> {
    /// A target nothing has the name of is looked for again after so many
    /// frames, as if each took this long.
    const FRAME: f32 = 1.0 / 60.0;
    let (row, lens) = view_lens(world, view_id, object)?;
    if lens.focus_mode != LensFocusMode::Object {
        return None;
    }
    let mirror = world.gpu_mirror()?;
    let target = with_blocks(mirror, |blocks| {
        blocks
            .targets
            .entry(row.index())
            .or_default()
            .find(world, &lens.focus_target, FRAME)
    })?;
    let away = world_matrix_of(world, target)?.w_axis.truncate() - eye;
    let distance = away.dot(forward.normalize_or_zero().as_dvec3()) as f32;
    (distance > 0.0).then_some(distance)
}

/// The lens instance that sets the field of view of render view `view_id`:
/// the view's lens, unless it opts out (`drive_field_of_view` off).
pub fn camera_lens_view_fov_source(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
) -> Option<pulsar_scenedb::Entity> {
    view_lens(world, view_id, object)
        .filter(|(_, lens)| lens.drive_field_of_view)
        .map(|(instance, _)| instance)
}

/// A focal length below this is more likely a mistake than an 8 mm fisheye.
pub const MIN_PLAUSIBLE_FOCAL_LENGTH_MM: f32 = 8.0;

/// The warning for a lens whose focal length (its preset's, unless it is
/// custom) is implausibly short.
pub fn camera_lens_focal_length_warning(lens: &CameraLensComponent) -> Option<String> {
    let focal = lens.to_rows(0).0.focal_length_mm;
    (focal < MIN_PLAUSIBLE_FOCAL_LENGTH_MM).then(|| {
        format!(
            "A {focal} mm focal length is under {MIN_PLAUSIBLE_FOCAL_LENGTH_MM} mm: \
             check it is meant, the view becomes extremely wide when the lens drives it."
        )
    })
}

/// The view optics of `lens` at `row` for `aspect`, as its GPU row was last
/// derived: the row is re-derived first when it was derived for another
/// aspect.
pub(super) fn mirrored_view_optics(
    mirror: &GpuMirrorHandle,
    row: u32,
    lens: &CameraLensComponent,
    aspect: f32,
) -> Option<ViewOptics> {
    let cached = |blocks: &mut ElementBlocks| blocks.optics.get(&row).cloned();
    if let Some(optics) = with_blocks(mirror, cached) {
        if optics.aspect == aspect {
            return Some(optics);
        }
    }
    with_blocks(mirror, |blocks| {
        // The dispatch derives the rest again for this aspect.
        blocks
            .optics
            .entry(row)
            .or_insert(ViewOptics {
                aspect,
                overscan: 1.0,
                fov_y: 0.0,
                ray_map: None,
            })
            .aspect = aspect;
    });
    camera_lens_dispatch(
        mirror,
        row,
        lens as *const CameraLensComponent as *const (),
        false,
    );
    with_blocks(mirror, cached)
}

/// The overscan the camera of render view `view_id` applies, for an image of
/// the given width over height: the factor to widen the projection's tangent
/// extent by (`helio::Camera::with_overscan`) so the view's lens, which maps
/// beyond the frame (a fisheye, a barrel distortion), reads real pixels
/// instead of the clamped edge. 1 for a view without an enabled lens, with a
/// lens that stays inside the frame, or on a world with no GPU mirror.
///
/// It also gives the lens pass the same factor, in the lens's GPU row, so the
/// pass crops the wider image back to the frame: call it once per frame,
/// before the world's GPU mirror is flushed and the frame rendered, and use
/// the result for that frame's camera. The overscan depends on the aspect
/// (the lens's field of view follows the sensor width across the image), so
/// the row is rewritten when the aspect changes. Renderers that share a view
/// id and a world but not an aspect (an editor viewport and a play-in-editor
/// window) take turns: each must call it right before its own frame.
pub fn camera_lens_view_overscan(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
    aspect: f32,
) -> f32 {
    let Some(mirror) = world.gpu_mirror() else {
        return 1.0;
    };
    let Some((row, lens)) = view_lens(world, view_id, object) else {
        return 1.0;
    };
    mirrored_view_optics(mirror, row.index(), lens, usable_aspect(aspect))
        .map_or(1.0, |optics| optics.overscan)
}

/// The vertical field of view, in radians, that the camera of render view
/// `view_id` renders for an image of the given width over height, as a
/// physical camera would: the view's lens's sensor width spans the image width
/// at its focal length (a full-frame `Prescription` element's effective focal
/// length when it has one), so the vertical extent follows from the aspect
/// (`helio_pass_lens::ray_map::field_of_view_y`). That is the field of view
/// the lens's ray map, focus field and flare are computed for.
///
/// `None` for a view without an enabled lens, or whose lens opts out
/// (`drive_field_of_view` off): the camera keeps its own field of view.
///
/// The host builds its frame projection with it before widening it by
/// [`camera_lens_view_overscan`], and calls both once per frame for the same
/// aspect (on a world with a GPU mirror the value is the one the lens's row
/// was last derived with, re-derived when the aspect changes).
pub fn camera_lens_view_fov(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
    aspect: f32,
) -> Option<f32> {
    let (row, lens) = view_lens(world, view_id, object)?;
    if !lens.drive_field_of_view {
        return None;
    }
    let aspect = usable_aspect(aspect);
    let optics = match world.gpu_mirror() {
        Some(mirror) => mirrored_view_optics(mirror, row.index(), lens, aspect)?,
        None => {
            let (row, elements) = lens.to_rows(0);
            view_optics_of(&row, &elements, aspect)
        }
    };
    (optics.fov_y.is_finite() && optics.fov_y > 0.0).then_some(optics.fov_y)
}

/// How the lens of render view `view_id` bends an image of the given width over
/// height: from a place in the image to the place in the straight image shown
/// there (both 0 to 1 from the top left), for the middle of the spectrum.
/// `None` for a view without an enabled lens, with one that bends nothing, or
/// on a world with no GPU mirror (nothing draws it).
///
/// It is the CPU twin of what the pass draws, with the same exceptions as
/// [`camera_lens_view_overscan`]: a project's own prescriptions and ray maps
/// and the breathing of an autofocusing lens exist only on the GPU.
pub fn camera_lens_view_ray_map(
    world: &pulsar_scenedb::World,
    view_id: u32,
    object: Option<pulsar_scenedb::Entity>,
    aspect: f32,
) -> Option<impl Fn([f32; 2]) -> [f32; 2] + Send + Sync + use<>> {
    let mirror = world.gpu_mirror()?;
    let (row, lens) = view_lens(world, view_id, object)?;
    let aspect = usable_aspect(aspect);
    let map = mirrored_view_optics(mirror, row.index(), lens, aspect)?.ray_map?;
    Some(move |[x, y]: [f32; 2]| {
        let [x, y] = map.scene_position([(x - 0.5) * aspect, y - 0.5], 0.0, None);
        [x / aspect + 0.5, y + 0.5]
    })
}

fn camera_lens_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<CameraLensSourceRow>(mirror, row);
    // A clear can arrive after its store entry was already removed (for
    // example during world teardown). Do not create an empty permanent entry
    // just to release a row, and drop the per-store bookkeeping once the last
    // lens has gone away.
    let key = mirror.store() as *const SceneGpuStore as usize;
    let block = {
        let mut stores = BLOCKS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(by_store) = stores.as_mut() else {
            return;
        };
        let block = by_store
            .get_mut(&key)
            .and_then(|blocks| blocks.release(row));
        if by_store
            .get(&key)
            .is_some_and(|blocks| blocks.by_lens_row.is_empty())
        {
            by_store.remove(&key);
        }
        block
    };
    if let Some(block) = block {
        let first = block * LENS_ELEMENT_SLOTS as u32;
        for slot in 0..LENS_ELEMENT_SLOTS as u32 {
            pulsar_scenedb::gpu::clear_derived_row::<LensElementGpuRow>(mirror, first + slot);
        }
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<CameraLensComponent>,
        dispatch: camera_lens_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<CameraLensComponent>,
        clear: camera_lens_clear,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_pass_lens::region_kind;
    use pulsar_reflection::EngineClass;

    #[test]
    fn the_default_lens_is_the_passes_neutral_lens() {
        let (row, elements) = CameraLensComponent::default().to_rows(0);
        let mut expected = LensRow::new(0);
        expected.t_stop = expected.f_number;
        assert_eq!(row, expected);
        assert!(elements.iter().all(|e| e.kind == element_kind::NONE));
    }

    #[test]
    fn a_disabled_lens_is_an_inert_row_with_no_elements() {
        let mut lens = CameraLensComponent::default();
        lens.preset = LensPreset::SplitDiopter2Way;
        lens.enabled = false;
        let (row, elements) = lens.to_rows(8);
        assert_eq!(row.enabled, 0);
        assert_eq!(row.element_count, 0);
        assert!(elements.iter().all(|e| e.kind == element_kind::NONE));
    }

    #[test]
    fn fields_reach_the_row_in_the_passes_units() {
        let mut lens = CameraLensComponent::default();
        lens.view_id = 3;
        lens.focal_length_mm = 85.0;
        lens.f_number = 1.4;
        lens.tilt_deg = 90.0;
        lens.tilt_axis_deg = 180.0;
        lens.aperture_rotation_deg = 45.0;
        lens.focus_mode = LensFocusMode::AutoPoint;
        lens.quality = LensGatherQuality::High;
        let (row, _) = lens.to_rows(16);
        assert_eq!(row.view_id, 3);
        assert_eq!(
            (row.focal_length_mm, row.f_number, row.t_stop),
            (85.0, 1.4, 1.4)
        );
        assert!((row.tilt_angle - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((row.tilt_axis - std::f32::consts::PI).abs() < 1e-6);
        assert!((row.aperture_rotation - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        assert_eq!((row.focus_mode, row.quality), (FOCUS_AUTO_POINT, 1));
        assert_eq!(row.element_first, 16);
    }

    #[test]
    fn element_rows_follow_the_stack_and_skip_disabled_ones() {
        let mut lens = CameraLensComponent::default();
        let mut off = LensElementProps::default();
        off.enabled = false;
        lens.elements = vec![
            LensElementProps::default(),
            off,
            LensElementProps {
                kind: LensElementKind::SweetSpot,
                shape: LensRegionShape::Ellipse,
                auto_feather: false,
                feather: 0.1,
                ..LensElementProps::default()
            },
        ];
        let (row, elements) = lens.to_rows(0);
        assert_eq!(row.element_count, 3);
        assert_eq!(elements[0].kind, element_kind::DIOPTER);
        assert_eq!(elements[0].region_kind, region_kind::HALF_PLANE);
        assert!(elements[0].feather < 0.0, "derived from the aperture");
        assert_eq!(elements[1].kind, element_kind::NONE, "disabled: inert");
        assert_eq!(elements[2].kind, element_kind::SWEET_SPOT);
        assert_eq!(elements[2].feather, 0.1);
        assert_eq!(elements[3].kind, element_kind::NONE);
    }

    #[test]
    fn pupil_and_chromatic_elements_carry_their_parameters() {
        use helio_pass_lens::pupil;
        let mut lens = CameraLensComponent::default();
        lens.elements = vec![
            LensElementProps {
                kind: LensElementKind::Pupil,
                shape: LensRegionShape::FullFrame,
                inherit_iris: false,
                blades: 9,
                blade_curvature: 0.5,
                squeeze: 1.8,
                cats_eye: 0.7,
                spherical: 0.4,
                obstruction: 0.3,
                ..LensElementProps::default()
            },
            LensElementProps {
                kind: LensElementKind::LongitudinalCa,
                shape: LensRegionShape::FullFrame,
                red_shift_dpt: -0.2,
                blue_shift_dpt: -0.1,
                ..LensElementProps::default()
            },
            LensElementProps {
                kind: LensElementKind::Pupil,
                shape: LensRegionShape::FullFrame,
                ..LensElementProps::default()
            },
        ];
        let (row, elements) = lens.to_rows(0);
        assert_eq!(row.element_count, 3);
        assert_eq!(elements[0].kind, element_kind::PUPIL);
        let p = &elements[0].params;
        assert_eq!((p[pupil::BLADES], p[pupil::CURVATURE]), (9.0, 0.5));
        assert_eq!((p[pupil::SQUEEZE], p[pupil::CATS_EYE]), (1.8, 0.7));
        assert_eq!((p[pupil::SPHERICAL], p[pupil::OBSTRUCTION]), (0.4, 0.3));
        assert_eq!(elements[1].kind, element_kind::LONGITUDINAL_CA);
        assert_eq!(&elements[1].params[..3], &[-0.2, 0.0, -0.1]);
        assert!(
            elements[2].params[pupil::BLADES] < 0.0,
            "inherits the lens iris"
        );
    }

    #[test]
    fn a_long_stack_is_clamped_to_the_block() {
        let mut lens = CameraLensComponent::default();
        lens.elements = vec![LensElementProps::default(); LENS_ELEMENT_SLOTS + 5];
        let (row, _) = lens.to_rows(0);
        assert_eq!(row.element_count as usize, LENS_ELEMENT_SLOTS);
    }

    #[test]
    fn polygon_regions_carry_their_vertices() {
        let mut lens = CameraLensComponent::default();
        lens.elements = vec![LensElementProps {
            shape: LensRegionShape::Polygon,
            polygon_vertices: 4,
            p3_x: 0.25,
            p3_y: 0.5,
            ..LensElementProps::default()
        }];
        let (_, elements) = lens.to_rows(0);
        assert_eq!(elements[0].region_kind, region_kind::POLYGON);
        assert_eq!(elements[0].region_count, 4);
        assert_eq!(&elements[0].region[6..8], &[0.25, 0.5]);
    }

    #[test]
    fn every_preset_has_data_and_resolves_to_valid_rows() {
        for preset in LensPreset::ALL {
            if *preset == LensPreset::Custom {
                assert!(preset.data().is_none());
                continue;
            }
            let data = preset
                .data()
                .unwrap_or_else(|| panic!("{preset:?} has no data"));
            assert!(!data.name.is_empty());
            assert!(data.elements.len() <= LENS_ELEMENT_SLOTS, "{}", data.name);
            let mut lens = CameraLensComponent::default();
            lens.preset = *preset;
            let (row, elements) = lens.to_rows(0);
            assert_eq!(row.focal_length_mm, data.focal_length_mm, "{}", data.name);
            assert_eq!(row.f_number, data.f_number, "{}", data.name);
            assert_eq!(
                row.element_count as usize,
                data.elements.len(),
                "{}",
                data.name
            );
            for element in &elements[..data.elements.len()] {
                assert_ne!(element.kind, element_kind::NONE, "{}", data.name);
                assert!(
                    element
                        .params
                        .iter()
                        .chain(&element.region)
                        .all(|v| v.is_finite()),
                    "{}",
                    data.name
                );
            }
        }
        let names: Vec<_> = LENS_PRESETS.iter().map(|p| p.name).collect();
        assert_eq!(
            names,
            [
                "Standard 50mm f/2.8",
                "Portrait 85mm f/1.4",
                "2-way split diopter",
                "3-way split diopter",
                "Tilt-shift miniature",
                "Lensbaby sweet spot",
                "Anamorphic 2x (oval bokeh, mumps, squeeze)",
                "Vintage Helios swirl",
                "8mm fisheye",
                "Underwater flat port",
                "Pro-Mist 1/4",
                "Black Pro-Mist 1/8",
                "Rainy lens",
                "Star filter 6pt",
                "Film halation",
                "Grad ND 3-stop",
                "Double Gauss 50mm f/2 (traced)",
            ]
        );
    }

    #[test]
    fn split_diopters_name_the_distance_they_bring_into_focus() {
        let two = LensPreset::SplitDiopter2Way.data().unwrap();
        assert_eq!(two.elements.len(), 1);
        let near = two.elements[0].amount;
        assert!(
            near < two.focus_distance_m.unwrap(),
            "the diopter half is the near one"
        );
        let lens = CameraLensComponent {
            preset: LensPreset::SplitDiopter2Way,
            ..Default::default()
        };
        assert_eq!(
            lens.to_rows(0).1[0].params[0],
            near,
            "the row carries the distance"
        );

        let three = LensPreset::SplitDiopter3Way.data().unwrap();
        assert_eq!(three.elements.len(), 2);
        let base = three.focus_distance_m.unwrap();
        let (left, right) = (three.elements[0].amount, three.elements[1].amount);
        assert!(left < right && right < base, "three distinct focus zones");
        // Left covers x < -0.3, right x > 0.3 (half planes at 180 and 0 deg).
        let angles: Vec<f32> = three
            .elements
            .iter()
            .map(|e| match e.region {
                PresetRegion::HalfPlane { angle_deg, .. } => angle_deg,
                _ => panic!("half planes"),
            })
            .collect();
        assert_eq!(angles, [180.0, 0.0]);
    }

    #[test]
    fn the_tilt_shift_and_sweet_spot_presets_use_their_features() {
        let (tilt, _) = {
            let mut lens = CameraLensComponent::default();
            lens.preset = LensPreset::TiltShiftMiniature;
            lens.to_rows(0)
        };
        assert!(tilt.tilt_angle > 0.0 && tilt.element_count == 0);
        let (spot, elements) = {
            let mut lens = CameraLensComponent::default();
            lens.preset = LensPreset::LensbabySweetSpot;
            lens.to_rows(0)
        };
        assert_eq!(spot.element_count, 1);
        assert_eq!(elements[0].kind, element_kind::SWEET_SPOT);
        assert_eq!(elements[0].region_kind, region_kind::ELLIPSE);
        assert_eq!(elements[0].params[0], 14.0);
        assert_eq!(elements[0].feather, 0.14);
    }

    #[test]
    fn a_preset_keeps_the_authored_focus_unless_it_sets_one() {
        let mut lens = CameraLensComponent::default();
        lens.focus_distance_m = 7.0;
        lens.preset = LensPreset::Portrait85mmF1_4;
        assert_eq!(lens.to_rows(0).0.focus_distance_m, 7.0);
        lens.preset = LensPreset::SplitDiopter2Way;
        assert_eq!(lens.to_rows(0).0.focus_distance_m, 4.0);
    }

    #[test]
    fn baking_a_preset_copies_it_into_the_fields_as_custom() {
        let mut lens = CameraLensComponent::default();
        assert!(!lens.bake_preset(LensPreset::Custom));
        assert!(lens.bake_preset(LensPreset::SplitDiopter3Way));
        assert_eq!(lens.preset, LensPreset::Custom);
        assert_eq!(lens.elements.len(), 2);
        assert_eq!(lens.focus_distance_m, 6.0);
        // The baked lens makes the same rows as the preset did.
        let mut preset = CameraLensComponent::default();
        preset.preset = LensPreset::SplitDiopter3Way;
        assert_eq!(lens.to_rows(0), preset.to_rows(0));
    }

    #[test]
    fn bake_preset_is_a_method_and_the_fields_are_reflected() {
        let methods = <CameraLensComponent as EngineClass>::get_methods();
        let bake = methods
            .iter()
            .find(|m| m.name == "bake_preset")
            .expect("bake_preset is registered");
        let mut lens = CameraLensComponent::default();
        let index = LensPreset::LensbabySweetSpot as u32;
        let done = (bake.caller)(&mut lens, vec![Box::new(index)]).unwrap();
        assert!(*done.downcast_ref::<bool>().unwrap());
        assert_eq!(lens.elements.len(), 1);

        let names: Vec<_> = lens.get_properties().iter().map(|p| p.name).collect();
        for field in [
            "focal_length_mm",
            "f_number",
            "sensor_width_mm",
            "aperture_blades",
            "elements",
            "preset",
            "drive_field_of_view",
        ] {
            assert!(names.contains(&field), "{field} is reflected");
        }
    }

    #[test]
    fn a_lens_saved_before_the_field_of_view_switch_drives_it() {
        let saved: CameraLensComponent =
            serde_json::from_value(serde_json::json!({ "focal_length_mm": 35.0 })).unwrap();
        assert!(saved.drive_field_of_view);
        let mut kept = CameraLensComponent::default();
        kept.drive_field_of_view = false;
        let back: CameraLensComponent =
            serde_json::from_value(serde_json::to_value(&kept).unwrap()).unwrap();
        assert!(!back.drive_field_of_view);
    }

    #[test]
    fn the_authored_value_round_trips_through_json_with_names_or_indices() {
        let mut lens = CameraLensComponent::default();
        lens.preset = LensPreset::SplitDiopter2Way;
        lens.elements = vec![LensElementProps {
            kind: LensElementKind::SweetSpot,
            shape: LensRegionShape::RadialBand,
            ..LensElementProps::default()
        }];
        let json = serde_json::to_value(&lens).unwrap();
        let back: CameraLensComponent = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back.to_rows(0), lens.to_rows(0));
        let by_index: LensElementKind = serde_json::from_value(serde_json::json!(1)).unwrap();
        assert_eq!(by_index, LensElementKind::SweetSpot);
        // A level saved with fewer fields still loads.
        let sparse: CameraLensComponent =
            serde_json::from_value(serde_json::json!({ "f_number": 4.0 })).unwrap();
        assert_eq!(sparse.f_number, 4.0);
        assert_eq!(sparse.focal_length_mm, 50.0);
    }

    /// The row of one element of `kind` with its fields set by `set`, over
    /// the whole frame.
    fn row_of(kind: LensElementKind, set: impl FnOnce(&mut LensElementProps)) -> LensElementRow {
        let mut props = LensElementProps {
            kind,
            shape: LensRegionShape::FullFrame,
            ..Default::default()
        };
        set(&mut props);
        let mut lens = CameraLensComponent::default();
        lens.elements = vec![props];
        let (row, elements) = lens.to_rows(0);
        assert_eq!(row.element_count, 1);
        elements[0]
    }

    #[test]
    fn every_element_kind_maps_to_its_pass_kind_id_in_order() {
        use element_kind as k;
        let expected = [
            k::DIOPTER,
            k::SWEET_SPOT,
            k::PUPIL,
            k::LONGITUDINAL_CA,
            k::PROJECTION,
            k::BROWN_CONRADY,
            k::DIVISION,
            k::ANAMORPHIC_DISTORTION,
            k::ANAMORPHIC_SQUEEZE,
            k::SHIFT,
            k::KEYSTONE,
            k::FOCUS_BREATHING,
            k::PRISM,
            k::LATERAL_CA,
            k::FLAT_PORT,
            k::DOME_PORT,
            k::NATURAL_VIGNETTE,
            k::OPTICAL_VIGNETTE,
            k::MECHANICAL_VIGNETTE,
            k::ND_FILTER,
            k::GRADUATED_ND,
            k::COLOR_FILTER,
            k::T_STOP_LOSS,
            k::SPHERICAL_GLOW,
            k::COMA,
            k::ASTIGMATISM,
            k::CORNER_SOFTNESS,
            k::DIFFUSION,
            k::PRO_MIST,
            k::BLACK_PRO_MIST,
            k::GLIMMERGLASS,
            k::STAR_FILTER,
            k::HALATION,
            k::WATER_DROPS,
            k::SMEAR,
            k::FOG,
            k::DIRT,
            k::PRESCRIPTION,
            k::USER,
        ];
        assert_eq!(LensElementKind::ALL.len(), expected.len());
        for (kind, id) in LensElementKind::ALL.iter().zip(expected) {
            let row = row_of(*kind, |_| {});
            assert_eq!(row.kind, id, "{kind:?}");
            assert_eq!(row.region_kind, region_kind::FULL_FRAME, "{kind:?}");
        }
    }

    #[test]
    fn ray_map_kinds_carry_their_fields_to_the_right_slots() {
        use helio_pass_lens::{
            anamorphic_distortion as ad, brown_conrady as bc, division as dv, dome_port as dp,
            keystone as ks, lateral_ca as lca, prism, projection,
        };
        let r = row_of(LensElementKind::Projection, |p| {
            p.projection_model = LensProjectionModel::Stereographic
        });
        assert_eq!(
            r.params[projection::MODEL],
            ProjectionModel::Stereographic as u32 as f32
        );
        let r = row_of(LensElementKind::Projection, |p| {
            p.projection_model = LensProjectionModel::KannalaBrandt;
            (p.kb_k1, p.kb_k2, p.kb_k3, p.kb_k4) = (0.1, 0.2, 0.3, 0.4);
        });
        assert_eq!(
            r.params[projection::MODEL],
            ProjectionModel::KannalaBrandt as u32 as f32
        );
        assert_eq!(
            &r.params[projection::K1..projection::K1 + 4],
            &[0.1, 0.2, 0.3, 0.4]
        );
        let r = row_of(LensElementKind::Projection, |p| {
            p.projection_model = LensProjectionModel::Panini;
            (p.panini_distance, p.panini_compression) = (0.7, 0.4);
        });
        assert_eq!(
            (
                r.params[projection::PANINI_D],
                r.params[projection::PANINI_S]
            ),
            (0.7, 0.4)
        );
        for (i, model) in LensProjectionModel::ALL.iter().enumerate() {
            let r = row_of(LensElementKind::Projection, |p| p.projection_model = *model);
            assert_eq!(r.params[projection::MODEL], i as f32, "{model:?}");
        }

        let r = row_of(LensElementKind::BrownConrady, |p| {
            (p.bc_k1, p.bc_k2, p.bc_k3) = (0.01, 0.02, 0.03);
            (p.bc_k4, p.bc_k5, p.bc_k6) = (0.04, 0.05, 0.06);
            (p.bc_p1, p.bc_p2) = (0.07, 0.08);
        });
        assert_eq!(
            &r.params[bc::K1..=bc::P2],
            &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
        );
        let r = row_of(LensElementKind::Division, |p| {
            (p.division_l1, p.division_l2) = (-0.2, 0.1)
        });
        assert_eq!((r.params[dv::L1], r.params[dv::L2]), (-0.2, 0.1));
        let r = row_of(LensElementKind::AnamorphicDistortion, |p| {
            (p.mumps_kx1, p.mumps_kx2, p.mumps_ky1, p.mumps_ky2) = (0.1, 0.2, 0.3, 0.4);
        });
        assert_eq!(
            (
                r.params[ad::KX1],
                r.params[ad::KX2],
                r.params[ad::KY1],
                r.params[ad::KY2]
            ),
            (0.1, 0.2, 0.3, 0.4)
        );
        let r = row_of(LensElementKind::AnamorphicSqueeze, |p| p.squeeze = 1.8);
        assert_eq!(r.params[0], 1.8);
        let r = row_of(LensElementKind::Shift, |p| {
            (p.shift_x, p.shift_y) = (0.1, -0.2)
        });
        assert_eq!(&r.params[..2], &[0.1, -0.2]);
        let r = row_of(LensElementKind::Keystone, |p| {
            (p.keystone_x, p.keystone_y) = (0.05, -0.1)
        });
        assert_eq!((r.params[ks::KX], r.params[ks::KY]), (0.05, -0.1));
        let r = row_of(LensElementKind::FocusBreathing, |p| {
            (p.breathing_per_dpt, p.breathing_reference_dpt) = (-0.04, 0.2);
        });
        assert_eq!((r.params[0], r.params[1]), (-0.04, 0.2));

        let r = row_of(LensElementKind::Prism, |p| {
            p.prism_count = 5;
            p.prism_offset = 0.03;
            p.prism_angle_deg = 90.0;
            p.prism_ring = true;
            p.prism_spin_deg = 180.0;
            p.prism_falloff = 0.5;
        });
        assert_eq!(
            (r.params[prism::COUNT], r.params[prism::OFFSET]),
            (5.0, 0.03)
        );
        assert!((r.params[prism::ANGLE] - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!(r.params[prism::RING], 1.0);
        assert!((r.params[prism::SPIN] - std::f32::consts::PI).abs() < 1e-6);
        assert_eq!(r.params[prism::FALLOFF], 0.5);
        let r = row_of(LensElementKind::Prism, |p| p.prism_count = 99);
        assert_eq!(r.params[prism::COUNT], 8.0, "clamped to the pass's 2..=8");
        assert_eq!(r.params[prism::RING], 0.0);

        let r = row_of(LensElementKind::LateralCa, |p| {
            (p.lateral_ca_d1, p.lateral_ca_d2) = (0.01, -0.02)
        });
        assert_eq!((r.params[lca::D1], r.params[lca::D2]), (0.01, -0.02));
        let r = row_of(LensElementKind::FlatPort, |p| {
            (p.port_index, p.port_dispersion) = (1.5, 0.01)
        });
        assert_eq!((r.params[0], r.params[1]), (1.5, 0.01));
        let r = row_of(LensElementKind::DomePort, |p| {
            p.dome_radius_m = 0.2;
            p.dome_pupil_offset_m = 0.03;
            p.port_index = 1.34;
            p.port_dispersion = 0.007;
            p.dome_curvature = 0.5;
        });
        assert_eq!(
            (
                r.params[dp::RADIUS],
                r.params[dp::PUPIL_OFFSET],
                r.params[dp::INDEX]
            ),
            (0.2, 0.03, 1.34)
        );
        assert_eq!(
            (r.params[dp::DISPERSION], r.params[dp::CURVATURE]),
            (0.007, 0.5)
        );
    }

    #[test]
    fn transmission_kinds_carry_their_fields_to_the_right_slots() {
        use helio_pass_lens::{
            graduated_nd as gnd, mechanical_vignette as mv, optical_vignette as ov,
        };
        let r = row_of(LensElementKind::NaturalVignette, |p| {
            p.natural_vignette_amount = 0.4
        });
        assert_eq!(r.params[0], 0.4);
        let r = row_of(LensElementKind::OpticalVignette, |p| {
            (p.cats_eye, p.barrel_radius, p.vignette_reference_f_number) = (0.5, 0.9, 2.0);
        });
        assert_eq!(
            (
                r.params[ov::CATS_EYE],
                r.params[ov::BARREL_RADIUS],
                r.params[ov::REFERENCE_F_NUMBER]
            ),
            (0.5, 0.9, 2.0)
        );
        let r = row_of(LensElementKind::MechanicalVignette, |p| {
            (p.hood_size_x, p.hood_feather) = (0.7, 0.05);
        });
        assert_eq!(r.params[mv::SHAPE], 0.0, "circular");
        assert_eq!((r.params[mv::SIZE_X], r.params[mv::FEATHER]), (0.7, 0.05));
        let r = row_of(LensElementKind::MechanicalVignette, |p| {
            p.hood_rectangular = true;
            (p.hood_size_x, p.hood_size_y, p.hood_feather) = (0.8, 0.45, 0.02);
            p.hood_rotation_deg = 90.0;
        });
        assert_eq!(r.params[mv::SHAPE], 1.0, "matte box");
        assert_eq!(
            (
                r.params[mv::SIZE_X],
                r.params[mv::SIZE_Y],
                r.params[mv::FEATHER]
            ),
            (0.8, 0.45, 0.02)
        );
        assert!((r.params[mv::ROTATION] - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        let r = row_of(LensElementKind::NdFilter, |p| p.nd_stops = 3.0);
        assert_eq!(r.params[0], 3.0);
        let r = row_of(LensElementKind::GraduatedNd, |p| {
            p.grad_nd_stops = 2.0;
            p.grad_nd_angle_deg = 180.0;
            p.grad_nd_offset = 0.1;
            p.grad_nd_softness = 0.4;
            (p.tint_r, p.tint_g, p.tint_b) = (1.0, 0.8, 0.6);
        });
        assert_eq!(
            (
                r.params[gnd::STOPS],
                r.params[gnd::OFFSET],
                r.params[gnd::SOFTNESS]
            ),
            (2.0, 0.1, 0.4)
        );
        assert!((r.params[gnd::ANGLE] - std::f32::consts::PI).abs() < 1e-6);
        assert_eq!(&r.params[gnd::TINT..gnd::TINT + 3], &[1.0, 0.8, 0.6]);
        let r = row_of(LensElementKind::ColorFilter, |p| {
            (p.tint_r, p.tint_g, p.tint_b, p.color_filter_amount) = (0.9, 0.5, 0.2, 0.75);
        });
        assert_eq!(&r.params[..4], &[0.9, 0.5, 0.2, 0.75]);
        let r = row_of(LensElementKind::TStopLoss, |p| p.t_stop_loss_amount = 0.6);
        assert_eq!(r.params[0], 0.6);
    }

    #[test]
    fn sensor_image_kinds_carry_their_fields_to_the_right_slots() {
        use helio_pass_lens::{
            astigmatism as astig, coma, corner_softness as cs, diffusion as df, dirt, glow,
            halation, smear, star, water_drops as wd,
        };
        let r = row_of(LensElementKind::SphericalGlow, |p| {
            p.glow_amount = 0.2;
            p.glow_reference_f_number = 2.0;
            p.glow_exponent = 3.0;
            p.glow_radius = 0.02;
            p.glow_tail = 0.4;
        });
        assert_eq!(
            [
                r.params[glow::AMOUNT],
                r.params[glow::REFERENCE_F_NUMBER],
                r.params[glow::EXPONENT],
                r.params[glow::RADIUS],
                r.params[glow::TAIL]
            ],
            [0.2, 2.0, 3.0, 0.02, 0.4]
        );
        let r = row_of(LensElementKind::Coma, |p| {
            (p.coma_amount, p.coma_length, p.coma_exponent, p.coma_shape) = (0.5, 0.1, 2.0, 3.0);
        });
        assert_eq!(
            [
                r.params[coma::AMOUNT],
                r.params[coma::LENGTH],
                r.params[coma::EXPONENT],
                r.params[coma::SHAPE]
            ],
            [0.5, 0.1, 2.0, 3.0]
        );
        let r = row_of(LensElementKind::Astigmatism, |p| {
            (
                p.astigmatism_amount,
                p.astigmatism_exponent,
                p.astigmatism_minor_ratio,
            ) = (-0.02, 3.0, 0.3);
        });
        assert_eq!(
            [
                r.params[astig::AMOUNT],
                r.params[astig::EXPONENT],
                r.params[astig::MINOR_RATIO]
            ],
            [-0.02, 3.0, 0.3]
        );
        let r = row_of(LensElementKind::CornerSoftness, |p| {
            (
                p.corner_softness_sigma,
                p.corner_softness_exponent,
                p.corner_softness_start,
            ) = (0.03, 1.5, 0.5);
        });
        assert_eq!(
            [
                r.params[cs::SIGMA],
                r.params[cs::EXPONENT],
                r.params[cs::START]
            ],
            [0.03, 1.5, 0.5]
        );

        for kind in [
            LensElementKind::Diffusion,
            LensElementKind::ProMist,
            LensElementKind::BlackProMist,
            LensElementKind::Glimmerglass,
            LensElementKind::Fog,
        ] {
            let r = row_of(kind, |p| {
                (
                    p.diffusion_strength,
                    p.diffusion_radius,
                    p.diffusion_tail,
                    p.glint_contrast,
                ) = (0.3, 0.04, 0.6, 0.9);
            });
            assert_eq!(
                [
                    r.params[df::STRENGTH],
                    r.params[df::RADIUS],
                    r.params[df::TAIL]
                ],
                [0.3, 0.04, 0.6],
                "{kind:?}"
            );
            let glint = if kind == LensElementKind::Glimmerglass {
                0.9
            } else {
                0.0
            };
            assert_eq!(
                r.params[df::GLINT],
                glint,
                "{kind:?}: glint only on Glimmerglass"
            );
        }

        let r = row_of(LensElementKind::StarFilter, |p| {
            p.star_points = 6;
            p.star_rotation_deg = 180.0;
            (p.star_length, p.star_intensity, p.star_falloff) = (0.3, 0.25, 2.0);
        });
        assert_eq!((r.params[star::POINTS], r.params[star::LENGTH]), (6.0, 0.3));
        assert!((r.params[star::ROTATION] - std::f32::consts::PI).abs() < 1e-6);
        assert_eq!(
            (r.params[star::INTENSITY], r.params[star::FALLOFF]),
            (0.25, 2.0)
        );
        let r = row_of(LensElementKind::Halation, |p| {
            (p.halation_strength, p.halation_radius, p.halation_tail) = (0.5, 0.03, 0.7);
            (p.halation_tint_r, p.halation_tint_g, p.halation_tint_b) = (1.0, 0.2, 0.1);
        });
        assert_eq!(
            (
                r.params[halation::STRENGTH],
                r.params[halation::RADIUS],
                r.params[halation::TAIL]
            ),
            (0.5, 0.03, 0.7)
        );
        assert_eq!(
            &r.params[halation::TINT..halation::TINT + 3],
            &[1.0, 0.2, 0.1]
        );

        let r = row_of(LensElementKind::WaterDrops, |p| {
            (p.drops_refraction, p.drops_normal_layer, p.drops_defocus) = (0.04, 2, 0.006);
        });
        assert_eq!(
            (
                r.params[wd::REFRACTION],
                r.params[wd::NORMAL_LAYER],
                r.params[wd::DEFOCUS]
            ),
            (0.04, 2.0, 0.006)
        );
        let r = row_of(LensElementKind::Smear, |p| {
            (p.smear_strength, p.smear_length, p.smear_angle_deg) = (0.4, 0.05, 90.0);
        });
        assert_eq!(
            (r.params[smear::STRENGTH], r.params[smear::LENGTH]),
            (0.4, 0.05)
        );
        assert!((r.params[smear::ANGLE] - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        let r = row_of(LensElementKind::Dirt, |p| {
            (p.dirt_strength, p.dirt_radius, p.dirt_loss, p.dirt_tail) = (0.35, 0.04, 0.2, 0.6);
        });
        assert_eq!(
            [
                r.params[dirt::STRENGTH],
                r.params[dirt::RADIUS],
                r.params[dirt::LOSS],
                r.params[dirt::TAIL]
            ],
            [0.35, 0.04, 0.2, 0.6]
        );
    }

    #[test]
    fn the_mask_region_and_aperture_texture_reach_their_slots() {
        use helio_pass_lens::{mask, pupil};
        let mut props = LensElementProps {
            kind: LensElementKind::Dirt,
            shape: LensRegionShape::Mask,
            mask_layer: 3,
            mask_channel: 1,
            mask_invert: true,
            mask_scale: 2.0,
            mask_offset_u: 0.25,
            mask_offset_v: -0.5,
            mask_tile: true,
            auto_feather: false,
            ..LensElementProps::default()
        };
        let mut lens = CameraLensComponent::default();
        lens.elements = vec![props.clone()];
        let e = lens.to_rows(0).1[0];
        assert_eq!(e.region_kind, region_kind::MASK);
        let m = &e.region;
        assert_eq!(
            (m[mask::LAYER], m[mask::CHANNEL], m[mask::INVERT]),
            (3.0, 1.0, 1.0)
        );
        assert_eq!(
            (
                m[mask::SCALE],
                m[mask::OFFSET],
                m[mask::OFFSET + 1],
                m[mask::TILE]
            ),
            (2.0, 0.25, -0.5, 1.0)
        );
        // A channel past alpha is clamped; a non-mask region leaves the slots alone.
        props.mask_channel = 9;
        lens.elements = vec![props.clone()];
        assert_eq!(lens.to_rows(0).1[0].region[mask::CHANNEL], 3.0);
        props.shape = LensRegionShape::FullFrame;
        lens.elements = vec![props];
        assert_eq!(lens.to_rows(0).1[0].region_kind, region_kind::FULL_FRAME);

        let r = row_of(LensElementKind::Pupil, |p| {
            p.aperture_texture_layer = 4;
            p.aperture_texture_amount = 0.75;
        });
        assert_eq!(
            (
                r.params[pupil::TEXTURE_LAYER],
                r.params[pupil::TEXTURE_AMOUNT]
            ),
            (4.0, 0.75)
        );
    }

    #[test]
    fn ultra_quality_selects_sixteen_spectral_samples() {
        let mut lens = CameraLensComponent::default();
        for (quality, value) in [
            (LensGatherQuality::Economical, 0),
            (LensGatherQuality::High, 1),
            (LensGatherQuality::Ultra, 2),
        ] {
            lens.quality = quality;
            assert_eq!(lens.to_rows(0).0.quality, value);
        }
    }

    #[test]
    fn new_presets_describe_the_features_they_are_named_for() {
        let rows = |preset: LensPreset| {
            let mut lens = CameraLensComponent::default();
            lens.preset = preset;
            lens.to_rows(0)
        };
        let kinds = |preset: LensPreset| -> Vec<u32> {
            let (row, e) = rows(preset);
            e[..row.element_count as usize]
                .iter()
                .map(|e| e.kind)
                .collect()
        };
        use element_kind as k;
        assert_eq!(
            kinds(LensPreset::Anamorphic2x),
            [k::PUPIL, k::ANAMORPHIC_DISTORTION, k::ANAMORPHIC_SQUEEZE]
        );
        let (_, e) = rows(LensPreset::Anamorphic2x);
        assert_eq!(e[0].params[helio_pass_lens::pupil::SQUEEZE], 2.0);
        assert_eq!(e[2].params[0], 2.0);
        assert_eq!(kinds(LensPreset::Fisheye8mm)[0], k::PROJECTION);
        assert_eq!(rows(LensPreset::Fisheye8mm).0.focal_length_mm, 8.0);
        assert_eq!(kinds(LensPreset::UnderwaterFlatPort)[0], k::FLAT_PORT);
        assert_eq!(kinds(LensPreset::ProMistQuarter), [k::PRO_MIST]);
        assert_eq!(rows(LensPreset::ProMistQuarter).1[0].params[0], 0.25);
        assert_eq!(kinds(LensPreset::BlackProMistEighth), [k::BLACK_PRO_MIST]);
        assert_eq!(rows(LensPreset::BlackProMistEighth).1[0].params[0], 0.125);
        let (_, rain) = rows(LensPreset::RainyLens);
        assert_eq!(
            (rain[0].kind, rain[0].region_kind),
            (k::WATER_DROPS, region_kind::MASK)
        );
        assert_eq!(
            rows(LensPreset::StarFilter6pt).1[0].params[helio_pass_lens::star::POINTS],
            6.0
        );
        assert_eq!(kinds(LensPreset::FilmHalation), [k::HALATION]);
        let (grad, e) = rows(LensPreset::GradNd3Stop);
        assert_eq!((e[0].kind, e[0].params[0]), (k::GRADUATED_ND, 3.0));
        assert_eq!(grad.element_count, 1);
        // Baking a new preset copies the tuned elements into the fields.
        let mut lens = CameraLensComponent::default();
        assert!(lens.bake_preset(LensPreset::Anamorphic2x));
        assert_eq!(lens.elements.len(), 3);
        assert_eq!(lens.elements[0].squeeze, 2.0);
    }

    #[test]
    fn every_kind_and_shape_round_trips_through_json_by_name_and_index() {
        for (i, kind) in LensElementKind::ALL.iter().enumerate() {
            let props = LensElementProps {
                kind: *kind,
                ..Default::default()
            };
            let back: LensElementProps =
                serde_json::from_value(serde_json::to_value(&props).unwrap()).unwrap();
            assert_eq!(back.kind, *kind);
            let by_index: LensElementKind = serde_json::from_value(serde_json::json!(i)).unwrap();
            assert_eq!(by_index, *kind);
        }
        // The first four indices are the ones saved before the new kinds existed.
        assert_eq!(LensElementKind::ALL[3], LensElementKind::LongitudinalCa);
        assert_eq!(LensRegionShape::ALL[4], LensRegionShape::RadialBand);
        assert_eq!(LensRegionShape::ALL[5], LensRegionShape::Mask);
    }

    #[test]
    fn a_level_saved_before_the_new_kinds_still_loads_and_renders_the_same() {
        let old = serde_json::json!({
            "preset": "Custom",
            "quality": 1,
            "f_number": 4.0,
            "elements": [
                { "kind": "Diopter", "focus_m": 1.5, "shape": "HalfPlane", "angle_deg": 90.0 },
                { "kind": 2, "squeeze": 1.8, "shape": 0, "blades": 9, "inherit_iris": false },
                { "kind": "SweetSpot", "shape": "Ellipse", "extra_blur_px": 20.0 },
                { "kind": "LongitudinalCa", "red_shift_dpt": -0.1 }
            ]
        });
        let lens: CameraLensComponent = serde_json::from_value(old).unwrap();
        assert_eq!(lens.quality, LensGatherQuality::High);
        assert_eq!(lens.elements.len(), 4);
        let (row, e) = lens.to_rows(0);
        assert_eq!(row.element_count, 4);
        assert_eq!(e[0].kind, element_kind::DIOPTER);
        assert_eq!(e[0].params[0], 1.5);
        assert_eq!(e[1].kind, element_kind::PUPIL);
        assert_eq!(e[1].params[helio_pass_lens::pupil::SQUEEZE], 1.8);
        assert_eq!(e[1].params[helio_pass_lens::pupil::TEXTURE_AMOUNT], 0.0);
        assert_eq!(e[2].kind, element_kind::SWEET_SPOT);
        assert_eq!(e[3].params[0], -0.1);
        // New fields took their defaults, so the element equals one built fresh.
        assert_eq!(lens.elements[0].mask_scale, 1.0);
        assert_eq!(
            lens.elements[0].diffusion_strength,
            LensElementProps::default().diffusion_strength
        );
    }

    #[test]
    fn the_new_fields_are_reflected_with_categories() {
        let props = LensElementProps::default();
        let fields = props.get_properties();
        let find = |name: &str| {
            fields
                .iter()
                .find(|f| f.name == name)
                .unwrap_or_else(|| panic!("{name} reflected"))
        };
        for name in [
            "projection_model",
            "bc_k1",
            "mumps_kx1",
            "prism_count",
            "port_index",
            "grad_nd_stops",
            "glow_amount",
            "diffusion_strength",
            "star_points",
            "halation_strength",
            "drops_refraction",
            "dirt_loss",
            "mask_layer",
            "aperture_texture_amount",
        ] {
            find(name);
        }
        assert_eq!(find("bc_k1").category, Some("Distortion"));
        assert_eq!(find("diffusion_strength").category, Some("Diffusion"));
    }

    #[test]
    fn a_prescription_names_its_bundled_lens_layer_and_scales_its_point_spread() {
        // The editor's choices are the bank's layers, in order.
        assert_eq!(LensPrescriptionChoice::ALL.len(), BundledLens::ALL.len());
        for (choice, lens) in LensPrescriptionChoice::ALL.iter().zip(BundledLens::ALL) {
            assert_eq!(choice.bundled(), lens);
            assert_eq!(format!("{choice:?}"), format!("{lens:?}"));
            let row = row_of(LensElementKind::Prescription, |p| {
                p.prescription_lens = *choice
            });
            assert_eq!(row.kind, element_kind::PRESCRIPTION);
            assert_eq!(
                row.params[helio_pass_lens::prescription::LAYER],
                lens.layer() as f32
            );
        }
        let row = row_of(LensElementKind::Prescription, |p| p.psf_amount = 0.4);
        assert_eq!(row.params[helio_pass_lens::prescription::PSF_AMOUNT], 0.4);
        // The default is the double Gauss at full strength, as the preset.
        let row = row_of(LensElementKind::Prescription, |_| {});
        assert_eq!(row.params[helio_pass_lens::prescription::LAYER], 2.0);
        assert_eq!(row.params[helio_pass_lens::prescription::PSF_AMOUNT], 1.0);
        // Over a region, like every element.
        let row = row_of(LensElementKind::Prescription, |p| {
            p.shape = LensRegionShape::Ellipse
        });
        assert_eq!(row.region_kind, region_kind::ELLIPSE);
    }

    #[test]
    fn a_user_element_carries_its_hooks_and_all_sixteen_parameters() {
        let row = row_of(LensElementKind::User, |_| {});
        assert_eq!(
            (row.kind, row.flags),
            (element_kind::USER, 0),
            "no hook selected is inert"
        );
        let row = row_of(LensElementKind::User, |p| {
            p.user_map = true;
            p.user_focus = true;
            p.user_p0 = 1.5;
            p.user_p7 = -2.0;
            p.user_p15 = 9.0;
        });
        assert_eq!(row.flags, user::MAP | user::FOCUS);
        assert_eq!(
            (row.params[0], row.params[7], row.params[15]),
            (1.5, -2.0, 9.0)
        );
        assert_eq!(row.params[1], 0.0);
        let row = row_of(LensElementKind::User, |p| {
            (
                p.user_map,
                p.user_transmission,
                p.user_focus,
                p.user_spectral,
            ) = (true, true, true, true)
        });
        assert_eq!(
            row.flags,
            user::MAP | user::TRANSMISSION | user::FOCUS | user::SPECTRAL
        );
    }

    #[test]
    fn the_traced_preset_is_a_full_frame_prescription_of_the_double_gauss() {
        let mut lens = CameraLensComponent::default();
        lens.preset = LensPreset::DoubleGauss50mmF2Traced;
        let (row, elements) = lens.to_rows(0);
        assert_eq!(
            (row.focal_length_mm, row.f_number, row.element_count),
            (50.0, 2.0, 1)
        );
        assert_eq!(elements[0].kind, element_kind::PRESCRIPTION);
        assert_eq!(elements[0].region_kind, region_kind::FULL_FRAME);
        assert_eq!(
            elements[0].params[helio_pass_lens::prescription::LAYER],
            2.0
        );
    }

    #[test]
    fn a_lens_that_maps_past_the_frame_asks_for_overscan_by_its_rows() {
        let overscan = |preset: LensPreset, aspect: f32| {
            let mut lens = CameraLensComponent::default();
            lens.preset = preset;
            let (row, elements) = lens.to_rows(0);
            view_optics_of(&row, &elements, aspect).overscan
        };
        assert_eq!(overscan(LensPreset::Standard50mmF2_8, 16.0 / 9.0), 1.0);
        assert_eq!(overscan(LensPreset::ProMistQuarter, 16.0 / 9.0), 1.0);
        // An 8 mm equidistant fisheye reaches far past any frame: capped.
        assert_eq!(
            overscan(LensPreset::Fisheye8mm, 1.5),
            helio_pass_lens::ray_map::APPLIED_OVERSCAN_CAP
        );
        // The traced double Gauss has barrel distortion at the corners, and
        // the reach follows the aspect (the sensor width spans the image, so
        // a wider image has a narrower view and its corners angle less).
        let square = overscan(LensPreset::DoubleGauss50mmF2Traced, 1.0);
        let wide = overscan(LensPreset::DoubleGauss50mmF2Traced, 16.0 / 9.0);
        assert!(square > 1.0 && wide > 1.0, "{square} {wide}");
        assert!(
            wide < square,
            "a wider image has a narrower view: {wide} vs {square}"
        );
        // A disabled lens asks for none.
        let mut lens = CameraLensComponent::default();
        lens.preset = LensPreset::Fisheye8mm;
        lens.enabled = false;
        let (row, elements) = lens.to_rows(0);
        assert_eq!(view_optics_of(&row, &elements, 1.5).overscan, 1.0);
    }

    #[test]
    fn a_lens_sets_the_field_of_view_of_its_focal_length_or_its_traced_bake() {
        let fov_y = |preset: LensPreset, aspect: f32| {
            let mut lens = CameraLensComponent::default();
            lens.preset = preset;
            let (row, elements) = lens.to_rows(0);
            view_optics_of(&row, &elements, aspect).fov_y
        };
        // 85 mm on 36 mm across a 3:2 image.
        let portrait = fov_y(LensPreset::Portrait85mmF1_4, 1.5);
        assert!((portrait - 2.0 * (18.0f32 / (85.0 * 1.5)).atan()).abs() < 1.0e-6);
        // The traced double Gauss is a full-frame prescription: its effective
        // focal length sets the field of view.
        let efl = bundled_rays()[BundledLens::DoubleGauss50F2 as usize].efl_mm();
        let traced = fov_y(LensPreset::DoubleGauss50mmF2Traced, 16.0 / 9.0);
        assert!(
            (traced - 2.0 * (18.0 / (efl * 16.0 / 9.0)).atan()).abs() < 1.0e-6,
            "{} degrees for {efl} mm",
            traced.to_degrees()
        );
    }

    #[test]
    fn element_blocks_are_compact_stable_and_reused() {
        let mut blocks = ElementBlocks::default();
        let a = blocks.block_of(5000);
        let b = blocks.block_of(12);
        assert_eq!((a, b), (0, 1), "compact, whatever the entity indices");
        assert_eq!(blocks.block_of(5000), a, "stable");
        assert_eq!(blocks.release(5000), Some(a));
        assert_eq!(blocks.release(5000), None);
        assert_eq!(blocks.block_of(77), a, "a freed block is reused");
    }

    /// Nudge one reflected scalar field; false for a field that isn't one.
    fn nudge(props: &mut LensElementProps, prop: &pulsar_reflection::PropertyMetadata) -> bool {
        use pulsar_reflection::EngineClass as _;
        let current = (prop.getter)(&*props);
        let new: Box<dyn std::any::Any + Send> = if let Some(v) = current.downcast_ref::<f32>() {
            Box::new(v + 0.0371)
        } else if let Some(v) = current.downcast_ref::<u32>() {
            Box::new(v + 1)
        } else if let Some(v) = current.downcast_ref::<bool>() {
            Box::new(!v)
        } else {
            return false;
        };
        let _ = props.get_properties();
        (prop.setter)(props, new);
        true
    }

    #[test]
    fn the_inspector_shows_exactly_the_fields_a_row_reads() {
        use pulsar_reflection::EngineClass as _;
        let props_meta = LensElementProps::default().get_properties();
        let mut checked = 0;
        for &kind in LensElementKind::ALL {
            let models: &[LensProjectionModel] = if kind == LensElementKind::Projection {
                LensProjectionModel::ALL
            } else {
                &[LensProjectionModel::Rectilinear]
            };
            for &shape in LensRegionShape::ALL {
                for &model in models {
                    for switches in 0..8u32 {
                        let base = LensElementProps {
                            kind,
                            shape,
                            projection_model: model,
                            inherit_iris: switches & 1 != 0,
                            hood_rectangular: switches & 2 != 0,
                            auto_feather: switches & 4 != 0,
                            polygon_vertices: 4,
                            ..LensElementProps::default()
                        };
                        let row = bytemuck::bytes_of(&base.to_row()).to_vec();
                        for prop in &props_meta {
                            let mut edited = base.clone();
                            let is_f32 = (prop.getter)(&base).downcast_ref::<f32>().is_some();
                            if !nudge(&mut edited, prop) {
                                continue;
                            }
                            let changed = bytemuck::bytes_of(&edited.to_row()) != row.as_slice();
                            if !base.reads(prop.name) {
                                assert!(
                                    !changed,
                                    "{kind:?}/{shape:?}/{model:?}: hidden `{}` changes the row",
                                    prop.name
                                );
                            } else if is_f32 {
                                assert!(
                                    changed,
                                    "{kind:?}/{shape:?}/{model:?}: shown `{}` is never read",
                                    prop.name
                                );
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000, "{checked}");
    }
}
