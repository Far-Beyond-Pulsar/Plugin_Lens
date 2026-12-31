//! A camera's lens, as authored in the editor.
//!
//! `CameraLensComponent` is the reflected face of Helio's physically based
//! lens (`helio_pass_lens`): optics (focal length, f-number, sensor, iris),
//! focus (manual, autofocus or on an object), the Scheimpflug tilt and field curvature of
//! the focal surface, and an ordered stack of optical elements (split
//! diopters, a Lensbaby sweet spot) with the image region each acts on.
//! Named presets ([`LENS_PRESETS`]) are data over the same fields.
//!
//! Like `CameraPostProcessComponent`, the authored value derives its GPU
//! rows on every insert, write, removal and replay, matched to a render view
//! by the view's camera (the lens on the object of the scene camera a view
//! looks through is that view's) and otherwise by `view_id` (the editor
//! viewport is view 0):
//!
//! - [`CameraLensSourceRow`] (`camera_lens_sources`), at the instance
//!   entity's row: the pass's [`LensRow`] row, bit for bit. The
//!   environment join gates it (attached, instance enabled, owner current)
//!   and publishes it as `camera_lenses`, which the lens pass reads. The
//!   instance's enabled switch in the inspector therefore turns the lens off.
//! - `lens_elements`: a block of [`LENS_ELEMENT_SLOTS`] [`LensElementRow`]
//!   rows per lens, from a compact allocator, because the pass addresses a
//!   lens's elements as one contiguous range (`element_first .. +
//!   element_count`) and the entity index of a component instance is sparse.
//!   The block is freed, and its rows zeroed, when the component leaves its
//!   object. A lens that is off has no elements to read.
//!
//! The lens is owned by the camera: a post-process volume may override only
//! its artistic parameters (`helio_lens_api::overrides`), never its
//! prescription or its flare, and it is not gated by the owner's visibility.
//!
//! A lens whose ray map looks past the frame (a fisheye, a barrel distortion)
//! needs the camera to render a wider view. [`camera_lens_view_overscan`] gives
//! the host that factor for its frame camera (`helio::Camera::with_overscan`)
//! and writes the same factor into the lens's `camera_lens_sources` row
//! (`LensRow::overscan`), so the pass crops the wider image back. The
//! factor depends on the image aspect, which the host supplies per frame.
//!
//! Like a physical camera, the lens also sets its view's field of view: the
//! sensor width spans the image at the focal length.
//! [`camera_lens_view_fov`] gives the host that vertical field of view for its
//! frame camera, unless the lens opts out (`drive_field_of_view`).
#[cfg(feature = "gpu")]
mod blend;
#[cfg(feature = "gpu")]
pub use blend::*;
#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::{ReflectError, ReflectResult, Reflectable, pulsar_type};
use serde::{Deserialize, Deserializer, Serialize};

pub const CAMERA_LENS_CLASS_NAME: &str = "CameraLensComponent";

/// Most optical elements one authored lens stacks (the pass allows
/// `helio_pass_lens::MAX_LENS_ELEMENTS`; this is the size of the block each lens owns in
/// the `lens_elements` buffer).
pub const LENS_ELEMENT_SLOTS: usize = 8;
/// An enum that reads from its variant name or its index (the reflection
/// JSON form), as `CurveAlgorithm` does.
macro_rules! lens_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Reflectable)]
        pub enum $name {
            $($(#[$vmeta])* $variant),+
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                #[derive(Deserialize)]
                #[serde(untagged)]
                enum Repr {
                    Name(String),
                    Index(u64),
                }
                let parsed = match Repr::deserialize(deserializer)? {
                    Repr::Name(name) => Self::ALL
                        .iter()
                        .copied()
                        .find(|v| format!("{v:?}").eq_ignore_ascii_case(&name)),
                    Repr::Index(index) => Self::ALL.get(index as usize).copied(),
                };
                parsed.ok_or_else(|| {
                    serde::de::Error::custom(concat!("unknown ", stringify!($name)))
                })
            }
        }
    };
}

lens_enum! {
    /// How the lens finds its focus distance.
    LensFocusMode {
        /// Stays at the focus distance.
        #[default]
        Manual,
        /// Refocuses on the depth around the autofocus point.
        AutoPoint,
        /// Refocuses on an object, the focus target. While there is none the
        /// lens keeps the focus it has.
        Object,
    }
}

lens_enum! {
    /// Gather quality of the defocus.
    LensGatherQuality {
        /// 24 taps, 3 spectral samples.
        #[default]
        Economical,
        /// 56 taps, 7 spectral samples.
        High,
        /// 56 taps and 16 spectral samples for lateral chromatic aberration
        /// and underwater dispersion.
        Ultra,
    }
}

lens_enum! {
    /// What an optical element does.
    LensElementKind {
        /// Brings a distance into focus inside its region: a split diopter
        /// filter whose power puts that distance in focus (`1/s' = 1/s + D`).
        #[default]
        Diopter,
        /// Lensbaby-style sweet spot: normal focus inside the region and
        /// extra defocus outside it.
        SweetSpot,
        /// The pupil function inside the region: iris shape, anamorphic
        /// squeeze, cat's eye, swirl, spherical aberration, onion rings,
        /// apodization, central obstruction (bokeh).
        Pupil,
        /// Longitudinal chromatic aberration inside the region: a focus
        /// shift in dioptres per colour channel.
        LongitudinalCa,
        /// Ray map: how the sensor records the angle of each ray
        /// (equidistant, fisheye, Panini, ...).
        Projection,
        /// Ray map: Brown-Conrady (OpenCV) radial and tangential distortion.
        BrownConrady,
        /// Ray map: division-model distortion.
        Division,
        /// Ray map: anamorphic "mumps" distortion, separate x and y radial
        /// coefficients.
        AnamorphicDistortion,
        /// Ray map: anamorphic squeeze / desqueeze of the field of view.
        AnamorphicSqueeze,
        /// Ray map: lens shift (optical centre offset).
        Shift,
        /// Ray map: keystone / perspective correction.
        Keystone,
        /// Ray map: focus breathing (magnification follows the focus).
        FocusBreathing,
        /// Ray map: weighted displaced / rotated copies of the image
        /// (multi-image prism, kaleidoscope).
        Prism,
        /// Ray map: spectral lateral chromatic aberration.
        LateralCa,
        /// Ray map: underwater flat port.
        FlatPort,
        /// Ray map: underwater dome port.
        DomePort,
        /// Transmission: natural cos^4 falloff.
        NaturalVignette,
        /// Transmission: optical (cat's eye) vignetting by the lens barrel.
        OpticalVignette,
        /// Transmission: mechanical vignetting by a hood or matte box.
        MechanicalVignette,
        /// Transmission: neutral density.
        NdFilter,
        /// Transmission: graduated neutral density.
        GraduatedNd,
        /// Transmission: colour filter.
        ColorFilter,
        /// Transmission: light lost between the f-number and the T-stop.
        TStopLoss,
        /// Sensor image: spherical-aberration glow.
        SphericalGlow,
        /// Sensor image: coma, a tail pointing away from the axis.
        Coma,
        /// Sensor image: astigmatism, an elliptical point spread.
        Astigmatism,
        /// Sensor image: corner softness (MTF falloff).
        CornerSoftness,
        /// Sensor image: generic diffusion filter.
        Diffusion,
        /// Sensor image: Pro-Mist (wide halo, lifted shadows).
        ProMist,
        /// Sensor image: Black Pro-Mist (halo close to highlights).
        BlackProMist,
        /// Sensor image: Glimmerglass (small halo with fine glints).
        Glimmerglass,
        /// Sensor image: star / cross-screen filter.
        StarFilter,
        /// Sensor image: film halation, a red-orange highlight halo.
        Halation,
        /// Sensor image: water drops refracting the image (give it a mask
        /// region).
        WaterDrops,
        /// Sensor image: smear / Vaseline, directional diffusion.
        Smear,
        /// Sensor image: fog / breath, diffusion that follows a mask region.
        Fog,
        /// Sensor image: dirt, local diffusion with a slight loss.
        Dirt,
        /// A baked real lens (one of the bundled prescriptions): inside the
        /// region its ray map, vignetting, bokeh shape, field curvature and
        /// in-focus point spread come from tracing the lens instead of from
        /// the parametric elements.
        Prescription,
        /// A user-written element: runs the hooks of the WGSL snippet the
        /// project compiled into the lens shader. Inert without one.
        User,
    }
}

lens_enum! {
    /// A lens of the bundled prescription bank
    /// ([`helio_pass_lens::BundledLens`]); the order is the bank's layer order.
    LensPrescriptionChoice {
        /// Idealized thin lens, 50 mm f/2: the identity map with natural falloff.
        ThinLens50F2,
        /// Cooke triplet, 50 mm f/5.
        CookeTriplet50F5,
        /// Six-element double Gauss, 50 mm f/2: barrel distortion, lateral
        /// colour, cat's-eye bokeh and coma.
        #[default]
        DoubleGauss50F2,
    }
}

lens_enum! {
    /// How the sensor records the angle theta of each ray.
    LensProjectionModel {
        /// `r = tan(theta)`: the identity.
        #[default]
        Rectilinear,
        /// `r = theta`.
        Equidistant,
        /// `r = 2 sin(theta / 2)`.
        Equisolid,
        /// `r = sin(theta)`.
        Orthographic,
        /// `r = 2 tan(theta / 2)`.
        Stereographic,
        /// Kannala-Brandt polynomial in theta.
        KannalaBrandt,
        /// Panini (distance and vertical compression).
        Panini,
        /// Horizontal equidistant, vertical rectilinear.
        Cylindrical,
    }
}

lens_enum! {
    /// Where on the frame an element acts. Regions live in image-height
    /// units centred on the frame (x right, y down; the frame spans
    /// `-aspect/2 .. aspect/2` by `-0.5 .. 0.5`).
    LensRegionShape {
        /// The whole frame.
        FullFrame,
        /// The side of a line: `dot(p, (cos a, sin a)) > offset`.
        #[default]
        HalfPlane,
        /// An ellipse at the centre with radii and a rotation.
        Ellipse,
        /// A convex polygon of 3 or 4 vertices.
        Polygon,
        /// The ring between an inner and an outer radius.
        RadialBand,
        /// One channel of a layer of the mask array (water-drop footprints,
        /// dirt, fog): covers where the texel is bright.
        Mask,
    }
}

/// One optical element of a lens stack. Only the fields of its kind and
/// region shape are read.
///
/// The element is a flat set of clearly named fields rather than a
/// sub-struct per kind: the inspector shows registered scalar, bool and enum
/// fields (and a `Vec` of this one registered struct), not nested structs.
/// Fields group into categories by kind (Diopter, Pupil, Distortion,
/// Diffusion ...), each documented with its unit, and the `kind` selects which
/// group is read. Kinds that share a quantity share a field (the diffusion
/// family one strength, radius and tail; the tints one colour). Zero in a
/// "(0: default)" field takes the pass's default for the kind.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("General", category_color = "#3AA0FF")]
#[category("Region", category_color = "#E07050")]
#[category("Diopter", category_color = "#E0B040")]
#[category("Sweet Spot", category_color = "#E0B040")]
#[category("Pupil", category_color = "#50C878")]
#[category("Aperture Texture", category_color = "#50C878")]
#[category("Longitudinal CA", category_color = "#C080E0")]
#[category("Projection", category_color = "#3AA0FF")]
#[category("Distortion", category_color = "#E0B040")]
#[category("Image Geometry", category_color = "#50C878")]
#[category("Prism", category_color = "#C080E0")]
#[category("Lateral CA", category_color = "#E07050")]
#[category("Underwater Port", category_color = "#3AA0FF")]
#[category("Vignetting", category_color = "#E0B040")]
#[category("Filters", category_color = "#50C878")]
#[category("Aberrations", category_color = "#C080E0")]
#[category("Diffusion", category_color = "#E07050")]
#[category("Star Filter", category_color = "#3AA0FF")]
#[category("Halation", category_color = "#E0B040")]
#[category("Contaminants", category_color = "#50C878")]
#[category("Mask Region", category_color = "#C080E0")]
#[category("Prescription", category_color = "#3AA0FF")]
#[category("User Element", category_color = "#E07050")]
#[serde(default)]
pub struct LensElementProps {
    /// A disabled element stays in the stack but does nothing.
    #[property(category = "General")]
    pub enabled: bool,
    /// What the element does; only the fields of its kind group are read.
    #[property(category = "General")]
    pub kind: LensElementKind,
    /// The region's soft edge is derived from the aperture (a diopter
    /// seam narrows as the lens stops down) unless this is off.
    #[property(category = "Region")]
    pub auto_feather: bool,
    /// Soft edge width in image heights when `auto_feather` is off.
    #[property(min = 0.0, max = 1.0, step = 0.002, category = "Region")]
    pub feather: f32,
    /// Where on the frame the element acts.
    #[property(category = "Region")]
    pub shape: LensRegionShape,
    /// Half-plane: direction of the covered side in degrees (0: the right
    /// half; 90: the bottom half). Ellipse: its rotation.
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Region")]
    pub angle_deg: f32,
    /// Half-plane: line offset from the centre in image heights.
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Region")]
    pub offset: f32,
    /// Ellipse and radial band: centre x in image heights.
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Region")]
    pub center_x: f32,
    /// Ellipse and radial band: centre y in image heights.
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Region")]
    pub center_y: f32,
    /// Ellipse: x radius in image heights.
    #[property(min = 0.0, max = 2.0, step = 0.005, category = "Region")]
    pub radius_x: f32,
    /// Ellipse: y radius in image heights.
    #[property(min = 0.0, max = 2.0, step = 0.005, category = "Region")]
    pub radius_y: f32,
    /// Radial band: inner radius in image heights.
    #[property(min = 0.0, max = 2.0, step = 0.005, category = "Region")]
    pub inner_radius: f32,
    /// Radial band: outer radius in image heights.
    #[property(min = 0.0, max = 2.0, step = 0.005, category = "Region")]
    pub outer_radius: f32,
    /// Polygon: 3 or 4 vertices (the pass takes up to 8).
    #[property(min = 3.0, max = 4.0, step = 1.0, category = "Region")]
    pub polygon_vertices: u32,
    /// Polygon: vertex 0 x in image heights.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p0_x: f32,
    /// Polygon: vertex 0 y in image heights (y down).
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p0_y: f32,
    /// Polygon: vertex 1 x in image heights.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p1_x: f32,
    /// Polygon: vertex 1 y in image heights (y down).
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p1_y: f32,
    /// Polygon: vertex 2 x in image heights.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p2_x: f32,
    /// Polygon: vertex 2 y in image heights (y down).
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p2_y: f32,
    /// Polygon: vertex 3 x in image heights.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p3_x: f32,
    /// Polygon: vertex 3 y in image heights (y down).
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Region")]
    pub p3_y: f32,
    /// Mask region: layer of the mask array.
    #[property(min = 0.0, max = 63.0, step = 1.0, category = "Mask Region")]
    pub mask_layer: u32,
    /// Mask region: channel of the layer (0 red, 1 green, 2 blue, 3 alpha).
    #[property(min = 0.0, max = 3.0, step = 1.0, category = "Mask Region")]
    pub mask_channel: u32,
    /// Mask region: cover where the texel is dark instead of bright.
    #[property(category = "Mask Region")]
    pub mask_invert: bool,
    /// Mask region: magnification of the mask about the frame centre (1: the frame).
    #[property(min = 0.05, max = 16.0, step = 0.01, category = "Mask Region")]
    pub mask_scale: f32,
    /// Mask region: horizontal shift of the mask in frame widths (unit-square uv).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Mask Region")]
    pub mask_offset_u: f32,
    /// Mask region: vertical shift of the mask in frame heights (unit-square uv).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Mask Region")]
    pub mask_offset_v: f32,
    /// Mask region: repeat the mask outside the frame-sized tile; off covers nothing there.
    #[property(category = "Mask Region")]
    pub mask_tile: bool,
    /// Diopter: distance in metres the region brings into focus; each pixel
    /// there still blurs by its own depth. The filter's power follows the
    /// lens's focus (`D = 1/focus - 1/s`), so focus pulls keep it sharp here.
    #[property(
        min = 0.05,
        max = 1000.0,
        step = 0.05,
        label = "Sharp at (m)",
        category = "Diopter"
    )]
    pub focus_m: f32,
    /// Diopter: how dark the seam is at its centre (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Diopter")]
    pub seam_darkening: f32,
    /// Diopter: distance of the filter in front of the lens in metres; it
    /// sets how soft the seam is (0: 0.08 m).
    #[property(min = 0.0, max = 1.0, step = 0.005, category = "Diopter")]
    pub mount_distance_m: f32,
    /// Sweet spot: extra defocus outside the region, in pixels.
    #[property(min = 0.0, max = 64.0, step = 0.5, category = "Sweet Spot")]
    pub extra_blur_px: f32,
    /// Pupil: use the lens's own iris (blades and rotation) for the shape.
    #[property(category = "Pupil")]
    pub inherit_iris: bool,
    /// Pupil: iris blades (0: circle, 3..16).
    #[property(min = 0.0, max = 16.0, step = 1.0, category = "Pupil")]
    pub blades: u32,
    /// Pupil: how curved the blade edges are (0 straight, 1 a circle).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Pupil")]
    pub blade_curvature: f32,
    /// Pupil: iris rotation in degrees.
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Pupil")]
    pub iris_rotation_deg: f32,
    /// Pupil: f-number at and above which the blades are as curved as the
    /// curvature says; wide open the iris is round (0: off).
    #[property(min = 0.0, max = 32.0, step = 0.1, category = "Pupil")]
    pub round_until_f_number: f32,
    /// Anamorphic squeeze ratio (1.33, 1.5, 1.8, 2.0). Pupil: bokeh this many
    /// times taller than wide. Anamorphic squeeze element: this many times
    /// more field of view horizontally.
    #[property(min = 1.0, max = 3.0, step = 0.01, category = "Pupil")]
    pub squeeze: f32,
    /// Cat's eye strength (optical vignetting toward the corners). Pupil
    /// and optical vignette elements; give both the same numbers.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Pupil")]
    pub cats_eye: f32,
    /// Radius of the barrel clipping the cat's eye, relative to the iris
    /// (0: 1). Pupil and optical vignette elements.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Pupil")]
    pub barrel_radius: f32,
    /// Pupil: swirl, a tangential stretch growing with the field radius.
    #[property(min = -2.0, max = 2.0, step = 0.01, category = "Pupil")]
    pub swirl: f32,
    /// Pupil: spherical aberration (positive: bright rim; negative: soft
    /// centre-weighted).
    #[property(min = -1.0, max = 1.0, step = 0.01, category = "Pupil")]
    pub spherical: f32,
    /// Pupil: how far the spherical aberration flips in front of the focus (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Pupil")]
    pub spherical_asymmetry: f32,
    /// Pupil: onion-ring ripple amplitude.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Pupil")]
    pub onion_amplitude: f32,
    /// Pupil: onion-ring ripples across the radius (0: 6).
    #[property(min = 0.0, max = 32.0, step = 0.5, category = "Pupil")]
    pub onion_rings: f32,
    /// Pupil: Gaussian apodization, in pupil radii (0: off).
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Pupil")]
    pub apodization: f32,
    /// Pupil: central obstruction in pupil radii (mirror-lens donut).
    #[property(min = 0.0, max = 0.95, step = 0.01, category = "Pupil")]
    pub obstruction: f32,
    /// Pupil: layer of the aperture texture array used as the iris shape.
    #[property(min = 0.0, max = 63.0, step = 1.0, category = "Aperture Texture")]
    pub aperture_texture_layer: u32,
    /// Pupil: how far the aperture texture replaces the polygon (0 ignores it).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aperture Texture")]
    pub aperture_texture_amount: f32,
    /// Longitudinal CA: red focus shift in dioptres (negative red and blue:
    /// purple foreground fringes, green background ones).
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Longitudinal CA")]
    pub red_shift_dpt: f32,
    /// Longitudinal CA: green focus shift in dioptres.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Longitudinal CA")]
    pub green_shift_dpt: f32,
    /// Longitudinal CA: blue focus shift in dioptres.
    #[property(min = -2.0, max = 2.0, step = 0.005, category = "Longitudinal CA")]
    pub blue_shift_dpt: f32,
    /// Projection: how the sensor records the angle of each ray.
    #[property(category = "Projection")]
    pub projection_model: LensProjectionModel,
    /// Projection (Kannala-Brandt): coefficient k1 in `r = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9` (theta in radians).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Projection")]
    pub kb_k1: f32,
    /// Projection (Kannala-Brandt): coefficient k2 in `r = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9` (theta in radians).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Projection")]
    pub kb_k2: f32,
    /// Projection (Kannala-Brandt): coefficient k3 in `r = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9` (theta in radians).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Projection")]
    pub kb_k3: f32,
    /// Projection (Kannala-Brandt): coefficient k4 in `r = theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9` (theta in radians).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Projection")]
    pub kb_k4: f32,
    /// Projection (Panini): distance d (0: rectilinear, 1: classic Panini).
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Projection")]
    pub panini_distance: f32,
    /// Projection (Panini): vertical compression s (0 none, 1 classic).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Projection")]
    pub panini_compression: f32,
    /// Brown-Conrady: radial numerator coefficient k1 (unitless; negative k1 barrel, positive pincushion).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k1: f32,
    /// Brown-Conrady: radial numerator coefficient k2 (unitless; negative k1 barrel, positive pincushion).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k2: f32,
    /// Brown-Conrady: radial numerator coefficient k3 (unitless; negative k1 barrel, positive pincushion).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k3: f32,
    /// Brown-Conrady: radial denominator coefficient k4 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k4: f32,
    /// Brown-Conrady: radial denominator coefficient k5 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k5: f32,
    /// Brown-Conrady: radial denominator coefficient k6 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub bc_k6: f32,
    /// Brown-Conrady: tangential coefficient p1 (unitless).
    #[property(min = -0.5, max = 0.5, step = 0.001, category = "Distortion")]
    pub bc_p1: f32,
    /// Brown-Conrady: tangential coefficient p2 (unitless).
    #[property(min = -0.5, max = 0.5, step = 0.001, category = "Distortion")]
    pub bc_p2: f32,
    /// Division model: coefficient l1 on r^2 (unitless; negative is barrel).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub division_l1: f32,
    /// Division model: coefficient l2 on r^4 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub division_l2: f32,
    /// Anamorphic distortion: x coefficient on r^2 (unitless; barrel in one
    /// axis and pincushion in the other is the anamorphic mumps).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub mumps_kx1: f32,
    /// Anamorphic distortion: x coefficient on r^4 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub mumps_kx2: f32,
    /// Anamorphic distortion: y coefficient on r^2 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub mumps_ky1: f32,
    /// Anamorphic distortion: y coefficient on r^4 (unitless).
    #[property(min = -2.0, max = 2.0, step = 0.001, category = "Distortion")]
    pub mumps_ky2: f32,
    /// Shift: optical centre offset x in image heights.
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Image Geometry")]
    pub shift_x: f32,
    /// Shift: optical centre offset y in image heights (y down).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Image Geometry")]
    pub shift_y: f32,
    /// Keystone: horizontal perspective coefficient (about tan of the tilt).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Image Geometry")]
    pub keystone_x: f32,
    /// Keystone: vertical perspective coefficient (about tan of the tilt).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Image Geometry")]
    pub keystone_y: f32,
    /// Focus breathing: magnification change per dioptre of focus (negative:
    /// focusing closer narrows the view).
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Image Geometry")]
    pub breathing_per_dpt: f32,
    /// Focus breathing: focus in dioptres where the magnification is 1 (0: infinity).
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Image Geometry")]
    pub breathing_reference_dpt: f32,
    /// Prism: number of image copies (2..8).
    #[property(min = 2.0, max = 8.0, step = 1.0, category = "Prism")]
    pub prism_count: u32,
    /// Prism: copy spacing along the line, or ring radius, in image heights.
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Prism")]
    pub prism_offset: f32,
    /// Prism: direction of the line, or angle of the first ring copy, in degrees.
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Prism")]
    pub prism_angle_deg: f32,
    /// Prism: place the copies around a ring instead of along a line.
    #[property(category = "Prism")]
    pub prism_ring: bool,
    /// Prism: rotation of each copy over the one before, in degrees (kaleidoscope).
    #[property(min = -180.0, max = 180.0, step = 0.5, category = "Prism")]
    pub prism_spin_deg: f32,
    /// Prism: weight ratio between successive copies (0: all equal).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Prism")]
    pub prism_falloff: f32,
    /// Lateral CA: linear magnification change across the spectrum (unitless;
    /// positive puts red outward and blue inward).
    #[property(min = -0.1, max = 0.1, step = 0.0005, category = "Lateral CA")]
    pub lateral_ca_d1: f32,
    /// Lateral CA: quadratic magnification change across the spectrum (unitless).
    #[property(min = -0.1, max = 0.1, step = 0.0005, category = "Lateral CA")]
    pub lateral_ca_d2: f32,
    /// Flat and dome port: refractive index of water (0: 1.333).
    #[property(min = 0.0, max = 2.0, step = 0.001, category = "Underwater Port")]
    pub port_index: f32,
    /// Flat and dome port: index change across the spectrum (blue higher;
    /// water is about 0.006).
    #[property(min = -0.05, max = 0.05, step = 0.0005, category = "Underwater Port")]
    pub port_dispersion: f32,
    /// Dome port: dome radius in metres.
    #[property(min = 0.01, max = 1.0, step = 0.005, category = "Underwater Port")]
    pub dome_radius_m: f32,
    /// Dome port: entrance pupil offset from the dome centre in metres
    /// (positive toward the glass).
    #[property(min = -0.5, max = 0.5, step = 0.001, category = "Underwater Port")]
    pub dome_pupil_offset_m: f32,
    /// Dome port: scale of the virtual image's field curvature (0 off, 1 physical).
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Underwater Port")]
    pub dome_curvature: f32,
    /// Natural vignette: amount of cos^4 falloff (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Vignetting")]
    pub natural_vignette_amount: f32,
    /// Optical vignette: f-number at which the barrel radius holds (0: the
    /// current one).
    #[property(min = 0.0, max = 32.0, step = 0.1, category = "Vignetting")]
    pub vignette_reference_f_number: f32,
    /// Mechanical vignette: a rectangular matte box instead of a circular hood.
    #[property(category = "Vignetting")]
    pub hood_rectangular: bool,
    /// Mechanical vignette: hood radius or matte-box half width in image heights.
    #[property(min = 0.0, max = 3.0, step = 0.005, category = "Vignetting")]
    pub hood_size_x: f32,
    /// Mechanical vignette: matte-box half height in image heights.
    #[property(min = 0.0, max = 3.0, step = 0.005, category = "Vignetting")]
    pub hood_size_y: f32,
    /// Mechanical vignette: soft edge width in image heights.
    #[property(min = 0.0, max = 1.0, step = 0.005, category = "Vignetting")]
    pub hood_feather: f32,
    /// Mechanical vignette: matte-box rotation in degrees.
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Vignetting")]
    pub hood_rotation_deg: f32,
    /// Neutral density: stops of light removed.
    #[property(min = 0.0, max = 16.0, step = 0.1, category = "Filters")]
    pub nd_stops: f32,
    /// Graduated ND: stops of density on the dark side.
    #[property(min = 0.0, max = 16.0, step = 0.1, category = "Filters")]
    pub grad_nd_stops: f32,
    /// Graduated ND: direction pointing to the dark side in degrees (-90: top
    /// dark, 90: bottom dark).
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Filters")]
    pub grad_nd_angle_deg: f32,
    /// Graduated ND: position of the transition line in image heights.
    #[property(min = -1.0, max = 1.0, step = 0.005, category = "Filters")]
    pub grad_nd_offset: f32,
    /// Graduated ND: transition width in image heights (hard 0.01, soft 0.5).
    #[property(min = 0.0, max = 1.0, step = 0.005, category = "Filters")]
    pub grad_nd_softness: f32,
    /// Colour filter: linear red transmittance. Graduated ND: red transmittance
    /// at full density (1: neutral).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Filters")]
    pub tint_r: f32,
    /// Colour filter: linear green transmittance. Graduated ND: green tint.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Filters")]
    pub tint_g: f32,
    /// Colour filter: linear blue transmittance. Graduated ND: blue tint.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Filters")]
    pub tint_b: f32,
    /// Colour filter: how far the transmittance applies (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Filters")]
    pub color_filter_amount: f32,
    /// T-stop loss: amount of the (f-number / T-stop)^2 light loss (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Filters")]
    pub t_stop_loss_amount: f32,
    /// Spherical glow: share of the light scattered into the halo at the
    /// reference f-number (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aberrations")]
    pub glow_amount: f32,
    /// Spherical glow: f-number at which the amount holds (0: 2.8).
    #[property(min = 0.0, max = 32.0, step = 0.1, category = "Aberrations")]
    pub glow_reference_f_number: f32,
    /// Spherical glow: falloff exponent k of 1/N^k when stopping down (0: 2).
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Aberrations")]
    pub glow_exponent: f32,
    /// Spherical glow: radius of the first lobe in image heights (0: 0.012).
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Aberrations")]
    pub glow_radius: f32,
    /// Spherical glow: weight of the wider lobes (0: 0.55).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aberrations")]
    pub glow_tail: f32,
    /// Coma: share of the light in the tail at the frame corner (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aberrations")]
    pub coma_amount: f32,
    /// Coma: tail length at the corner in image heights.
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Aberrations")]
    pub coma_length: f32,
    /// Coma: power of the field radius in the share (0: 1).
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Aberrations")]
    pub coma_exponent: f32,
    /// Coma: taper power of the tail's density (0: 2).
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Aberrations")]
    pub coma_shape: f32,
    /// Astigmatism: long-axis blur at the corner in image heights (positive
    /// elongates points along the radius, negative across it).
    #[property(min = -0.2, max = 0.2, step = 0.001, category = "Aberrations")]
    pub astigmatism_amount: f32,
    /// Astigmatism: power of the field radius (0: 2).
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Aberrations")]
    pub astigmatism_exponent: f32,
    /// Astigmatism: short axis over long axis (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aberrations")]
    pub astigmatism_minor_ratio: f32,
    /// Corner softness: blur standard deviation at the corner in image heights.
    #[property(min = 0.0, max = 0.2, step = 0.0005, category = "Aberrations")]
    pub corner_softness_sigma: f32,
    /// Corner softness: power of the field radius (0: 2).
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Aberrations")]
    pub corner_softness_exponent: f32,
    /// Corner softness: field radius where the blur begins (0..1, 1 is the corner).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Aberrations")]
    pub corner_softness_start: f32,
    /// Diffusion, Pro-Mist, Black Pro-Mist, Glimmerglass, Fog: share of the
    /// light scattered into the halo (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Diffusion")]
    pub diffusion_strength: f32,
    /// Diffusion family: first lobe's standard deviation in image heights
    /// (0: the kind's default).
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Diffusion")]
    pub diffusion_radius: f32,
    /// Diffusion family: weight ratio of successive lobes (small stays near
    /// the highlight, large reaches far; 0: the kind's default).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Diffusion")]
    pub diffusion_tail: f32,
    /// Glimmerglass: contrast of the glints (0: 0.8).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Diffusion")]
    pub glint_contrast: f32,
    /// Star filter: number of spikes (2..16).
    #[property(min = 2.0, max = 16.0, step = 1.0, category = "Star Filter")]
    pub star_points: u32,
    /// Star filter: rotation of the first spike in degrees (y down).
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Star Filter")]
    pub star_rotation_deg: f32,
    /// Star filter: spike length in image heights.
    #[property(min = 0.0, max = 1.0, step = 0.005, category = "Star Filter")]
    pub star_length: f32,
    /// Star filter: share of the light in the spikes (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Star Filter")]
    pub star_intensity: f32,
    /// Star filter: fade exponent along a spike.
    #[property(min = 0.0, max = 8.0, step = 0.1, category = "Star Filter")]
    pub star_falloff: f32,
    /// Halation: share of the light scattered into the halo (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Halation")]
    pub halation_strength: f32,
    /// Halation: first lobe's standard deviation in image heights (0: 0.02).
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Halation")]
    pub halation_radius: f32,
    /// Halation: red scatter weight (all three 0: 1, 0.35, 0.08).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Halation")]
    pub halation_tint_r: f32,
    /// Halation: green scatter weight.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Halation")]
    pub halation_tint_g: f32,
    /// Halation: blue scatter weight.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Halation")]
    pub halation_tint_b: f32,
    /// Halation: weight of the second, wider lobe (0: 0.5).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Halation")]
    pub halation_tail: f32,
    /// Water drops: displacement at a unit normal in image heights.
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Contaminants")]
    pub drops_refraction: f32,
    /// Water drops: layer of the mask array holding the drop normals.
    #[property(min = 0.0, max = 63.0, step = 1.0, category = "Contaminants")]
    pub drops_normal_layer: u32,
    /// Water drops: standard deviation of the local defocus in image heights.
    #[property(min = 0.0, max = 0.2, step = 0.0005, category = "Contaminants")]
    pub drops_defocus: f32,
    /// Smear: share of the light spread along the direction (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Contaminants")]
    pub smear_strength: f32,
    /// Smear: standard deviation along the direction in image heights (0: 0.03).
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Contaminants")]
    pub smear_length: f32,
    /// Smear: direction in degrees (y down).
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Contaminants")]
    pub smear_angle_deg: f32,
    /// Dirt: share of the light scattered where the region covers (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Contaminants")]
    pub dirt_strength: f32,
    /// Dirt: first lobe's standard deviation in image heights (0: 0.02).
    #[property(min = 0.0, max = 0.5, step = 0.001, category = "Contaminants")]
    pub dirt_radius: f32,
    /// Dirt: light absorbed under full coverage (0..1).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Contaminants")]
    pub dirt_loss: f32,
    /// Dirt: weight ratio of successive lobes (0: 0.5).
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Contaminants")]
    pub dirt_tail: f32,
    /// Prescription: the baked lens that drives the element's region.
    #[property(category = "Prescription")]
    pub prescription_lens: LensPrescriptionChoice,
    /// Prescription: scale of the baked in-focus point spread (core blur and
    /// coma tail): 1 is the bake, 0 leaves it out.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Prescription")]
    pub psf_amount: f32,
    /// User element: runs the snippet's `user_ray_map`.
    #[property(category = "User Element")]
    pub user_map: bool,
    /// User element: runs the snippet's `user_transmission`.
    #[property(category = "User Element")]
    pub user_transmission: bool,
    /// User element: runs the snippet's `user_focus`.
    #[property(category = "User Element")]
    pub user_focus: bool,
    /// User element: `user_ray_map` depends on the wavelength, so the
    /// composite samples the spectrum.
    #[property(category = "User Element")]
    pub user_spectral: bool,
    /// User element: parameter 0, handed to the hooks as `params[0]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p0: f32,
    /// User element: parameter 1, handed to the hooks as `params[1]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p1: f32,
    /// User element: parameter 2, handed to the hooks as `params[2]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p2: f32,
    /// User element: parameter 3, handed to the hooks as `params[3]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p3: f32,
    /// User element: parameter 4, handed to the hooks as `params[4]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p4: f32,
    /// User element: parameter 5, handed to the hooks as `params[5]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p5: f32,
    /// User element: parameter 6, handed to the hooks as `params[6]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p6: f32,
    /// User element: parameter 7, handed to the hooks as `params[7]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p7: f32,
    /// User element: parameter 8, handed to the hooks as `params[8]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p8: f32,
    /// User element: parameter 9, handed to the hooks as `params[9]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p9: f32,
    /// User element: parameter 10, handed to the hooks as `params[10]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p10: f32,
    /// User element: parameter 11, handed to the hooks as `params[11]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p11: f32,
    /// User element: parameter 12, handed to the hooks as `params[12]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p12: f32,
    /// User element: parameter 13, handed to the hooks as `params[13]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p13: f32,
    /// User element: parameter 14, handed to the hooks as `params[14]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p14: f32,
    /// User element: parameter 15, handed to the hooks as `params[15]`.
    #[property(min = -1000.0, max = 1000.0, step = 0.01, category = "User Element")]
    pub user_p15: f32,
}

impl Default for LensElementProps {
    fn default() -> Self {
        Self {
            enabled: true,
            kind: LensElementKind::Diopter,
            auto_feather: true,
            feather: 0.02,
            shape: LensRegionShape::HalfPlane,
            angle_deg: 0.0,
            offset: 0.0,
            center_x: 0.0,
            center_y: 0.0,
            radius_x: 0.25,
            radius_y: 0.25,
            inner_radius: 0.2,
            outer_radius: 0.5,
            polygon_vertices: 3,
            p0_x: -0.3,
            p0_y: -0.3,
            p1_x: 0.3,
            p1_y: -0.3,
            p2_x: 0.0,
            p2_y: 0.3,
            p3_x: 0.0,
            p3_y: 0.0,
            mask_layer: 0,
            mask_channel: 3,
            mask_invert: false,
            mask_scale: 1.0,
            mask_offset_u: 0.0,
            mask_offset_v: 0.0,
            mask_tile: false,
            focus_m: 1.0,
            seam_darkening: 0.0,
            mount_distance_m: 0.0,
            extra_blur_px: 12.0,
            inherit_iris: true,
            blades: 0,
            blade_curvature: 0.0,
            iris_rotation_deg: 0.0,
            round_until_f_number: 0.0,
            squeeze: 1.0,
            cats_eye: 0.0,
            barrel_radius: 0.0,
            swirl: 0.0,
            spherical: 0.0,
            spherical_asymmetry: 0.0,
            onion_amplitude: 0.0,
            onion_rings: 0.0,
            apodization: 0.0,
            obstruction: 0.0,
            aperture_texture_layer: 0,
            aperture_texture_amount: 0.0,
            red_shift_dpt: 0.0,
            green_shift_dpt: 0.0,
            blue_shift_dpt: 0.0,
            projection_model: LensProjectionModel::Rectilinear,
            kb_k1: 0.0,
            kb_k2: 0.0,
            kb_k3: 0.0,
            kb_k4: 0.0,
            panini_distance: 1.0,
            panini_compression: 1.0,
            bc_k1: 0.0,
            bc_k2: 0.0,
            bc_k3: 0.0,
            bc_k4: 0.0,
            bc_k5: 0.0,
            bc_k6: 0.0,
            bc_p1: 0.0,
            bc_p2: 0.0,
            division_l1: 0.0,
            division_l2: 0.0,
            mumps_kx1: 0.0,
            mumps_kx2: 0.0,
            mumps_ky1: 0.0,
            mumps_ky2: 0.0,
            shift_x: 0.0,
            shift_y: 0.0,
            keystone_x: 0.0,
            keystone_y: 0.0,
            breathing_per_dpt: 0.0,
            breathing_reference_dpt: 0.0,
            prism_count: 3,
            prism_offset: 0.02,
            prism_angle_deg: 0.0,
            prism_ring: false,
            prism_spin_deg: 0.0,
            prism_falloff: 0.0,
            lateral_ca_d1: 0.0,
            lateral_ca_d2: 0.0,
            port_index: 1.333,
            port_dispersion: 0.006,
            dome_radius_m: 0.1,
            dome_pupil_offset_m: 0.0,
            dome_curvature: 1.0,
            natural_vignette_amount: 1.0,
            vignette_reference_f_number: 0.0,
            hood_rectangular: false,
            hood_size_x: 0.6,
            hood_size_y: 0.4,
            hood_feather: 0.1,
            hood_rotation_deg: 0.0,
            nd_stops: 1.0,
            grad_nd_stops: 2.0,
            grad_nd_angle_deg: -90.0,
            grad_nd_offset: 0.0,
            grad_nd_softness: 0.25,
            tint_r: 1.0,
            tint_g: 1.0,
            tint_b: 1.0,
            color_filter_amount: 1.0,
            t_stop_loss_amount: 1.0,
            glow_amount: 0.3,
            glow_reference_f_number: 0.0,
            glow_exponent: 0.0,
            glow_radius: 0.0,
            glow_tail: 0.0,
            coma_amount: 0.3,
            coma_length: 0.05,
            coma_exponent: 0.0,
            coma_shape: 0.0,
            astigmatism_amount: 0.01,
            astigmatism_exponent: 0.0,
            astigmatism_minor_ratio: 0.0,
            corner_softness_sigma: 0.01,
            corner_softness_exponent: 0.0,
            corner_softness_start: 0.3,
            diffusion_strength: 0.25,
            diffusion_radius: 0.0,
            diffusion_tail: 0.0,
            glint_contrast: 0.0,
            star_points: 4,
            star_rotation_deg: 0.0,
            star_length: 0.2,
            star_intensity: 0.2,
            star_falloff: 1.0,
            halation_strength: 0.4,
            halation_radius: 0.0,
            halation_tint_r: 0.0,
            halation_tint_g: 0.0,
            halation_tint_b: 0.0,
            halation_tail: 0.0,
            drops_refraction: 0.02,
            drops_normal_layer: 0,
            drops_defocus: 0.005,
            smear_strength: 0.3,
            smear_length: 0.0,
            smear_angle_deg: 0.0,
            dirt_strength: 0.3,
            dirt_radius: 0.0,
            dirt_loss: 0.1,
            dirt_tail: 0.0,
            prescription_lens: LensPrescriptionChoice::DoubleGauss50F2,
            psf_amount: 1.0,
            user_map: false,
            user_transmission: false,
            user_focus: false,
            user_spectral: false,
            user_p0: 0.0,
            user_p1: 0.0,
            user_p2: 0.0,
            user_p3: 0.0,
            user_p4: 0.0,
            user_p5: 0.0,
            user_p6: 0.0,
            user_p7: 0.0,
            user_p8: 0.0,
            user_p9: 0.0,
            user_p10: 0.0,
            user_p11: 0.0,
            user_p12: 0.0,
            user_p13: 0.0,
            user_p14: 0.0,
            user_p15: 0.0,
        }
    }
}

impl LensElementProps {
    /// Whether [`Self::to_row`] reads the field `name` for this element's
    /// kind, region shape and switches; the inspector shows only these.
    pub fn reads(&self, name: &str) -> bool {
        use LensRegionShape as S;
        let shape = self.shape;
        match name {
            "enabled" | "kind" | "shape" => true,
            "auto_feather" => shape != S::Mask,
            "feather" => shape != S::Mask && !self.auto_feather,
            "angle_deg" => matches!(shape, S::HalfPlane | S::Ellipse),
            "offset" => shape == S::HalfPlane,
            "center_x" | "center_y" => matches!(shape, S::Ellipse | S::RadialBand),
            "radius_x" | "radius_y" => shape == S::Ellipse,
            "inner_radius" | "outer_radius" => shape == S::RadialBand,
            "polygon_vertices" | "p0_x" | "p0_y" | "p1_x" | "p1_y" | "p2_x" | "p2_y" => {
                shape == S::Polygon
            }
            "p3_x" | "p3_y" => shape == S::Polygon && self.polygon_vertices >= 4,
            _ if name.starts_with("mask_") => shape == S::Mask,
            _ if !kind_fields(self.kind).contains(&name) => false,
            "blades" | "blade_curvature" | "iris_rotation_deg" => !self.inherit_iris,
            _ if name.starts_with("kb_") => {
                self.projection_model == LensProjectionModel::KannalaBrandt
            }
            _ if name.starts_with("panini_") => {
                self.projection_model == LensProjectionModel::Panini
            }
            "hood_size_y" | "hood_rotation_deg" => self.hood_rectangular,
            _ => true,
        }
    }

    /// The element a preset describes.
    pub fn from_preset(element: &PresetElement) -> Self {
        let mut props = Self {
            kind: element.kind,
            focus_m: if element.kind == LensElementKind::Diopter {
                element.amount
            } else {
                0.0
            },
            extra_blur_px: if element.kind == LensElementKind::SweetSpot {
                element.amount
            } else {
                0.0
            },
            seam_darkening: element.seam_darkening,
            auto_feather: element.feather.is_none(),
            feather: element.feather.unwrap_or(0.02),
            ..Self::default()
        };
        match element.region {
            PresetRegion::FullFrame => props.shape = LensRegionShape::FullFrame,
            PresetRegion::HalfPlane { angle_deg, offset } => {
                props.shape = LensRegionShape::HalfPlane;
                props.angle_deg = angle_deg;
                props.offset = offset;
            }
            PresetRegion::Ellipse {
                center,
                radii,
                rotation_deg,
            } => {
                props.shape = LensRegionShape::Ellipse;
                (props.center_x, props.center_y) = (center[0], center[1]);
                (props.radius_x, props.radius_y) = (radii[0], radii[1]);
                props.angle_deg = rotation_deg;
            }
            PresetRegion::RadialBand {
                inner,
                outer,
                center,
            } => {
                props.shape = LensRegionShape::RadialBand;
                (props.inner_radius, props.outer_radius) = (inner, outer);
                (props.center_x, props.center_y) = (center[0], center[1]);
            }
            PresetRegion::Mask { layer, channel } => {
                props.shape = LensRegionShape::Mask;
                (props.mask_layer, props.mask_channel) = (layer, channel);
            }
        }
        if let Some(tune) = element.tune {
            tune(&mut props);
        }
        props
    }
}

fn serialize_lens_element_json(value: &LensElementProps) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn deserialize_lens_element_json(value: serde_json::Value) -> ReflectResult<LensElementProps> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

#[pulsar_type(
    serialize_json_with = serialize_lens_element_json,
    deserialize_json_with = deserialize_lens_element_json
)]
pub type RegisteredLensElementProps = LensElementProps;

/// The kind fields [`LensElementProps::to_row`] reads for `kind` (before
/// the per-field conditions in [`LensElementProps::reads`]).
fn kind_fields(kind: LensElementKind) -> &'static [&'static str] {
    use LensElementKind as K;
    match kind {
        K::Diopter => &["focus_m", "seam_darkening", "mount_distance_m"],
        K::SweetSpot => &["extra_blur_px"],
        K::Pupil => &[
            "inherit_iris",
            "blades",
            "blade_curvature",
            "iris_rotation_deg",
            "round_until_f_number",
            "squeeze",
            "cats_eye",
            "barrel_radius",
            "swirl",
            "spherical",
            "spherical_asymmetry",
            "onion_amplitude",
            "onion_rings",
            "apodization",
            "obstruction",
            "aperture_texture_layer",
            "aperture_texture_amount",
        ],
        K::LongitudinalCa => &["red_shift_dpt", "green_shift_dpt", "blue_shift_dpt"],
        K::Projection => &[
            "projection_model",
            "kb_k1",
            "kb_k2",
            "kb_k3",
            "kb_k4",
            "panini_distance",
            "panini_compression",
        ],
        K::BrownConrady => &[
            "bc_k1", "bc_k2", "bc_k3", "bc_k4", "bc_k5", "bc_k6", "bc_p1", "bc_p2",
        ],
        K::Division => &["division_l1", "division_l2"],
        K::AnamorphicDistortion => &["mumps_kx1", "mumps_kx2", "mumps_ky1", "mumps_ky2"],
        K::AnamorphicSqueeze => &["squeeze"],
        K::Shift => &["shift_x", "shift_y"],
        K::Keystone => &["keystone_x", "keystone_y"],
        K::FocusBreathing => &["breathing_per_dpt", "breathing_reference_dpt"],
        K::Prism => &[
            "prism_count",
            "prism_offset",
            "prism_angle_deg",
            "prism_ring",
            "prism_spin_deg",
            "prism_falloff",
        ],
        K::LateralCa => &["lateral_ca_d1", "lateral_ca_d2"],
        K::FlatPort => &["port_index", "port_dispersion"],
        K::DomePort => &[
            "dome_radius_m",
            "dome_pupil_offset_m",
            "port_index",
            "port_dispersion",
            "dome_curvature",
        ],
        K::NaturalVignette => &["natural_vignette_amount"],
        K::OpticalVignette => &["cats_eye", "barrel_radius", "vignette_reference_f_number"],
        K::MechanicalVignette => &[
            "hood_rectangular",
            "hood_size_x",
            "hood_size_y",
            "hood_feather",
            "hood_rotation_deg",
        ],
        K::NdFilter => &["nd_stops"],
        K::GraduatedNd => &[
            "grad_nd_stops",
            "grad_nd_angle_deg",
            "grad_nd_offset",
            "grad_nd_softness",
            "tint_r",
            "tint_g",
            "tint_b",
        ],
        K::ColorFilter => &["tint_r", "tint_g", "tint_b", "color_filter_amount"],
        K::TStopLoss => &["t_stop_loss_amount"],
        K::SphericalGlow => &[
            "glow_amount",
            "glow_reference_f_number",
            "glow_exponent",
            "glow_radius",
            "glow_tail",
        ],
        K::Coma => &["coma_amount", "coma_length", "coma_exponent", "coma_shape"],
        K::Astigmatism => &[
            "astigmatism_amount",
            "astigmatism_exponent",
            "astigmatism_minor_ratio",
        ],
        K::CornerSoftness => &[
            "corner_softness_sigma",
            "corner_softness_exponent",
            "corner_softness_start",
        ],
        K::Diffusion | K::ProMist | K::BlackProMist | K::Fog => {
            &["diffusion_strength", "diffusion_radius", "diffusion_tail"]
        }
        K::Glimmerglass => &[
            "diffusion_strength",
            "diffusion_radius",
            "diffusion_tail",
            "glint_contrast",
        ],
        K::StarFilter => &[
            "star_points",
            "star_rotation_deg",
            "star_length",
            "star_intensity",
            "star_falloff",
        ],
        K::Halation => &[
            "halation_strength",
            "halation_radius",
            "halation_tint_r",
            "halation_tint_g",
            "halation_tint_b",
            "halation_tail",
        ],
        K::WaterDrops => &["drops_refraction", "drops_normal_layer", "drops_defocus"],
        K::Smear => &["smear_strength", "smear_length", "smear_angle_deg"],
        K::Dirt => &["dirt_strength", "dirt_radius", "dirt_loss", "dirt_tail"],
        K::Prescription => &["prescription_lens", "psf_amount"],
        K::User => &[
            "user_map",
            "user_transmission",
            "user_focus",
            "user_spectral",
            "user_p0",
            "user_p1",
            "user_p2",
            "user_p3",
            "user_p4",
            "user_p5",
            "user_p6",
            "user_p7",
            "user_p8",
            "user_p9",
            "user_p10",
            "user_p11",
            "user_p12",
            "user_p13",
            "user_p14",
            "user_p15",
        ],
    }
}

impl helio_component::components::reflected_list::ReflectedListItem for LensElementProps {
    const CLASS_NAME: &'static str = "LensElementProps";
    const NOUN: &'static str = "element";
    const MAX_ITEMS: usize = LENS_ELEMENT_SLOTS;

    fn title(&self, index: usize) -> String {
        format!(
            "{}. {:?} ({:?}){}",
            index + 1,
            self.kind,
            self.shape,
            if self.enabled { "" } else { " (off)" }
        )
    }

    fn shows(&self, prop: &pulsar_reflection::PropertyMetadata) -> bool {
        self.reads(prop.name)
    }
}

lens_enum! {
    /// A named lens setup. `Custom` uses the fields below it; any other
    /// preset replaces the optics, tilt, curvature, iris and element stack
    /// (and its focus distance, where it sets one) with its own. Bake a
    /// preset into the fields with the `bake_preset` method to adjust it.
    LensPreset {
        #[default]
        Custom,
        Standard50mmF2_8,
        Portrait85mmF1_4,
        SplitDiopter2Way,
        SplitDiopter3Way,
        TiltShiftMiniature,
        LensbabySweetSpot,
        Anamorphic2x,
        VintageHeliosSwirl,
        Fisheye8mm,
        UnderwaterFlatPort,
        ProMistQuarter,
        BlackProMistEighth,
        RainyLens,
        StarFilter6pt,
        FilmHalation,
        GradNd3Stop,
        DoubleGauss50mmF2Traced,
    }
}

impl LensPreset {
    /// The preset's data; `None` for `Custom`.
    pub fn data(self) -> Option<&'static LensPresetData> {
        match self {
            Self::Custom => None,
            other => LENS_PRESETS.iter().find(|p| p.preset == other),
        }
    }
}

/// Where a preset element acts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresetRegion {
    FullFrame,
    HalfPlane {
        angle_deg: f32,
        offset: f32,
    },
    Ellipse {
        center: [f32; 2],
        radii: [f32; 2],
        rotation_deg: f32,
    },
    RadialBand {
        inner: f32,
        outer: f32,
        center: [f32; 2],
    },
    /// One channel (0 red .. 3 alpha) of a layer of the mask array.
    Mask {
        layer: u32,
        channel: u32,
    },
}

/// One element of a preset: `amount` is the sharp distance in metres for a
/// diopter and pixels of extra defocus for a sweet spot; `tune` sets any
/// other field of the element (every kind added since is configured there).
#[derive(Clone, Copy, Debug)]
pub struct PresetElement {
    pub kind: LensElementKind,
    pub region: PresetRegion,
    pub amount: f32,
    /// `None`: derived from the aperture.
    pub feather: Option<f32>,
    pub seam_darkening: f32,
    pub tune: Option<fn(&mut LensElementProps)>,
}

/// A named lens setup as data.
#[derive(Clone, Copy, Debug)]
pub struct LensPresetData {
    pub preset: LensPreset,
    pub name: &'static str,
    pub focal_length_mm: f32,
    pub f_number: f32,
    pub aperture_blades: u32,
    pub tilt_deg: f32,
    pub tilt_axis_deg: f32,
    pub field_curvature_dpt: f32,
    /// `None` keeps the authored focus distance.
    pub focus_distance_m: Option<f32>,
    pub elements: &'static [PresetElement],
}

const fn diopter(focus_m: f32, region: PresetRegion) -> PresetElement {
    PresetElement {
        kind: LensElementKind::Diopter,
        region,
        amount: focus_m,
        feather: None,
        seam_darkening: 0.15,
        tune: None,
    }
}

/// A preset element of any kind over the whole frame (or `region`), with its
/// fields set by `tune`.
const fn tuned(
    kind: LensElementKind,
    region: PresetRegion,
    tune: fn(&mut LensElementProps),
) -> PresetElement {
    PresetElement {
        kind,
        region,
        amount: 0.0,
        feather: None,
        seam_darkening: 0.0,
        tune: Some(tune),
    }
}

const FULL: PresetRegion = PresetRegion::FullFrame;

/// The named presets. A split diopter names the distance its part of the
/// frame is sharp at; the pass gives it the power `D = 1/s' - 1/s` that
/// takes the lens's focus `s` there.
pub const LENS_PRESETS: &[LensPresetData] = &[
    LensPresetData {
        preset: LensPreset::Standard50mmF2_8,
        name: "Standard 50mm f/2.8",
        focal_length_mm: 50.0,
        f_number: 2.8,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[],
    },
    LensPresetData {
        preset: LensPreset::Portrait85mmF1_4,
        name: "Portrait 85mm f/1.4",
        focal_length_mm: 85.0,
        f_number: 1.4,
        aperture_blades: 9,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[],
    },
    // Right half of the frame focuses nearer; the seam is the filter's edge.
    LensPresetData {
        preset: LensPreset::SplitDiopter2Way,
        name: "2-way split diopter",
        focal_length_mm: 50.0,
        f_number: 5.6,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: Some(4.0),
        elements: &[diopter(
            0.6,
            PresetRegion::HalfPlane {
                angle_deg: 0.0,
                offset: 0.0,
            },
        )],
    },
    // Left third nearest, centre at the base focus, right third in between.
    LensPresetData {
        preset: LensPreset::SplitDiopter3Way,
        name: "3-way split diopter",
        focal_length_mm: 50.0,
        f_number: 5.6,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: Some(6.0),
        elements: &[
            diopter(
                0.5,
                PresetRegion::HalfPlane {
                    angle_deg: 180.0,
                    offset: 0.3,
                },
            ),
            diopter(
                1.1,
                PresetRegion::HalfPlane {
                    angle_deg: 0.0,
                    offset: 0.3,
                },
            ),
        ],
    },
    // A wedge-shaped focal plane: a sharp band across the frame, the rest
    // falling away, which reads as a miniature.
    LensPresetData {
        preset: LensPreset::TiltShiftMiniature,
        name: "Tilt-shift miniature",
        focal_length_mm: 65.0,
        f_number: 2.0,
        aperture_blades: 8,
        tilt_deg: 6.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: Some(5.0),
        elements: &[],
    },
    // Sharp in a central ellipse, increasingly soft outside it.
    LensPresetData {
        preset: LensPreset::LensbabySweetSpot,
        name: "Lensbaby sweet spot",
        focal_length_mm: 50.0,
        f_number: 2.0,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[PresetElement {
            kind: LensElementKind::SweetSpot,
            region: PresetRegion::Ellipse {
                center: [0.0, 0.0],
                radii: [0.22, 0.22],
                rotation_deg: 0.0,
            },
            amount: 14.0,
            feather: Some(0.14),
            seam_darkening: 0.0,
            tune: None,
        }],
    },
    // 2x anamorphic: bokeh twice as tall as wide, mumps (barrel across,
    // pincushion down) and the squeeze's doubled horizontal view.
    LensPresetData {
        preset: LensPreset::Anamorphic2x,
        name: "Anamorphic 2x (oval bokeh, mumps, squeeze)",
        focal_length_mm: 50.0,
        f_number: 2.8,
        aperture_blades: 0,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[
            tuned(LensElementKind::Pupil, FULL, |p| {
                p.inherit_iris = true;
                p.squeeze = 2.0;
                p.cats_eye = 0.35;
                p.barrel_radius = 1.0;
            }),
            tuned(LensElementKind::AnamorphicDistortion, FULL, |p| {
                p.mumps_kx1 = -0.04;
                p.mumps_ky1 = 0.03;
            }),
            tuned(LensElementKind::AnamorphicSqueeze, FULL, |p| {
                p.squeeze = 2.0
            }),
        ],
    },
    // A swirly, soft-cornered vintage portrait lens.
    LensPresetData {
        preset: LensPreset::VintageHeliosSwirl,
        name: "Vintage Helios swirl",
        focal_length_mm: 58.0,
        f_number: 2.0,
        aperture_blades: 8,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[
            tuned(LensElementKind::Pupil, FULL, |p| {
                p.swirl = 0.8;
                p.cats_eye = 0.6;
                p.barrel_radius = 1.0;
                p.spherical = 0.25;
            }),
            tuned(LensElementKind::OpticalVignette, FULL, |p| {
                p.cats_eye = 0.6;
                p.barrel_radius = 1.0;
            }),
            tuned(LensElementKind::CornerSoftness, FULL, |p| {
                p.corner_softness_sigma = 0.006;
                p.corner_softness_start = 0.4;
            }),
            tuned(LensElementKind::SphericalGlow, FULL, |p| {
                p.glow_amount = 0.15
            }),
        ],
    },
    LensPresetData {
        preset: LensPreset::Fisheye8mm,
        name: "8mm fisheye",
        focal_length_mm: 8.0,
        f_number: 5.6,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[
            tuned(LensElementKind::Projection, FULL, |p| {
                p.projection_model = LensProjectionModel::Equidistant
            }),
            tuned(LensElementKind::NaturalVignette, FULL, |p| {
                p.natural_vignette_amount = 0.6
            }),
            tuned(LensElementKind::LateralCa, FULL, |p| {
                p.lateral_ca_d1 = 0.004
            }),
        ],
    },
    // Behind a flat port the view narrows by the water's index and colours
    // split; water tints the light blue-green and scatters a little.
    LensPresetData {
        preset: LensPreset::UnderwaterFlatPort,
        name: "Underwater flat port",
        focal_length_mm: 24.0,
        f_number: 4.0,
        aperture_blades: 7,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[
            tuned(LensElementKind::FlatPort, FULL, |p| {
                p.port_index = 1.333;
                p.port_dispersion = 0.006;
            }),
            tuned(LensElementKind::ColorFilter, FULL, |p| {
                (p.tint_r, p.tint_g, p.tint_b) = (0.45, 0.85, 1.0);
                p.color_filter_amount = 0.5;
            }),
            tuned(LensElementKind::Diffusion, FULL, |p| {
                p.diffusion_strength = 0.1
            }),
        ],
    },
    LensPresetData {
        preset: LensPreset::ProMistQuarter,
        name: "Pro-Mist 1/4",
        focal_length_mm: 50.0,
        f_number: 2.8,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[tuned(LensElementKind::ProMist, FULL, |p| {
            p.diffusion_strength = 0.25
        })],
    },
    LensPresetData {
        preset: LensPreset::BlackProMistEighth,
        name: "Black Pro-Mist 1/8",
        focal_length_mm: 50.0,
        f_number: 2.8,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[tuned(LensElementKind::BlackProMist, FULL, |p| {
            p.diffusion_strength = 0.125
        })],
    },
    // Drops on the front glass, their footprint in the alpha of mask layer 0
    // (and their normals in its red and green), under a faint diffusion.
    LensPresetData {
        preset: LensPreset::RainyLens,
        name: "Rainy lens",
        focal_length_mm: 35.0,
        f_number: 2.8,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[
            tuned(
                LensElementKind::WaterDrops,
                PresetRegion::Mask {
                    layer: 0,
                    channel: 3,
                },
                |p| {
                    p.drops_refraction = 0.03;
                    p.drops_normal_layer = 0;
                    p.drops_defocus = 0.004;
                },
            ),
            tuned(LensElementKind::Diffusion, FULL, |p| {
                p.diffusion_strength = 0.08
            }),
        ],
    },
    LensPresetData {
        preset: LensPreset::StarFilter6pt,
        name: "Star filter 6pt",
        focal_length_mm: 50.0,
        f_number: 4.0,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[tuned(LensElementKind::StarFilter, FULL, |p| {
            p.star_points = 6;
            p.star_length = 0.2;
            p.star_intensity = 0.2;
        })],
    },
    LensPresetData {
        preset: LensPreset::FilmHalation,
        name: "Film halation",
        focal_length_mm: 50.0,
        f_number: 2.8,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[tuned(LensElementKind::Halation, FULL, |p| {
            p.halation_strength = 0.4;
            p.halation_radius = 0.025;
        })],
    },
    // Three stops of density over the top of the frame, softly blended.
    LensPresetData {
        preset: LensPreset::GradNd3Stop,
        name: "Grad ND 3-stop",
        focal_length_mm: 24.0,
        f_number: 8.0,
        aperture_blades: 6,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: Some(100.0),
        elements: &[tuned(LensElementKind::GraduatedNd, FULL, |p| {
            p.grad_nd_stops = 3.0;
            p.grad_nd_angle_deg = -90.0;
            p.grad_nd_offset = 0.05;
            p.grad_nd_softness = 0.3;
        })],
    },
    // The bundled double Gauss over the whole frame: its barrel distortion,
    // lateral colour, vignetting at the stop, cat's-eye bokeh, field curvature
    // and point spread are traced, and its focal length is the lens's.
    LensPresetData {
        preset: LensPreset::DoubleGauss50mmF2Traced,
        name: "Double Gauss 50mm f/2 (traced)",
        focal_length_mm: 50.0,
        f_number: 2.0,
        aperture_blades: 9,
        tilt_deg: 0.0,
        tilt_axis_deg: 0.0,
        field_curvature_dpt: 0.0,
        focus_distance_m: None,
        elements: &[tuned(LensElementKind::Prescription, FULL, |p| {
            p.prescription_lens = LensPrescriptionChoice::DoubleGauss50F2;
            p.psf_amount = 1.0;
        })],
    },
];

/// A camera's lens (authored).
#[engine_class(
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize,
    version = 2
)]
#[category("Camera", category_color = "#3AA0FF")]
#[category("Optics", category_color = "#E0B040")]
#[category("Focus", category_color = "#50C878")]
#[category("Focal Surface", category_color = "#C080E0")]
#[category("Elements", category_color = "#E07050")]
#[category("Flare", category_color = "#E0B040")]
#[serde(default)]
pub struct CameraLensComponent {
    #[property(category = "Camera")]
    pub enabled: bool,
    /// Render view this lens belongs to (the editor viewport is view 0) when
    /// the view's camera brings no lens: a lens on the object of the camera a
    /// view looks through is that view's, whatever this says.
    #[property(category = "Camera")]
    pub view_id: u32,
    /// The view renders the field of view of the focal length on the sensor
    /// (the sensor width across the image), like a physical camera. Off: the
    /// view keeps its own field of view (the viewport's setting, the game
    /// camera's), and the lens only shapes the image within it.
    #[property(category = "Camera")]
    pub drive_field_of_view: bool,
    /// A named setup, or Custom to use the fields below.
    #[property(category = "Camera")]
    pub preset: LensPreset,
    #[property(min = 4.0, max = 1200.0, step = 1.0, category = "Optics")]
    pub focal_length_mm: f32,
    #[property(min = 0.7, max = 64.0, step = 0.1, category = "Optics")]
    pub f_number: f32,
    /// Transmission stop, carried for exposure (0: the f-number).
    #[property(min = 0.0, max = 64.0, step = 0.1, category = "Optics")]
    pub t_stop: f32,
    #[property(min = 1.0, max = 120.0, step = 0.1, category = "Optics")]
    pub sensor_width_mm: f32,
    /// 0 derives the height at 3:2.
    #[property(min = 0.0, max = 120.0, step = 0.1, category = "Optics")]
    pub sensor_height_mm: f32,
    /// Iris blades (0: circular); shape the flare pupil.
    #[property(min = 0.0, max = 16.0, step = 1.0, category = "Optics")]
    pub aperture_blades: u32,
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Optics")]
    pub aperture_rotation_deg: f32,
    #[property(min = 0.0, max = 64.0, step = 0.5, category = "Optics")]
    pub max_coc_px: f32,
    #[property(category = "Optics")]
    pub quality: LensGatherQuality,
    #[property(category = "Focus")]
    pub focus_mode: LensFocusMode,
    /// Manual focus distance in metres.
    #[property(min = 0.05, max = 100000.0, step = 0.05, category = "Focus")]
    pub focus_distance_m: f32,
    /// Autofocus point in uv (0..1, y down) and its sample radius.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Focus")]
    pub af_u: f32,
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Focus")]
    pub af_v: f32,
    #[property(min = 0.0, max = 0.5, step = 0.005, category = "Focus")]
    pub af_radius: f32,
    /// Object focus: what is kept in focus, by id or name.
    #[added(in = 2)]
    #[property(category = "Focus")]
    pub focus_target: String,
    /// Ease rate of a lens that refocuses, in 1/s (0: instant).
    #[property(min = 0.0, max = 60.0, step = 0.1, category = "Focus")]
    pub af_speed: f32,
    /// Scheimpflug tilt of the focal plane in degrees, about an axis in
    /// the image plane at `tilt_axis_deg` from +x.
    #[property(min = -30.0, max = 30.0, step = 0.1, category = "Focal Surface")]
    pub tilt_deg: f32,
    #[property(min = -180.0, max = 180.0, step = 1.0, category = "Focal Surface")]
    pub tilt_axis_deg: f32,
    /// Petzval field curvature in dioptres at the frame corner.
    #[property(min = -4.0, max = 4.0, step = 0.01, category = "Focal Surface")]
    pub field_curvature_dpt: f32,
    /// The ordered element stack (at most [`LENS_ELEMENT_SLOTS`]); ignored
    /// by a preset other than Custom.
    #[property(category = "Elements")]
    pub elements: Vec<LensElementProps>,
    /// The lens's flare: ghosts, halo, glare, streaks and starburst from
    /// everything bright in frame and from scene lights. Per camera; a
    /// post-process volume cannot override it.
    #[property(category = "Flare")]
    pub flare: crate::flare::LensFlareProps,
}

impl Default for CameraLensComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            view_id: 0,
            drive_field_of_view: true,
            preset: LensPreset::Custom,
            focal_length_mm: 50.0,
            f_number: 2.8,
            t_stop: 0.0,
            sensor_width_mm: 36.0,
            sensor_height_mm: 24.0,
            aperture_blades: 6,
            aperture_rotation_deg: 0.0,
            max_coc_px: 0.0,
            quality: LensGatherQuality::Economical,
            focus_mode: LensFocusMode::Manual,
            focus_distance_m: 3.0,
            af_u: 0.5,
            af_v: 0.5,
            af_radius: 0.0,
            focus_target: String::new(),
            af_speed: 0.0,
            tilt_deg: 0.0,
            tilt_axis_deg: 0.0,
            field_curvature_dpt: 0.0,
            elements: Vec::new(),
            flare: crate::flare::LensFlareProps::default(),
        }
    }
}

impl CameraLensComponent {
    /// This lens set to `preset`'s values in its own fields, as `Custom`,
    /// ready to adjust. Returns false for `Custom`.
    pub fn bake_preset(&mut self, preset: LensPreset) -> bool {
        let Some(data) = preset.data() else {
            return false;
        };
        self.focal_length_mm = data.focal_length_mm;
        self.f_number = data.f_number;
        self.aperture_blades = data.aperture_blades;
        self.tilt_deg = data.tilt_deg;
        self.tilt_axis_deg = data.tilt_axis_deg;
        self.field_curvature_dpt = data.field_curvature_dpt;
        if let Some(distance) = data.focus_distance_m {
            self.focus_distance_m = distance;
        }
        self.elements = data
            .elements
            .iter()
            .map(LensElementProps::from_preset)
            .collect();
        self.preset = LensPreset::Custom;
        true
    }

    /// The lens with its preset applied: the authored fields, with the
    /// preset's values in place of the optics and the element stack.
    pub fn resolved(&self) -> Self {
        let mut lens = self.clone();
        if lens.bake_preset(self.preset) {
            lens.preset = self.preset;
        }
        lens
    }
}

#[world_component]
impl CameraLensComponent {}

/// The lens's script methods.
fn camera_lens_methods() -> Vec<pulsar_reflection::MethodMetadata> {
    use pulsar_reflection::{
        EngineClass, MethodFlags, MethodMetadata, MethodParameter, MethodReturnType,
        RUNTIME_TYPE_REGISTRY,
    };
    let (Some(u32_info), Some(bool_info)) = (
        RUNTIME_TYPE_REGISTRY.get::<u32>(),
        RUNTIME_TYPE_REGISTRY.get::<bool>(),
    ) else {
        return Vec::new();
    };
    vec![MethodMetadata {
        name: "bake_preset",
        display_name: "Bake Preset".into(),
        category: Some("Camera"),
        params: vec![MethodParameter {
            name: "preset_index",
            type_info: u32_info,
        }],
        return_type: Some(MethodReturnType {
            type_info: bool_info,
        }),
        flags: MethodFlags::NONE,
        caller: Box::new(
            |instance: &mut dyn EngineClass, args: Vec<Box<dyn std::any::Any>>| {
                let index = *args.first()?.downcast_ref::<u32>()? as usize;
                let preset = *LensPreset::ALL.get(index)?;
                let lens = instance
                    .as_any_mut()
                    .downcast_mut::<CameraLensComponent>()?;
                Some(Box::new(lens.bake_preset(preset)))
            },
        ),
    }]
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::ComponentMethodRegistration {
        class_name: CAMERA_LENS_CLASS_NAME,
        methods: camera_lens_methods,
    }
}
