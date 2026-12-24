//! The camera lens as a feature: its elements (water drops, iris shapes,
//! user lenses) over the resolved scene colour, at the frame's resolved
//! slot. It reads the colour chain's current colour and advances it to
//! [`crate::LENS_COLOR`].

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{color, FrameNode, Slot};

use crate::{LensLimits, LensPass, LensUser, LENS_COLOR};

/// The camera lens ([`crate`]).
pub struct LensFeature;

impl Feature for LensFeature {
    fn id(&self) -> &'static str {
        "helio.lens"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<LensPass>();
        registrar.consumes(crate::CAMERA_LENSES);
        registrar.consumes(crate::LENS_ELEMENTS);
        registrar.node(
            pass_node(
                "lens",
                "Lens: Elements",
                "Passes: Post",
                "Lens elements: water drops, iris shapes and user lenses.",
                |build| {
                    let input = color::current(build.env);
                    let alias = color::alias(build.env);
                    let user = build.env.setting::<LensUser>().map(|user| user.0);
                    let pass = LensPass::new_with_user(build.env.device, user)
                        .with_limits(
                            build
                                .env
                                .setting::<LensLimits>()
                                .copied()
                                .unwrap_or_default(),
                        )
                        .with_color_input(input)
                        .with_color_alias(alias)
                        .with_bundled_resources();
                    // Without a lens the image goes on as it came. The chain
                    // names one image a colour may stand in for, so an input
                    // that already stands in for another is copied.
                    let pass = if alias.is_none() {
                        color::advance_aliasing(build.env, LENS_COLOR, input);
                        pass.with_input_handed_on()
                    } else {
                        color::advance(build.env, LENS_COLOR);
                        pass
                    };
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .in_slot(Slot::Resolved, 0),
        );
    }
}
