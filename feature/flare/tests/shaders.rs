//! The flare's response shader, with the prelude and the snippets it opts into
//! resolved, validates: with the shadow maps, and with rays.

fn validates(source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
    let source = helio_core::shader::resolve_with(source, snippets);
    let source = source.as_ref();
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{error:?}"));
}

#[test]
fn the_lens_response_shader_validates() {
    validates(
        include_str!("../shaders/lens_response.wgsl"),
        &helio_pass_flare::response_snippets(),
    );
}

#[test]
fn the_traced_lens_response_validates_on_every_texture_table() {
    use helio_mats::MaterialBindingMode::{BindingArray, Expanded};
    for mode in [BindingArray, Expanded] {
        let table = helio_mats::MaterialBindingConfig {
            mode,
            max_textures: 11,
        };
        validates(
            &helio_pass_flare::traced_response_source(table),
            &helio_pass_flare::traced_response_snippets(),
        );
    }
}
