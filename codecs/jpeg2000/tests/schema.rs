#![expect(missing_docs)]

use ::{
    log as _, ndarray as _, num_traits as _, openjpeg_sys as _, postcard as _, schemars as _,
    serde as _, serde_json as _, simple_logger as _, thiserror as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_jpeg2000::Jpeg2000Codec;

#[test]
fn schema() {
    let schema = StaticCodecType::<Jpeg2000Codec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("Jpeg2000 schema has changed\n===\n{schema}\n===");
    }
}
