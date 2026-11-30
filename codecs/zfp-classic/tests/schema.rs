#![expect(missing_docs)]

use ::{
    ndarray as _, postcard as _, schemars as _, serde as _, serde_json as _, thiserror as _,
    zfp_sys as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_zfp_classic::ZfpClassicCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<ZfpClassicCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("ZfpClassic schema has changed\n===\n{schema}\n===");
    }
}
