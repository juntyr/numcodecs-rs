#![expect(missing_docs)]

use ::{
    ndarray as _, postcard as _, schemars as _, serde as _, thiserror as _, zstd as _,
    zstd_sys as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_zstd::ZstdCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<ZstdCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("Zstd schema has changed\n===\n{schema}\n===");
    }
}
