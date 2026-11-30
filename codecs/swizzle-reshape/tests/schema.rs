#![expect(missing_docs)]

use ::{ndarray as _, schemars as _, serde as _, serde_json as _, thiserror as _};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_swizzle_reshape::SwizzleReshapeCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<SwizzleReshapeCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("SwizzleReshape schema has changed\n===\n{schema}\n===");
    }
}
