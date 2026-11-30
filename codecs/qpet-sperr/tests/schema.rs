#![expect(missing_docs)]

use ::{
    ndarray as _, num_traits as _, postcard as _, qpet_sperr as _, schemars as _, serde as _,
    serde_json as _, thiserror as _, zstd_sys as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_qpet_sperr::QpetSperrCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<QpetSperrCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("QPET-SPERR schema has changed\n===\n{schema}\n===");
    }
}
