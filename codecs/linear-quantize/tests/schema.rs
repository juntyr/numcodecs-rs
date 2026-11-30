#![expect(missing_docs)]

use ::{
    ndarray as _, num_traits as _, postcard as _, schemars as _, serde as _, serde_repr as _,
    thiserror as _, twofloat as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_linear_quantize::LinearQuantizeCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<LinearQuantizeCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("LinearQuantize schema has changed\n===\n{schema}\n===");
    }
}
