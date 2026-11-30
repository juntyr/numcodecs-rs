#![expect(missing_docs)]

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_random_projection::RandomProjectionCodec;

use ::{
    ndarray as _, ndarray_rand as _, num_traits as _, schemars as _, serde as _, serde_json as _,
    thiserror as _,
};

#[test]
fn schema() {
    let schema = StaticCodecType::<RandomProjectionCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("RandomProjection schema has changed\n===\n{schema}\n===");
    }
}
