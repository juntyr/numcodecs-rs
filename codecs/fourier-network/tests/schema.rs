#![expect(missing_docs)]

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_fourier_network::FourierNetworkCodec;

use ::{
    burn as _, bytemuck as _, itertools as _, log as _, ndarray as _, num_traits as _,
    schemars as _, serde as _, serde_json as _, simple_logger as _, thiserror as _,
    wasm_bindgen as _,
};

#[test]
fn schema() {
    let schema = StaticCodecType::<FourierNetworkCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("FourierNetwork schema has changed\n===\n{schema}\n===");
    }
}
