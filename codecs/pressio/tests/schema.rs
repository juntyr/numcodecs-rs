#![expect(missing_docs)]

use ::{
    fragile as _, libpressio as _, ndarray as _, schemars as _, serde as _, serde_json as _,
    serde_ndim as _, thiserror as _,
};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_pressio::PressioCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<PressioCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("Pressio schema has changed\n===\n{schema}\n===");
    }
}

numcodecs_registry::export_global! {
    static REGISTRY: numcodecs_registry::EmptyRegistry = numcodecs_registry::EmptyRegistry;
}
