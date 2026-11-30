#![expect(missing_docs)]

use ::{ndarray as _, num_traits as _, schemars as _, serde as _, thiserror as _};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_round::RoundCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<RoundCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("Round schema has changed\n===\n{schema}\n===");
    }
}
