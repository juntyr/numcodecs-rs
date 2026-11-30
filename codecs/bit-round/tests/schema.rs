#![expect(missing_docs)]

use ::{ndarray as _, schemars as _, serde as _, thiserror as _};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_bit_round::BitRoundCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<BitRoundCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::manual_assert, clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("BitRound schema has changed\n===\n{schema}\n===");
    }
}
