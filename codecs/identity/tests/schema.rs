#![expect(missing_docs)]

use ::{schemars as _, serde as _, thiserror as _};

use numcodecs::{DynCodecType, StaticCodecType};
use numcodecs_identity::IdentityCodec;

#[test]
fn schema() {
    let schema = StaticCodecType::<IdentityCodec>::of()
        .codec_config_schema()
        .to_value();

    #[expect(clippy::panic)]
    if Some(&schema)
        != serde_json::from_str(include_str!("schema.json"))
            .ok()
            .as_ref()
    {
        panic!("Identity schema has changed\n===\n{schema}\n===");
    }
}
