//! [![CI Status]][workflow] [![MSRV]][repo] [![Latest Version]][crates.io] [![Rust Doc Crate]][docs.rs] [![Rust Doc Main]][docs]
//!
//! [CI Status]: https://img.shields.io/github/actions/workflow/status/juntyr/numcodecs-rs/ci.yml?branch=main
//! [workflow]: https://github.com/juntyr/numcodecs-rs/actions/workflows/ci.yml?query=branch%3Amain
//!
//! [MSRV]: https://img.shields.io/badge/MSRV-1.88.0-blue
//! [repo]: https://github.com/juntyr/numcodecs-rs
//!
//! [Latest Version]: https://img.shields.io/crates/v/numcodecs-pressio
//! [crates.io]: https://crates.io/crates/numcodecs-pressio
//!
//! [Rust Doc Crate]: https://img.shields.io/docsrs/numcodecs-pressio
//! [docs.rs]: https://docs.rs/numcodecs-pressio/
//!
//! [Rust Doc Main]: https://img.shields.io/badge/docs-main-blue
//! [docs]: https://juntyr.github.io/numcodecs-rs/numcodecs_pressio
//!
//! libpressio codec wrapper for the [`numcodecs`] API.

use std::{
    borrow::Cow,
    collections::{BTreeMap, btree_map::Entry},
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
};

use fragile::Fragile;
use ndarray::{Array, ArrayView, ArrayViewMut, CowArray, Dim, Ix0, IxDyn};
use numcodecs::{
    AnyArray, AnyArrayAssignError, AnyArrayDType, AnyArrayView, AnyArrayViewMut, AnyCowArray,
    Codec, DynCodec, DynCodecType, ErasedDynCodec, StaticCodec, StaticCodecConfig,
    StaticCodecVersion,
};
use numcodecs_registry::Registry;
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

#[derive(Clone, Serialize, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
/// Pressio codec which applies the identity function, i.e. passes through the
/// input unchanged during encoding and decoding.
pub struct PressioCodec {
    /// The Pressio compressor
    #[serde(flatten)]
    pub compressor: PressioCompressor,
    /// The codec's encoding format version. Do not provide this parameter explicitly.
    #[serde(default, rename = "_version")]
    pub version: StaticCodecVersion<1, 0, 0>,
}

/// Pressio compressor
pub struct PressioCompressor {
    // get_config clones the compressor, but we want the config to include the
    //  compressor metrics
    // so we make cheap shallow clones whenever possible and then later make
    //  the compressor unique with the clone-on-write `Arc::make_mut`
    // we pinky-promise to only lock the inner `Mutex` for immutable access
    //  when we have read-only access, otherwise we can go through
    //  `Mutex::get_mut`
    inner: RwLock<Arc<PressioCompressorInner>>,
}

impl Clone for PressioCompressor {
    #[expect(clippy::unwrap_used)]
    fn clone(&self) -> Self {
        Self {
            inner: RwLock::new(self.inner.read().unwrap().clone()),
        }
    }
}

struct PressioCompressorInner {
    compressor: Mutex<PressioCompressorSendable>,
    compressor_id: String,
    early_config: BTreeMap<String, PressioOption>,
}

impl Clone for PressioCompressorInner {
    #[expect(clippy::unwrap_used)]
    fn clone(&self) -> Self {
        let mut pressio = libpressio::Pressio::new().unwrap();
        let compressor_guard = self.compressor.lock().unwrap();
        let compressor = compressor_guard.try_get().unwrap();

        let mut compressor_clone = pressio.get_compressor(self.compressor_id.as_str()).unwrap();
        compressor_clone
            .set_name(compressor.get_name().unwrap())
            .unwrap();
        compressor_clone
            .set_options(&compressor.get_options().unwrap())
            .unwrap();

        std::mem::drop(compressor_guard);

        let compressor_clone = match compressor_clone.try_into_sendable() {
            Ok(compressor) => PressioCompressorSendable::Sendable(compressor),
            Err((compressor, _err)) => PressioCompressorSendable::Fragile(Fragile::new(compressor)),
        };

        Self {
            compressor: Mutex::new(compressor_clone),
            compressor_id: self.compressor_id.clone(),
            early_config: self.early_config.clone(),
        }
    }
}

enum PressioCompressorSendable {
    Sendable(libpressio::PressioSendableCompressor),
    Fragile(Fragile<libpressio::PressioCompressor>),
}

impl PressioCompressorSendable {
    fn try_get(&self) -> Result<&libpressio::PressioCompressor, PressioCodecError> {
        match self {
            Self::Sendable(compressor) => Ok(compressor),
            Self::Fragile(compressor) => compressor
                .try_get()
                .map_err(|_| PressioCodecError::PressioNonThreadsafeSend),
        }
    }

    fn try_get_mut(&mut self) -> Result<&mut libpressio::PressioCompressor, PressioCodecError> {
        match self {
            Self::Sendable(compressor) => Ok(compressor),
            Self::Fragile(compressor) => compressor
                .try_get_mut()
                .map_err(|_| PressioCodecError::PressioNonThreadsafeSend),
        }
    }
}

impl Serialize for PressioCompressor {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let inner = self.inner.read().map_err(serde::ser::Error::custom)?;
        let compressor_guard = inner.compressor.lock().map_err(serde::ser::Error::custom)?;
        let compressor = compressor_guard
            .try_get()
            .map_err(serde::ser::Error::custom)?;
        let options = compressor
            .get_options()
            .map_err(serde::ser::Error::custom)?;
        let metric_results = compressor
            .get_metric_results()
            .map_err(serde::ser::Error::custom)?;
        let name = compressor.get_name().map_err(serde::ser::Error::custom)?;

        let result = PressioCompressorBorrowedFormat {
            compressor_id: inner.compressor_id.as_str(),
            early_config: &inner.early_config,
            compressor_config: &convert_from_pressio_options(options.iter())
                .map_err(serde::ser::Error::custom)?,
            metric_results: &convert_from_pressio_options(metric_results.iter())
                .map_err(serde::ser::Error::custom)?,
            name: match name {
                "" => Option::None,
                name => Some(name),
            },
        }
        .serialize(serializer);
        std::mem::drop(compressor_guard);
        std::mem::drop(inner);
        result
    }
}

fn convert_from_pressio_options(
    options: impl Iterator<Item = (Option<String>, Option<libpressio::PressioOption>)>,
) -> Result<BTreeMap<String, PressioOption>, Cow<'static, str>> {
    let mut config = BTreeMap::new();

    for (name, option) in options {
        // skip invalid option names and values
        let (Some(name), Some(option)) = (name, option) else {
            continue;
        };

        let value = match option {
            libpressio::PressioOption::bool(Some(x)) => PressioOption::Bool(x),
            libpressio::PressioOption::int8(Some(x)) => PressioOption::I8(x),
            libpressio::PressioOption::int16(Some(x)) => PressioOption::I16(x),
            libpressio::PressioOption::int32(Some(x)) => PressioOption::I32(x),
            libpressio::PressioOption::int64(Some(x)) => PressioOption::I64(x),
            libpressio::PressioOption::uint8(Some(x)) => PressioOption::U8(x),
            libpressio::PressioOption::uint16(Some(x)) => PressioOption::U16(x),
            libpressio::PressioOption::uint32(Some(x)) => PressioOption::U32(x),
            libpressio::PressioOption::uint64(Some(x)) => PressioOption::U64(x),
            libpressio::PressioOption::float32(Some(x)) => PressioOption::F32(x),
            libpressio::PressioOption::float64(Some(x)) => PressioOption::F64(x),
            libpressio::PressioOption::string(Some(x)) => PressioOption::String(x),
            libpressio::PressioOption::vec_string(Some(x)) => PressioOption::VecString(x),
            libpressio::PressioOption::dtype(Some(x)) => PressioOption::String(format!("{x}")),
            libpressio::PressioOption::thread_safety(Some(x)) => PressioOption::String(format!("{x}")),
            libpressio::PressioOption::data(Some(x)) => match x.clone_into_array() {
                Option::None => continue,
                Some(libpressio::PressioArray::Bool(x)) => PressioOption::DataBool(NdArray(x)),
                Some(libpressio::PressioArray::Byte(x) | libpressio::PressioArray::U8(x)) => PressioOption::DataU8(NdArray(x)),
                Some(libpressio::PressioArray::U16(x)) => PressioOption::DataU16(NdArray(x)),
                Some(libpressio::PressioArray::U32(x)) => PressioOption::DataU32(NdArray(x)),
                Some(libpressio::PressioArray::U64(x)) => PressioOption::DataU64(NdArray(x)),
                Some(libpressio::PressioArray::I8(x)) => PressioOption::DataI8(NdArray(x)),
                Some(libpressio::PressioArray::I16(x)) => PressioOption::DataI16(NdArray(x)),
                Some(libpressio::PressioArray::I32(x)) => PressioOption::DataI32(NdArray(x)),
                Some(libpressio::PressioArray::I64(x)) => PressioOption::DataI64(NdArray(x)),
                Some(libpressio::PressioArray::F32(x)) => PressioOption::DataF32(NdArray(x)),
                Some(libpressio::PressioArray::F64(x)) => PressioOption::DataF64(NdArray(x)),
            },
            libpressio::PressioOption::user_ptr(_)
            | libpressio::PressioOption::unset
            | _ /* non-exhaustive */ => continue,
        };

        let Some(nested_name) = name.strip_prefix('/') else {
            // global option
            if config.insert(name.clone(), value).is_some() {
                return Err(Cow::Owned(format!("duplicate global option: `{name}`")));
            }
            continue;
        };

        // hierarchical option
        let mut parts = nested_name.split(':').peekable();

        let Some(first) = parts.next() else {
            return Err(Cow::Owned(format!(
                "invalid hierarchical config name `{name}`"
            )));
        };
        let paths = first.split('/');

        if parts.peek().is_none() {
            return Err(Cow::Owned(format!(
                "invalid hierarchical config name `{name}`"
            )));
        }
        let option_name = parts.map(String::from).collect::<Vec<_>>().join(":");

        let mut it = &mut config;
        for path in paths {
            if let Entry::Vacant(entry) = it.entry(String::from(path)) {
                entry.insert(PressioOption::Nested(BTreeMap::new()));
            }

            let Some(PressioOption::Nested(entry)) = it.get_mut(path) else {
                return Err(Cow::Owned(format!(
                    "duplicate option nesting: `{path}` in `{name}`"
                )));
            };
            it = entry;
        }
        if it.insert(option_name.clone(), value).is_some() {
            return Err(Cow::Owned(format!(
                "duplicate nested option: `{option_name}` in `{name}`"
            )));
        }
    }

    Ok(config)
}

impl<'de> Deserialize<'de> for PressioCompressor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // TODO: better error handling
        let format = PressioCompressorOwnedFormat::deserialize(deserializer)?;
        std::mem::drop(format.metric_results);

        let mut pressio = libpressio::Pressio::new().map_err(serde::de::Error::custom)?;
        let _: Result<(), NumcodecsPressioCompressor> = pressio
            .register_compressor(
                "numcodecs.rs",
                NumcodecsPressioCompressor {
                    codec: Option::None,
                },
                "0.1.0.0",
                0,
                1,
                0,
                0,
            )
            .map_err(serde::de::Error::custom)?;
        let _: Result<(), NumcodecsPressioMetric> = pressio
            .register_metric(
                "numcodecs.rs-metric",
                NumcodecsPressioMetric {
                    codec: Option::None,
                    compression_result: Option::None,
                    decompression_result: Option::None,
                },
            )
            .map_err(serde::de::Error::custom)?;
        let mut compressor = pressio
            .get_compressor(format.compressor_id.as_str())
            .map_err(|err| {
                let supported_compressors = libpressio::supported_compressors().map_or_else(
                    |_| String::from("<unknown>"),
                    |x| {
                        x.iter()
                            .map(|x| format!("`{x}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    },
                );

                serde::de::Error::custom(format_args!(
                    "{err}, choose one of: {supported_compressors}"
                ))
            })?;

        if let Some(name) = &format.name {
            compressor
                .set_name(name)
                .map_err(serde::de::Error::custom)?;
        }

        let documentation = compressor
            .get_documentation()
            .map_err(serde::de::Error::custom)?;

        let early_options =
            convert_to_pressio_options(&format.early_config, Option::None, &documentation)
                .map_err(serde::de::Error::custom)?;
        compressor
            .set_options(&early_options)
            .map_err(serde::de::Error::custom)?;
        let options_template = compressor.get_options().map_err(serde::de::Error::custom)?;

        let options = convert_to_pressio_options(
            &format.compressor_config,
            Some(&options_template),
            &documentation,
        )
        .map_err(serde::de::Error::custom)?;
        compressor
            .set_options(&options)
            .map_err(serde::de::Error::custom)?;

        let compressor = match compressor.try_into_sendable() {
            Ok(compressor) => PressioCompressorSendable::Sendable(compressor),
            Err((compressor, _err)) => PressioCompressorSendable::Fragile(Fragile::new(compressor)),
        };

        Ok(Self {
            inner: RwLock::new(Arc::new(PressioCompressorInner {
                compressor: Mutex::new(compressor),
                compressor_id: format.compressor_id,
                early_config: format.early_config,
            })),
        })
    }
}

#[expect(clippy::too_many_lines)]
fn convert_to_pressio_options(
    config: &BTreeMap<String, PressioOption>,
    template: Option<&libpressio::PressioOptions>,
    documentation: &libpressio::PressioOptions,
) -> Result<libpressio::PressioOptions, libpressio::PressioError> {
    let mut options = libpressio::PressioOptions::new()?;

    let mut entries = vec![(vec![], config)];

    while let Some((path, entry)) = entries.pop() {
        for (key, value) in entry {
            let option = match value {
                PressioOption::None(None) => Option::None,
                PressioOption::Bool(x) => Some(libpressio::PressioOption::bool(Some(*x))),
                PressioOption::U8(x) => Some(libpressio::PressioOption::uint8(Some(*x))),
                PressioOption::I8(x) => Some(libpressio::PressioOption::int8(Some(*x))),
                PressioOption::U16(x) => Some(libpressio::PressioOption::uint16(Some(*x))),
                PressioOption::I16(x) => Some(libpressio::PressioOption::int16(Some(*x))),
                PressioOption::U32(x) => Some(libpressio::PressioOption::uint32(Some(*x))),
                PressioOption::I32(x) => Some(libpressio::PressioOption::int32(Some(*x))),
                PressioOption::U64(x) => Some(libpressio::PressioOption::uint64(Some(*x))),
                PressioOption::I64(x) => Some(libpressio::PressioOption::int64(Some(*x))),
                PressioOption::F32(x) => Some(libpressio::PressioOption::float32(Some(*x))),
                PressioOption::F64(x) => Some(libpressio::PressioOption::float64(Some(*x))),
                PressioOption::String(x) => {
                    Some(libpressio::PressioOption::string(Some(x.clone())))
                }
                PressioOption::VecString(x) => {
                    Some(libpressio::PressioOption::vec_string(Some(x.clone())))
                }
                PressioOption::DataBool(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataU8(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataU16(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataU32(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataU64(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataI8(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataI16(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataI32(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataI64(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataF32(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::DataF64(NdArray(x)) => Some(libpressio::PressioOption::data(Some(
                    libpressio::PressioData::new_copied(x),
                ))),
                PressioOption::Nested(entry) => {
                    let mut nested_path = path.clone();
                    nested_path.push(key.clone());
                    entries.push((nested_path, entry));
                    continue;
                }
            };

            let name = if path.is_empty() {
                key.clone()
            } else {
                format!("/{path}:{key}", path = path.join("/"))
            };

            if let Some(template) = template {
                let Some(option_template) = template.get(&name)? else {
                    let supported_options = template
                        .iter()
                        .filter_map(|(key, _value)| key)
                        .map(|x| format!("`{x}`"))
                        .collect::<Vec<_>>()
                        .join(", ");

                    return Err(libpressio::PressioError {
                        error_code: libpressio::PressioErrorCode::ONE,
                        message: Cow::Owned(format!(
                            "unknown compressor configuration option: `{name}`, use one of {supported_options}"
                        )),
                    });
                };

                options.set(&name, option_template.copy_type_only())?;

                if let Some(option) = option {
                    options
                        .set_with_cast(&name, option, libpressio::PressioConversionSafety::Special)
                        .map_err(|err| {
                            let docs = match documentation.get(&name) {
                                Ok(Some(libpressio::PressioOption::string(Some(docs)))) => {
                                    Some(docs)
                                }
                                _ => Option::None,
                            };

                            if let Some(docs) = docs {
                                libpressio::PressioError {
                                    error_code: err.error_code,
                                    message: Cow::Owned(format!("{err} ({docs})")),
                                }
                            } else {
                                err
                            }
                        })?;
                }
            } else if let Some(option) = option {
                options.set(name, option)?;
            }
        }
    }

    Ok(options)
}

impl JsonSchema for PressioCompressor {
    fn schema_name() -> Cow<'static, str> {
        PressioCompressorOwnedFormat::schema_name()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        PressioCompressorOwnedFormat::json_schema(generator)
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(rename = "PressioCompressor")]
#[serde(deny_unknown_fields)]
struct PressioCompressorOwnedFormat {
    /// The id of the compressor
    compressor_id: String,
    /// Configuration for the structure of the compressor
    #[serde(default)]
    early_config: BTreeMap<String, PressioOption>,
    /// Configuration for the compressor
    #[serde(default)]
    compressor_config: BTreeMap<String, PressioOption>,
    /// Results of the compressor metrics (output-only)
    #[serde(default)]
    metric_results: BTreeMap<String, PressioOption>,
    /// Optional name for the compressor when used in hierarchical mode
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename = "PressioCompressor")]
#[serde(deny_unknown_fields)]
struct PressioCompressorBorrowedFormat<'a> {
    /// The id of the compressor
    compressor_id: &'a str,
    /// Configuration for the structure of the compressor
    early_config: &'a BTreeMap<String, PressioOption>,
    /// Configuration for the compressor
    compressor_config: &'a BTreeMap<String, PressioOption>,
    /// Results of the compressor metrics (output-only)
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    metric_results: &'a BTreeMap<String, PressioOption>,
    /// Optional name for the compressor when used in hierarchical mode
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
}

#[expect(missing_docs)]
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
/// Pressio option value
pub enum PressioOption {
    None(None),
    Bool(bool),
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    String(String),
    VecString(Vec<String>),
    DataBool(NdArray<bool>),
    DataU8(NdArray<u8>),
    DataU16(NdArray<u16>),
    DataU32(NdArray<u32>),
    DataU64(NdArray<u64>),
    DataI8(NdArray<i8>),
    DataI16(NdArray<i16>),
    DataI32(NdArray<i32>),
    DataI64(NdArray<i64>),
    DataF32(NdArray<f32>),
    DataF64(NdArray<f64>),
    Nested(BTreeMap<String, Self>),
}

#[derive(Clone)]
/// Pressio n-dimensional data array
pub struct NdArray<T>(Array<T, IxDyn>);

impl<T: std::fmt::Debug> std::fmt::Debug for NdArray<T> {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.0.fmt(fmt)
    }
}

impl<T: Serialize> Serialize for NdArray<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde_ndim::serialize(&self.0, serializer)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for NdArray<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        serde_ndim::deserialize(deserializer).map(Self)
    }
}

impl<T: JsonSchema> JsonSchema for NdArray<T> {
    fn inline_schema() -> bool {
        false
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Owned(format!("{}NdArray", std::any::type_name::<T>()))
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Owned(format!(
            "{}::NdArray<{}>",
            module_path!(),
            std::any::type_name::<T>()
        ))
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let item = generator.subschema_for::<T>();
        let nested = generator.subschema_for::<Self>();

        json_schema!({
            "anyOf": [
                {
                    "type": "array",
                    "items": item,
                },
                {
                    "type": "array",
                    "items": nested,
                }
            ]
        })
    }
}

#[derive(Copy, Clone, Debug)]
/// Equivalent of `Option<!>::None`
pub struct None;

impl Serialize for None {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_none()
    }
}

impl<'de> Deserialize<'de> for None {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[allow(clippy::empty_enums)]
        enum Never {}

        impl<'de> Deserialize<'de> for Never {
            fn deserialize<D: Deserializer<'de>>(_deserializer: D) -> Result<Self, D::Error> {
                Err(serde::de::Error::custom("never"))
            }
        }

        match Option::<Never>::deserialize(deserializer) {
            Ok(Option::Some(x)) => match x {},
            Ok(Option::None) => Ok(Self),
            Err(err) => Err(err),
        }
    }
}

impl JsonSchema for None {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("null")
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "null"
        })
    }
}

impl Codec for PressioCodec {
    type Error = PressioCodecError;

    fn encode(&self, data: AnyCowArray) -> Result<AnyArray, Self::Error> {
        fn encode_typed<T: libpressio::PressioElement>(
            compressor: &mut libpressio::PressioCompressor,
            data: CowArray<T, IxDyn>,
        ) -> Result<AnyArray, PressioCodecError> {
            let compressed_data = libpressio::PressioData::new_with_shared(data, |data| {
                let compressed_data =
                    libpressio::PressioData::new_empty(libpressio::PressioDtype::Byte, []);

                compressor.compress(data, compressed_data).map_err(|err| {
                    PressioCodecError::PressioEncodeFailed {
                        source: PressioCodingError(err),
                    }
                })
            })?;

            let Some(compressed_data) = compressed_data.clone_into_array() else {
                if compressed_data.has_data() {
                    return Err(PressioCodecError::EncodeToUnknownDtype);
                }

                return Err(PressioCodecError::EncodeToArrayWithoutData);
            };

            match compressed_data {
                libpressio::PressioArray::Bool(_) => Err(PressioCodecError::EncodeToBoolArray),
                libpressio::PressioArray::U8(a) | libpressio::PressioArray::Byte(a) => {
                    Ok(AnyArray::U8(a))
                }
                libpressio::PressioArray::U16(a) => Ok(AnyArray::U16(a)),
                libpressio::PressioArray::U32(a) => Ok(AnyArray::U32(a)),
                libpressio::PressioArray::U64(a) => Ok(AnyArray::U64(a)),
                libpressio::PressioArray::I8(a) => Ok(AnyArray::I8(a)),
                libpressio::PressioArray::I16(a) => Ok(AnyArray::I16(a)),
                libpressio::PressioArray::I32(a) => Ok(AnyArray::I32(a)),
                libpressio::PressioArray::I64(a) => Ok(AnyArray::I64(a)),
                libpressio::PressioArray::F32(a) => Ok(AnyArray::F32(a)),
                libpressio::PressioArray::F64(a) => Ok(AnyArray::F64(a)),
            }
        }

        let Ok(mut inner) = self.compressor.inner.write() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };

        let Ok(compressor) = Arc::make_mut(&mut inner).compressor.get_mut() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };
        let compressor = compressor.try_get_mut()?;

        match data {
            AnyCowArray::U8(data) => encode_typed(compressor, data),
            AnyCowArray::U16(data) => encode_typed(compressor, data),
            AnyCowArray::U32(data) => encode_typed(compressor, data),
            AnyCowArray::U64(data) => encode_typed(compressor, data),
            AnyCowArray::I8(data) => encode_typed(compressor, data),
            AnyCowArray::I16(data) => encode_typed(compressor, data),
            AnyCowArray::I32(data) => encode_typed(compressor, data),
            AnyCowArray::I64(data) => encode_typed(compressor, data),
            AnyCowArray::F32(data) => encode_typed(compressor, data),
            AnyCowArray::F64(data) => encode_typed(compressor, data),
            data => Err(PressioCodecError::UnsupportedDtype(data.dtype())),
        }
    }

    fn decode(&self, encoded: AnyCowArray) -> Result<AnyArray, Self::Error> {
        fn decode_typed<T: libpressio::PressioElement>(
            compressor: &mut libpressio::PressioCompressor,
            encoded: CowArray<T, IxDyn>,
        ) -> Result<AnyArray, PressioCodecError> {
            let decompressed_data = libpressio::PressioData::new_with_shared(encoded, |encoded| {
                let decompressed_data =
                    libpressio::PressioData::new_empty(libpressio::PressioDtype::Byte, []);

                compressor
                    .decompress(encoded, decompressed_data)
                    .map_err(|err| PressioCodecError::PressioDecodeFailed {
                        source: PressioCodingError(err),
                    })
            })?;

            let Some(decompressed_data) = decompressed_data.clone_into_array() else {
                if decompressed_data.has_data() {
                    return Err(PressioCodecError::DecodeToUnknownDtype);
                }

                return Err(PressioCodecError::DecodeToArrayWithoutData);
            };

            match decompressed_data {
                libpressio::PressioArray::Bool(_) => Err(PressioCodecError::DecodeToBoolArray),
                libpressio::PressioArray::U8(a) | libpressio::PressioArray::Byte(a) => {
                    Ok(AnyArray::U8(a))
                }
                libpressio::PressioArray::U16(a) => Ok(AnyArray::U16(a)),
                libpressio::PressioArray::U32(a) => Ok(AnyArray::U32(a)),
                libpressio::PressioArray::U64(a) => Ok(AnyArray::U64(a)),
                libpressio::PressioArray::I8(a) => Ok(AnyArray::I8(a)),
                libpressio::PressioArray::I16(a) => Ok(AnyArray::I16(a)),
                libpressio::PressioArray::I32(a) => Ok(AnyArray::I32(a)),
                libpressio::PressioArray::I64(a) => Ok(AnyArray::I64(a)),
                libpressio::PressioArray::F32(a) => Ok(AnyArray::F32(a)),
                libpressio::PressioArray::F64(a) => Ok(AnyArray::F64(a)),
            }
        }

        let Ok(mut inner) = self.compressor.inner.write() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };

        let Ok(compressor) = Arc::make_mut(&mut inner).compressor.get_mut() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };
        let compressor = compressor.try_get_mut()?;

        match encoded {
            AnyCowArray::U8(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::U16(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::U32(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::U64(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::I8(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::I16(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::I32(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::I64(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::F32(encoded) => decode_typed(compressor, encoded),
            AnyCowArray::F64(encoded) => decode_typed(compressor, encoded),
            encoded => Err(PressioCodecError::UnsupportedDtype(encoded.dtype())),
        }
    }

    #[expect(clippy::too_many_lines)] // FIXME
    fn decode_into(
        &self,
        encoded: AnyArrayView,
        decoded: AnyArrayViewMut,
    ) -> Result<(), Self::Error> {
        fn decompress_typed<T: libpressio::PressioElement>(
            compressor: &mut libpressio::PressioCompressor,
            encoded: ArrayView<T, IxDyn>,
            decoded_dtype: libpressio::PressioDtype,
            decoded_shape: &[usize],
        ) -> Result<libpressio::PressioData, PressioCodecError> {
            libpressio::PressioData::new_with_shared(encoded, |encoded| {
                let decompressed_data =
                    libpressio::PressioData::new_empty(decoded_dtype, decoded_shape);

                compressor
                    .decompress(encoded, decompressed_data)
                    .map_err(|err| PressioCodecError::PressioDecodeFailed {
                        source: PressioCodingError(err),
                    })
            })
        }

        fn decode_into_typed<T: libpressio::PressioElement>(
            decompressed_data: &libpressio::PressioData,
            mut decoded: ArrayViewMut<T, IxDyn>,
        ) -> Result<(), PressioCodecError> {
            if !decompressed_data.has_data() {
                return Err(PressioCodecError::DecodeToArrayWithoutData);
            }

            let dtype = match <T as libpressio::PressioElement>::DTYPE {
                libpressio::PressioDtype::Bool => {
                    return Err(PressioCodecError::DecodeToBoolArray);
                }
                libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8 => AnyArrayDType::U8,
                libpressio::PressioDtype::U16 => AnyArrayDType::U16,
                libpressio::PressioDtype::U32 => AnyArrayDType::U32,
                libpressio::PressioDtype::U64 => AnyArrayDType::U64,
                libpressio::PressioDtype::I8 => AnyArrayDType::I8,
                libpressio::PressioDtype::I16 => AnyArrayDType::I16,
                libpressio::PressioDtype::I32 => AnyArrayDType::I32,
                libpressio::PressioDtype::I64 => AnyArrayDType::I64,
                libpressio::PressioDtype::F32 => AnyArrayDType::F32,
                libpressio::PressioDtype::F64 => AnyArrayDType::F64,
            };
            let decompressed_dtype = match decompressed_data.dtype() {
                Option::None => return Err(PressioCodecError::DecodeToUnknownDtype),
                Some(libpressio::PressioDtype::Bool) => {
                    return Err(PressioCodecError::DecodeToBoolArray);
                }
                Some(libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8) => {
                    AnyArrayDType::U8
                }
                Some(libpressio::PressioDtype::U16) => AnyArrayDType::U16,
                Some(libpressio::PressioDtype::U32) => AnyArrayDType::U32,
                Some(libpressio::PressioDtype::U64) => AnyArrayDType::U64,
                Some(libpressio::PressioDtype::I8) => AnyArrayDType::I8,
                Some(libpressio::PressioDtype::I16) => AnyArrayDType::I16,
                Some(libpressio::PressioDtype::I32) => AnyArrayDType::I32,
                Some(libpressio::PressioDtype::I64) => AnyArrayDType::I64,
                Some(libpressio::PressioDtype::F32) => AnyArrayDType::F32,
                Some(libpressio::PressioDtype::F64) => AnyArrayDType::F64,
            };

            if dtype != decompressed_dtype {
                return Err(PressioCodecError::MismatchedDecodeIntoArray {
                    source: AnyArrayAssignError::DTypeMismatch {
                        src: decompressed_dtype,
                        dst: dtype,
                    },
                });
            }

            if decompressed_data
                .with_shared::<T, IxDyn, ()>(decoded.dim(), |decompressed| {
                    decoded.assign(&decompressed);
                })
                .is_none()
            {
                return Err(PressioCodecError::MismatchedDecodeIntoArray {
                    source: AnyArrayAssignError::ShapeMismatch {
                        src: decompressed_data.shape(),
                        dst: decoded.shape().to_vec(),
                    },
                });
            }

            Ok(())
        }

        let Ok(mut inner) = self.compressor.inner.write() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };

        let Ok(compressor) = Arc::make_mut(&mut inner).compressor.get_mut() else {
            return Err(PressioCodecError::PressioPoisonedLock);
        };
        let compressor = compressor.try_get_mut()?;

        let decoded_dtype = match decoded.dtype() {
            AnyArrayDType::U8 => libpressio::PressioDtype::U8,
            AnyArrayDType::U16 => libpressio::PressioDtype::U16,
            AnyArrayDType::U32 => libpressio::PressioDtype::U32,
            AnyArrayDType::U64 => libpressio::PressioDtype::U64,
            AnyArrayDType::I8 => libpressio::PressioDtype::I8,
            AnyArrayDType::I16 => libpressio::PressioDtype::I16,
            AnyArrayDType::I32 => libpressio::PressioDtype::I32,
            AnyArrayDType::I64 => libpressio::PressioDtype::I64,
            AnyArrayDType::F32 => libpressio::PressioDtype::F32,
            AnyArrayDType::F64 => libpressio::PressioDtype::F64,
            decoded_dtype => return Err(PressioCodecError::UnsupportedDtype(decoded_dtype)),
        };
        let decoded_shape = decoded.shape();

        let decompressed_data = match encoded {
            AnyArrayView::U8(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::U16(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::U32(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::U64(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::I8(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::I16(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::I32(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::I64(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::F32(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            AnyArrayView::F64(encoded) => {
                decompress_typed(compressor, encoded, decoded_dtype, decoded_shape)
            }
            encoded => return Err(PressioCodecError::UnsupportedDtype(encoded.dtype())),
        }?;

        match decoded {
            AnyArrayViewMut::U8(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::U16(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::U32(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::U64(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::I8(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::I16(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::I32(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::I64(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::F32(decoded) => decode_into_typed(&decompressed_data, decoded),
            AnyArrayViewMut::F64(decoded) => decode_into_typed(&decompressed_data, decoded),
            decoded => Err(PressioCodecError::UnsupportedDtype(decoded.dtype())),
        }
    }
}

impl StaticCodec for PressioCodec {
    const CODEC_ID: &'static str = "pressio.rs";

    type Config<'de> = Self;

    fn from_config(config: Self::Config<'_>) -> Self {
        config
    }

    fn get_config(&self) -> StaticCodecConfig<'_, Self> {
        StaticCodecConfig::from(self)
    }
}

#[derive(Debug, Error)]
/// Errors that may occur when applying the [`PressioCodec`].
pub enum PressioCodecError {
    /// [`PressioCodec`] does not support the dtype
    #[error("Pressio does not support the dtype {0}")]
    UnsupportedDtype(AnyArrayDType),
    /// [`PressioCodec`] lock was poisoned
    #[error("Pressio lock was poisoned")]
    PressioPoisonedLock,
    /// [`PressioCodec`] was used on a different thread with a non-threadsafe compressor
    #[error("Pressio was used on a different thread with a non-threadsafe compressor")]
    PressioNonThreadsafeSend,
    /// [`PressioCodec`] failed to encode the data
    #[error("Pressio failed to encode the data")]
    PressioEncodeFailed {
        /// Opaque source error
        source: PressioCodingError,
    },
    /// [`PressioCodec`] encoded to an unknown unsupported dtype
    #[error("Pressio encoded to an unknown unsupported dtype")]
    EncodeToUnknownDtype,
    /// [`PressioCodec`] encoded to an array without data
    #[error("Pressio encoded to an array without data")]
    EncodeToArrayWithoutData,
    /// [`PressioCodec`] encoded to a bool array, which is unsupported
    #[error("Pressio encoded to a bool array, which is unsupported")]
    EncodeToBoolArray,
    /// [`PressioCodec`] failed to decode the data
    #[error("Pressio failed to decode the data")]
    PressioDecodeFailed {
        /// Opaque source error
        source: PressioCodingError,
    },
    /// [`PressioCodec`] decoded to an unknown unsupported dtype
    #[error("Pressio decoded to an unknown unsupported dtype")]
    DecodeToUnknownDtype,
    /// [`PressioCodec`] decoded to an array without data
    #[error("Pressio decoded to an array without data")]
    DecodeToArrayWithoutData,
    /// [`PressioCodec`] decoded to a bool array, which is unsupported
    #[error("Pressio decoded to a bool array, which is unsupported")]
    DecodeToBoolArray,
    /// [`PressioCodec`] cannot decode into the provided array
    #[error("Pressio cannot decode into the provided array")]
    MismatchedDecodeIntoArray {
        /// The source of the error
        #[from]
        source: AnyArrayAssignError,
    },
}

#[derive(Debug, Error)]
#[error(transparent)]
/// Opaque error for when encoding or decoding with libpressio fails
pub struct PressioCodingError(libpressio::PressioError);

#[derive(Clone)]
struct NumcodecsPressioCompressor {
    codec: Option<ErasedDynCodec>,
}

#[expect(clippy::expect_used)]
impl libpressio::PressioRsCompressor for NumcodecsPressioCompressor {
    fn get_configuration(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let mut options = libpressio::PressioOptions::new()?;
            options.set(
                "pressio:thread_safe",
                libpressio::PressioOption::thread_safety(Some(
                    libpressio::PressioThreadSafety::Multiple,
                )),
            )?;
            options.set(
                "pressio:stability",
                libpressio::PressioOption::string(Some(String::from("experimental"))),
            )?;
            Ok(options)
        })()
        .expect("get_configuration should not fail")
    }

    fn get_documentation(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let mut options = libpressio::PressioOptions::new()?;
            options.set(
                "pressio:description",
                libpressio::PressioOption::string(Some(String::from(
                    "A numcodecs codec exposed through numcodecs-rs",
                ))),
            )?;
            options.set(
                "numcodecs.rs:id",
                libpressio::PressioOption::string(Some(String::from("numcodecs codec id"))),
            )?;
            Ok(options)
        })()
        .expect("get_documentation should not fail")
    }

    fn get_options(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let options = if let Some(codec) = &self.codec {
                let mut config_bytes = Vec::new();
                match codec.get_config(&mut serde_json::Serializer::new(&mut config_bytes)) {
                    Ok(()) => (),
                    Err(err) => {
                        return Err(libpressio::PressioError {
                            error_code: libpressio::PressioErrorCode::ONE,
                            message: Cow::Owned(format!("{err}")),
                        });
                    }
                }
                let Ok(config) = String::from_utf8(config_bytes) else {
                    return Err(libpressio::PressioError {
                        error_code: libpressio::PressioErrorCode::TWO,
                        message: Cow::Borrowed("invalid UTF-8 in JSON config"),
                    });
                };

                let options: BTreeMap<String, PressioOption> =
                    match BTreeMap::deserialize(&mut serde_json::Deserializer::from_str(&config)) {
                        Ok(options) => options,
                        Err(err) => {
                            return Err(libpressio::PressioError {
                                error_code: libpressio::PressioErrorCode::ONE,
                                message: Cow::Owned(format!("{err}")),
                            });
                        }
                    };
                let options = options
                    .into_iter()
                    .map(|(key, value)| (format!("numcodecs.rs:{key}"), value))
                    .collect();

                let documentation = libpressio::PressioOptions::new()?;
                convert_to_pressio_options(&options, Option::None, &documentation)?
            } else {
                let mut options = libpressio::PressioOptions::new()?;
                options.set(
                    "numcodecs.rs:id",
                    libpressio::PressioOption::string(Option::None),
                )?;
                options
            };
            Ok(options)
        })()
        .expect("get_options should not fail")
    }

    fn check_options(
        &self,
        _options: &libpressio::PressioOptions,
    ) -> Result<(), libpressio::PressioError> {
        Ok(())
    }

    fn set_options(
        &mut self,
        options: &libpressio::PressioOptions,
    ) -> Result<(), libpressio::PressioError> {
        let options = convert_from_pressio_options(options.iter()).map_err(|err| {
            libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: err,
            }
        })?;

        let mut options = options
            .into_iter()
            .filter_map(|(key, value)| {
                key.strip_prefix("numcodecs.rs:")
                    .map(|key| (String::from(key), value))
            })
            .collect::<BTreeMap<String, PressioOption>>();

        let new_codec_id = match options.get("id") {
            Some(PressioOption::String(codec_id)) => Some(codec_id.as_str()),
            Some(_) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("numcodecs.rs:id must be a string"),
                });
            }
            Option::None => Option::None,
        };

        let old_config = if let Some(codec) = &self.codec {
            let codec_ty = codec.ty();
            let codec_id = codec_ty.codec_id();

            if match new_codec_id {
                Some(new_codec_id) if new_codec_id == codec_id => true,
                Some(_) => false,
                Option::None => true,
            } {
                let mut config_bytes = Vec::new();
                match codec.get_config(&mut serde_json::Serializer::new(&mut config_bytes)) {
                    Ok(()) => (),
                    Err(err) => {
                        return Err(libpressio::PressioError {
                            error_code: libpressio::PressioErrorCode::ONE,
                            message: Cow::Owned(format!("{err}")),
                        });
                    }
                }
                let Ok(config) = String::from_utf8(config_bytes) else {
                    return Err(libpressio::PressioError {
                        error_code: libpressio::PressioErrorCode::TWO,
                        message: Cow::Borrowed("invalid UTF-8 in JSON config"),
                    });
                };

                let options: BTreeMap<String, PressioOption> =
                    match BTreeMap::deserialize(&mut serde_json::Deserializer::from_str(&config)) {
                        Ok(options) => options,
                        Err(err) => {
                            return Err(libpressio::PressioError {
                                error_code: libpressio::PressioErrorCode::ONE,
                                message: Cow::Owned(format!("{err}")),
                            });
                        }
                    };
                Some(options)
            } else {
                Option::None
            }
        } else if new_codec_id.is_some() {
            Option::None
        } else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("missing numcodecs.rs:id"),
            });
        };

        // simple top-level merge of options
        let options = match old_config {
            Some(mut old_config) => {
                old_config.append(&mut options);
                old_config
            }
            Option::None => options,
        };

        let config = match serde_json::to_string(&options) {
            Ok(config) => config,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        let codec = match numcodecs_registry::GlobalRegistry
            .get_codec(&mut serde_json::Deserializer::from_str(&config))
        {
            Ok(codec) => codec,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        self.codec = Some(codec);

        Ok(())
    }

    fn compress(
        &mut self,
        input_data: &libpressio::PressioData,
        compressed_data: Pin<&mut libpressio::PressioPinnedData>,
    ) -> Result<(), libpressio::PressioError> {
        let Some(codec) = &self.codec else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("uninitialized numcodecs codec"),
            });
        };

        let input_shape = input_data.shape();

        let encoded = match input_data.dtype() {
            Option::None => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported input data type"),
                });
            }
            Some(libpressio::PressioDtype::Bool) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported input bool array"),
                });
            }
            Some(libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U8(input_data))
                }),
            Some(libpressio::PressioDtype::U16) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U16(input_data))
                }),
            Some(libpressio::PressioDtype::U32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U32(input_data))
                }),
            Some(libpressio::PressioDtype::U64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U64(input_data))
                }),
            Some(libpressio::PressioDtype::I8) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I8(input_data))
                }),
            Some(libpressio::PressioDtype::I16) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I16(input_data))
                }),
            Some(libpressio::PressioDtype::I32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I32(input_data))
                }),
            Some(libpressio::PressioDtype::I64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I64(input_data))
                }),
            Some(libpressio::PressioDtype::F32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::F32(input_data))
                }),
            Some(libpressio::PressioDtype::F64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::F64(input_data))
                }),
        };

        let Some(encoded) = encoded else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("unexpected encoded data type or shape mismatch"),
            });
        };

        let encoded = match encoded {
            Ok(encoded) => encoded,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        let compressed = match encoded {
            AnyArray::U8(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::U16(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::U32(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::U64(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::I8(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::I16(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::I32(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::I64(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::F32(encoded) => libpressio::PressioData::new_copied(encoded),
            AnyArray::F64(encoded) => libpressio::PressioData::new_copied(encoded),
            encoded => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!(
                        "unsupported encoded data type {}",
                        encoded.dtype()
                    )),
                });
            }
        };

        compressed_data.overwrite(compressed);

        Ok(())
    }

    fn decompress(
        &mut self,
        compressed_data: &libpressio::PressioData,
        decompressed_data: Pin<&mut libpressio::PressioPinnedData>,
    ) -> Result<(), libpressio::PressioError> {
        let Some(codec) = &self.codec else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("uninitialized numcodecs codec"),
            });
        };

        let compressed_shape = compressed_data.shape();

        // TODO: take decompressed_data shape and dtype into account

        let decoded = match compressed_data.dtype() {
            Option::None => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported compressed data type"),
                });
            }
            Some(libpressio::PressioDtype::Bool) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported compressed bool array"),
                });
            }
            Some(libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::U8(compressed_data))
                }),
            Some(libpressio::PressioDtype::U16) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::U16(compressed_data))
                }),
            Some(libpressio::PressioDtype::U32) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::U32(compressed_data))
                }),
            Some(libpressio::PressioDtype::U64) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::U64(compressed_data))
                }),
            Some(libpressio::PressioDtype::I8) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::I8(compressed_data))
                }),
            Some(libpressio::PressioDtype::I16) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::I16(compressed_data))
                }),
            Some(libpressio::PressioDtype::I32) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::I32(compressed_data))
                }),
            Some(libpressio::PressioDtype::I64) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::I64(compressed_data))
                }),
            Some(libpressio::PressioDtype::F32) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::F32(compressed_data))
                }),
            Some(libpressio::PressioDtype::F64) => compressed_data
                .with_shared(Dim(compressed_shape), |compressed_data| {
                    codec.decode(AnyCowArray::F64(compressed_data))
                }),
        };

        let Some(decoded) = decoded else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("unexpected decoded data type or shape mismatch"),
            });
        };

        let decoded = match decoded {
            Ok(decoded) => decoded,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        let decompressed = match decoded {
            AnyArray::U8(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::U16(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::U32(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::U64(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::I8(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::I16(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::I32(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::I64(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::F32(decoded) => libpressio::PressioData::new_copied(decoded),
            AnyArray::F64(decoded) => libpressio::PressioData::new_copied(decoded),
            decoded => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!(
                        "unsupported decoded data type {}",
                        decoded.dtype()
                    )),
                });
            }
        };

        decompressed_data.overwrite(decompressed);

        Ok(())
    }

    fn compress_many(
        &mut self,
        input_data: &[libpressio::PressioData],
        compressed_data: Pin<&mut [libpressio::PressioPinnedData]>,
    ) -> Result<(), libpressio::PressioError> {
        if input_data.len() != compressed_data.len() {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("mismatched number of compress_many inputs and outputs"),
            });
        }

        // FIXME: https://github.com/rust-lang/libs-team/issues/607
        #[expect(unsafe_code)]
        let compressed_data_unsafe = unsafe { compressed_data.get_unchecked_mut() };

        for (i, input_data) in input_data.iter().enumerate() {
            // FIXME: https://github.com/rust-lang/libs-team/issues/607
            #[expect(unsafe_code)]
            let compressed_data =
                unsafe { Pin::new_unchecked(compressed_data_unsafe.get_unchecked_mut(i)) };
            self.compress(input_data, compressed_data)?;
        }

        Ok(())
    }

    fn decompress_many(
        &mut self,
        compressed_data: &[libpressio::PressioData],
        decompressed_data: Pin<&mut [libpressio::PressioPinnedData]>,
    ) -> Result<(), libpressio::PressioError> {
        if compressed_data.len() != decompressed_data.len() {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("mismatched number of decompress_many inputs and outputs"),
            });
        }

        // FIXME: https://github.com/rust-lang/libs-team/issues/607
        #[expect(unsafe_code)]
        let decompressed_data_unsafe = unsafe { decompressed_data.get_unchecked_mut() };

        for (i, compressed_data) in compressed_data.iter().enumerate() {
            // FIXME: https://github.com/rust-lang/libs-team/issues/607
            #[expect(unsafe_code)]
            let decompressed_data =
                unsafe { Pin::new_unchecked(decompressed_data_unsafe.get_unchecked_mut(i)) };
            self.decompress(compressed_data, decompressed_data)?;
        }

        Ok(())
    }

    fn get_metrics_results(&self) -> libpressio::PressioOptions {
        libpressio::PressioOptions::new().expect("get_metrics_results should not fail")
    }
}

#[derive(Clone)]
struct NumcodecsPressioMetric {
    codec: Option<ErasedDynCodec>,
    compression_result: Option<f64>,
    decompression_result: Option<f64>,
}

#[expect(clippy::expect_used)]
impl libpressio::PressioRsMetric for NumcodecsPressioMetric {
    fn get_configuration(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let mut options = libpressio::PressioOptions::new()?;
            options.set(
                "pressio:thread_safe",
                libpressio::PressioOption::thread_safety(Some(
                    libpressio::PressioThreadSafety::Multiple,
                )),
            )?;
            options.set(
                "pressio:stability",
                libpressio::PressioOption::string(Some(String::from("experimental"))),
            )?;
            options.set(
                "predictors:requires_decompress",
                libpressio::PressioOption::vec_string(Some(vec![String::from(
                    "numcodecs.rs-metric:decompression",
                )])),
            )?;
            options.set(
                "predictors:invalidate",
                libpressio::PressioOption::vec_string(Some(vec![
                    String::from("predictors:runtime"),
                    String::from("predictors:error_dependent"),
                    String::from("predictors:error_agnostic"),
                    String::from("predictors:nondeterministc"),
                ])),
            )?;
            Ok(options)
        })()
        .expect("get_configuration should not fail")
    }

    fn get_documentation(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let mut options = libpressio::PressioOptions::new()?;
            options.set(
                "pressio:description",
                libpressio::PressioOption::string(Some(String::from(
                    "A metric computed from a numcodecs codec exposed through numcodecs-rs",
                ))),
            )?;
            options.set(
                "numcodecs.rs-metric:id",
                libpressio::PressioOption::string(Some(String::from("numcodecs metric codec id"))),
            )?;
            options.set(
                "numcodecs.rs-metric:compression",
                libpressio::PressioOption::string(Some(String::from("compression metric result"))),
            )?;
            options.set(
                "numcodecs.rs-metric:decompression",
                libpressio::PressioOption::string(Some(String::from(
                    "decompression metric result",
                ))),
            )?;
            Ok(options)
        })()
        .expect("get_documentation should not fail")
    }

    fn get_options(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let options = if let Some(codec) = &self.codec {
                let mut config_bytes = Vec::new();
                match codec.get_config(&mut serde_json::Serializer::new(&mut config_bytes)) {
                    Ok(()) => (),
                    Err(err) => {
                        return Err(libpressio::PressioError {
                            error_code: libpressio::PressioErrorCode::ONE,
                            message: Cow::Owned(format!("{err}")),
                        });
                    }
                }
                let Ok(config) = String::from_utf8(config_bytes) else {
                    return Err(libpressio::PressioError {
                        error_code: libpressio::PressioErrorCode::TWO,
                        message: Cow::Borrowed("invalid UTF-8 in JSON config"),
                    });
                };

                let options: BTreeMap<String, PressioOption> =
                    match BTreeMap::deserialize(&mut serde_json::Deserializer::from_str(&config)) {
                        Ok(options) => options,
                        Err(err) => {
                            return Err(libpressio::PressioError {
                                error_code: libpressio::PressioErrorCode::ONE,
                                message: Cow::Owned(format!("{err}")),
                            });
                        }
                    };
                let options = options
                    .into_iter()
                    .map(|(key, value)| (format!("numcodecs.rs-metric:{key}"), value))
                    .collect();

                let documentation = libpressio::PressioOptions::new()?;
                convert_to_pressio_options(&options, Option::None, &documentation)?
            } else {
                let mut options = libpressio::PressioOptions::new()?;
                options.set(
                    "numcodecs.rs-metric:id",
                    libpressio::PressioOption::string(Option::None),
                )?;
                options
            };
            Ok(options)
        })()
        .expect("get_options should not fail")
    }

    fn set_options(
        &mut self,
        options: &libpressio::PressioOptions,
    ) -> Result<(), libpressio::PressioError> {
        self.compression_result = Option::None;
        self.decompression_result = Option::None;

        let options = convert_from_pressio_options(options.iter()).map_err(|err| {
            libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: err,
            }
        })?;

        let mut options = options
            .into_iter()
            .filter_map(|(key, value)| {
                key.strip_prefix("numcodecs.rs-metric:")
                    .map(|key| (String::from(key), value))
            })
            .collect::<BTreeMap<String, PressioOption>>();

        let new_codec_id = match options.get("id") {
            Some(PressioOption::String(codec_id)) => Some(codec_id.as_str()),
            Some(_) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("numcodecs.rs-metric:id must be a string"),
                });
            }
            Option::None => Option::None,
        };

        let old_config = if let Some(codec) = &self.codec {
            let codec_ty = codec.ty();
            let codec_id = codec_ty.codec_id();

            if match new_codec_id {
                Some(new_codec_id) if new_codec_id == codec_id => true,
                Some(_) => false,
                Option::None => true,
            } {
                let mut config_bytes = Vec::new();
                match codec.get_config(&mut serde_json::Serializer::new(&mut config_bytes)) {
                    Ok(()) => (),
                    Err(err) => {
                        return Err(libpressio::PressioError {
                            error_code: libpressio::PressioErrorCode::ONE,
                            message: Cow::Owned(format!("{err}")),
                        });
                    }
                }
                let Ok(config) = String::from_utf8(config_bytes) else {
                    return Err(libpressio::PressioError {
                        error_code: libpressio::PressioErrorCode::TWO,
                        message: Cow::Borrowed("invalid UTF-8 in JSON config"),
                    });
                };

                let options: BTreeMap<String, PressioOption> =
                    match BTreeMap::deserialize(&mut serde_json::Deserializer::from_str(&config)) {
                        Ok(options) => options,
                        Err(err) => {
                            return Err(libpressio::PressioError {
                                error_code: libpressio::PressioErrorCode::ONE,
                                message: Cow::Owned(format!("{err}")),
                            });
                        }
                    };
                Some(options)
            } else {
                Option::None
            }
        } else if new_codec_id.is_some() {
            Option::None
        } else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("missing numcodecs.rs-metric:id"),
            });
        };

        // simple top-level merge of options
        let options = match old_config {
            Some(mut old_config) => {
                old_config.append(&mut options);
                old_config
            }
            Option::None => options,
        };

        let config = match serde_json::to_string(&options) {
            Ok(config) => config,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        let codec = match numcodecs_registry::GlobalRegistry
            .get_codec(&mut serde_json::Deserializer::from_str(&config))
        {
            Ok(codec) => codec,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        self.codec = Some(codec);

        Ok(())
    }

    fn end_compress(
        &mut self,
        input_data: &libpressio::PressioData,
        _compressed_data: &libpressio::PressioData,
        result: Result<(), libpressio::PressioErrorCode>,
    ) -> Result<(), libpressio::PressioError> {
        let Some(codec) = &self.codec else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("uninitialized numcodecs metric codec"),
            });
        };

        self.compression_result = Option::None;

        if result.is_err() {
            return Ok(());
        }

        let input_shape = input_data.shape();

        let encoded = match input_data.dtype() {
            Option::None => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported input data type"),
                });
            }
            Some(libpressio::PressioDtype::Bool) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported input bool array"),
                });
            }
            Some(libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U8(input_data))
                }),
            Some(libpressio::PressioDtype::U16) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U16(input_data))
                }),
            Some(libpressio::PressioDtype::U32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U32(input_data))
                }),
            Some(libpressio::PressioDtype::U64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::U64(input_data))
                }),
            Some(libpressio::PressioDtype::I8) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I8(input_data))
                }),
            Some(libpressio::PressioDtype::I16) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I16(input_data))
                }),
            Some(libpressio::PressioDtype::I32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I32(input_data))
                }),
            Some(libpressio::PressioDtype::I64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::I64(input_data))
                }),
            Some(libpressio::PressioDtype::F32) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::F32(input_data))
                }),
            Some(libpressio::PressioDtype::F64) => input_data
                .with_shared(Dim(input_shape), |input_data| {
                    codec.encode(AnyCowArray::F64(input_data))
                }),
        };

        let Some(encoded) = encoded else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("unexpected encoded data type or shape mismatch"),
            });
        };

        let encoded = match encoded {
            Ok(encoded) => encoded,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        if let AnyArray::F64(encoded) = encoded {
            if encoded.is_empty() {
                self.compression_result = Option::None;
                return Ok(());
            }

            if let Ok(encoded) = encoded.into_dimensionality::<Ix0>() {
                self.compression_result = Some(encoded.into_scalar());
                return Ok(());
            }
        }

        Err(libpressio::PressioError {
            error_code: libpressio::PressioErrorCode::ONE,
            message: Cow::Borrowed(
                "numcodecs.rs metric codec did not compress to a float64 scalar result or empty non-result",
            ),
        })
    }

    fn end_decompress(
        &mut self,
        _compressed_data: &libpressio::PressioData,
        decompressed_data: &libpressio::PressioData,
        result: Result<(), libpressio::PressioErrorCode>,
    ) -> Result<(), libpressio::PressioError> {
        let Some(codec) = &self.codec else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("uninitialized numcodecs metric codec"),
            });
        };

        self.decompression_result = Option::None;

        if result.is_err() {
            return Ok(());
        }

        let decompressed_shape = decompressed_data.shape();

        let decoded = match decompressed_data.dtype() {
            Option::None => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported decompressed data type"),
                });
            }
            Some(libpressio::PressioDtype::Bool) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Borrowed("unsupported decompressed bool array"),
                });
            }
            Some(libpressio::PressioDtype::Byte | libpressio::PressioDtype::U8) => {
                decompressed_data.with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::U8(decompressed_data))
                })
            }
            Some(libpressio::PressioDtype::U16) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::U16(decompressed_data))
                }),
            Some(libpressio::PressioDtype::U32) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::U32(decompressed_data))
                }),
            Some(libpressio::PressioDtype::U64) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::U64(decompressed_data))
                }),
            Some(libpressio::PressioDtype::I8) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::I8(decompressed_data))
                }),
            Some(libpressio::PressioDtype::I16) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::I16(decompressed_data))
                }),
            Some(libpressio::PressioDtype::I32) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::I32(decompressed_data))
                }),
            Some(libpressio::PressioDtype::I64) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::I64(decompressed_data))
                }),
            Some(libpressio::PressioDtype::F32) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::F32(decompressed_data))
                }),
            Some(libpressio::PressioDtype::F64) => decompressed_data
                .with_shared(Dim(decompressed_shape), |decompressed_data| {
                    codec.decode(AnyCowArray::F64(decompressed_data))
                }),
        };

        let Some(decoded) = decoded else {
            return Err(libpressio::PressioError {
                error_code: libpressio::PressioErrorCode::ONE,
                message: Cow::Borrowed("unexpected decoded data type or shape mismatch"),
            });
        };

        let decoded = match decoded {
            Ok(decoded) => decoded,
            Err(err) => {
                return Err(libpressio::PressioError {
                    error_code: libpressio::PressioErrorCode::ONE,
                    message: Cow::Owned(format!("{err}")),
                });
            }
        };

        if let AnyArray::F64(decoded) = decoded {
            if decoded.is_empty() {
                self.decompression_result = Option::None;
                return Ok(());
            }

            if let Ok(decoded) = decoded.into_dimensionality::<Ix0>() {
                self.decompression_result = Some(decoded.into_scalar());
                return Ok(());
            }
        }

        Err(libpressio::PressioError {
            error_code: libpressio::PressioErrorCode::ONE,
            message: Cow::Borrowed(
                "numcodecs.rs metric codec did not decompress to a float64 scalar result or empty non-result",
            ),
        })
    }

    fn end_compress_many(
        &mut self,
        input_data: &[libpressio::PressioData],
        compressed_data: &[libpressio::PressioData],
        result: Result<(), libpressio::PressioErrorCode>,
    ) -> Result<(), libpressio::PressioError> {
        if let ([input_data], [compressed_data]) = (input_data, compressed_data) {
            return self.end_compress(input_data, compressed_data, result);
        }

        Err(libpressio::PressioError {
            error_code: libpressio::PressioErrorCode::ONE,
            message: Cow::Owned(format!(
                "end_compress_many with {} inputs and {} outputs is unsupported",
                input_data.len(),
                compressed_data.len()
            )),
        })
    }

    fn end_decompress_many(
        &mut self,
        compressed_data: &[libpressio::PressioData],
        decompressed_data: &[libpressio::PressioData],
        result: Result<(), libpressio::PressioErrorCode>,
    ) -> Result<(), libpressio::PressioError> {
        if let ([compressed_data], [decompressed_data]) = (compressed_data, decompressed_data) {
            return self.end_decompress(compressed_data, decompressed_data, result);
        }

        Err(libpressio::PressioError {
            error_code: libpressio::PressioErrorCode::ONE,
            message: Cow::Owned(format!(
                "end_decompress_many with {} inputs and {} outputs is unsupported",
                compressed_data.len(),
                decompressed_data.len()
            )),
        })
    }

    fn get_metrics_results(&self) -> libpressio::PressioOptions {
        (|| -> Result<libpressio::PressioOptions, libpressio::PressioError> {
            let mut options = libpressio::PressioOptions::new()?;
            options.set(
                "numcodecs.rs-metric:compression",
                libpressio::PressioOption::float64(self.compression_result),
            )?;
            options.set(
                "numcodecs.rs-metric:decompression",
                libpressio::PressioOption::float64(self.decompression_result),
            )?;
            Ok(options)
        })()
        .expect("get_metrics_results should not fail")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    use ndarray::Array1;
    use serde_json::json;

    #[test]
    fn linear_quantizer_noop() {
        let pressio = PressioCodec::deserialize(json!({
            "compressor_id": "linear_quantizer",
            "early_config": {
                "pressio:metric": "composite",
            },
            "compressor_config": {
                "pressio:abs": 10.0,
                "pressio:metric": "composite",
                "composite:plugins": ["printer", "size", "time"],
            }
        }))
        .unwrap();

        let data = ndarray::linspace(0.0, 100.0, 50)
            .collect::<Array1<f64>>()
            .into_dyn();

        let encoded = pressio
            .encode(AnyCowArray::F64(CowArray::from(&data)))
            .unwrap();

        let decoded = pressio.decode(encoded.cow());
        assert!(matches!(
            decoded,
            Err(PressioCodecError::DecodeToArrayWithoutData)
        ));

        let mut decoded = ndarray::Array::zeros(data.dim());
        pressio
            .decode_into(encoded.view(), AnyArrayViewMut::F64(decoded.view_mut()))
            .unwrap();

        for (i, o) in data.iter().zip(decoded.iter()) {
            assert!(((*i) - (*o)).abs() <= 10.0);
        }

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(config.contains("\"size:compressed_size\":400"));
    }

    #[test]
    fn linear_quantizer_bzip2() {
        let pressio = PressioCodec::deserialize(json!({
            "compressor_id": "linear_quantizer",
            "early_config": {
                "linear_quantizer:compressor": "bzip2",
            },
            "compressor_config": {
                "pressio:abs": 10.0,
                "pressio:lossless": 9,
                "pressio:metric": "size",
            }
        }))
        .unwrap();

        let data = ndarray::linspace(0.0, 100.0, 50)
            .collect::<Array1<f64>>()
            .into_dyn();

        let encoded = pressio
            .encode(AnyCowArray::F64(CowArray::from(&data)))
            .unwrap();

        let decoded = pressio.decode(encoded.cow());
        assert!(decoded.is_err());

        let mut decoded = ndarray::Array::zeros(data.dim());
        pressio
            .decode_into(encoded.view(), AnyArrayViewMut::F64(decoded.view_mut()))
            .unwrap();

        for (i, o) in data.iter().zip(decoded.iter()) {
            assert!(((*i) - (*o)).abs() <= 10.0);
        }

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(config.contains("\"size:compressed_size\":63"));
    }

    #[test]
    fn lua_metrics() {
        let pressio = PressioCodec::deserialize(json!({
            "compressor_id": "noop",
            "early_config": {
                "pressio:metric": "composite",
            },
            "compressor_config": {
                "pressio:metric": "composite",
                "composite:plugins": ["size"],
                "composite:scripts": [
                    "return \"objective\", 1.2",
                    "return \"objective2\", metrics[\"size:compression_ratio\"] * 4.2",
                ]
            }
        }))
        .unwrap();

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(!config.contains("\"size:compression_ratio\""));
        assert!(config.contains("\"composite:objective\":1.2"));
        assert!(!config.contains("\"composite:objective2\""));

        let data = ndarray::linspace(0.0, 100.0, 50)
            .collect::<Array1<f64>>()
            .into_dyn();

        let encoded = pressio
            .encode(AnyCowArray::F64(CowArray::from(&data)))
            .unwrap();

        let decoded = pressio.decode(encoded.cow());
        assert!(matches!(
            decoded,
            Err(PressioCodecError::DecodeToArrayWithoutData)
        ));

        let mut decoded = ndarray::Array::zeros(data.dim());
        pressio
            .decode_into(encoded.view(), AnyArrayViewMut::F64(decoded.view_mut()))
            .unwrap();

        for (i, o) in data.iter().zip(decoded.iter()) {
            assert_eq!(i.to_bits(), o.to_bits());
        }

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(config.contains("\"size:compression_ratio\":1.0"));
        assert!(config.contains("\"composite:objective\":1.2"));
        assert!(config.contains("\"composite:objective2\":4.2"));
    }

    #[test]
    fn optzconfig_fraz() {
        let pressio = PressioCodec::deserialize(json!({
            "compressor_id": "pressio",
            "compressor_config": {
                "pressio:metric": "error_stat",
                "linear_quantizer:compressor": "bzip2",
                "opt:output": ["error_stat:psnr"],
                "opt:inputs": ["linear_quantizer:step"],
                "opt:lower_bound": 1e-8,
                "opt:upper_bound": 1e-3,
                "opt:max_iterations": 30,
                "opt:objective_mode_name": "max",
            },
            "early_config": {
                "pressio:compressor": "opt",
                "opt:compressor": "linear_quantizer",
                "opt:search": "fraz",
            },
        }))
        .unwrap();

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(config.contains("\"opt:search\":\"fraz\""));

        let data = ndarray::linspace(0.0, 100.0, 50)
            .collect::<Array1<f64>>()
            .into_dyn();

        let encoded = pressio
            .encode(AnyCowArray::F64(CowArray::from(&data)))
            .unwrap();

        let decoded = pressio.decode(encoded.cow());
        assert!(matches!(
            decoded,
            Err(PressioCodecError::DecodeToArrayWithoutData)
        ));

        let mut decoded = ndarray::Array::zeros(data.dim());
        pressio
            .decode_into(encoded.view(), AnyArrayViewMut::F64(decoded.view_mut()))
            .unwrap();
    }

    #[test]
    fn optzconfig_random() {
        let pressio = PressioCodec::deserialize(json!({
            "compressor_id": "pressio",
            "compressor_config": {
                "pressio:metric": "error_stat",
                "linear_quantizer:compressor": "bzip2",
                "opt:output": ["error_stat:psnr"],
                "opt:inputs": ["linear_quantizer:step"],
                "opt:lower_bound": 1e-8,
                "opt:upper_bound": 1e-3,
                "opt:max_iterations": 30,
                "opt:objective_mode_name": "min",
            },
            "early_config": {
                "pressio:compressor": "opt",
                "opt:compressor": "linear_quantizer",
                "opt:search": "random_search",
            },
        }))
        .unwrap();

        let config = serde_json::to_string(&StaticCodec::get_config(&pressio)).unwrap();
        assert!(config.contains("\"opt:search\":\"random_search\""));

        let data = ndarray::linspace(0.0, 100.0, 50)
            .collect::<Array1<f64>>()
            .into_dyn();

        let encoded = pressio
            .encode(AnyCowArray::F64(CowArray::from(&data)))
            .unwrap();

        let decoded = pressio.decode(encoded.cow());
        assert!(matches!(
            decoded,
            Err(PressioCodecError::DecodeToArrayWithoutData)
        ));

        let mut decoded = ndarray::Array::zeros(data.dim());
        pressio
            .decode_into(encoded.view(), AnyArrayViewMut::F64(decoded.view_mut()))
            .unwrap();
    }

    numcodecs_registry::export_global! {
        static REGISTRY: numcodecs_registry::EmptyRegistry = numcodecs_registry::EmptyRegistry;
    }
}
