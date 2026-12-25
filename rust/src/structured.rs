//! Grammar-constrained decoding (`response_format`: `json_object`, `json_schema`) backed by
//! `llguidance` + `toktrie_hf_tokenizers` with zero Python runtime.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::{Constraint, ParserFactory};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::{ByteTokenizer, ByteTokenizerEnv};

use crate::speculative::{apply_sampling_penalties, sampling_sparse, SamplingParams};

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormatSpec {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
    Regex(String),
    Grammar(String),
}

impl ResponseFormatSpec {
    pub fn is_constrained(&self) -> bool {
        !matches!(self, Self::Text)
    }
}

#[cfg(test)]
pub enum MaskOutcome {
    Continue,
    Stop,
}

/// Parse OpenAI-style `response_format` JSON payload into a validated specification.
pub fn parse_response_format(raw: Option<&Value>) -> Result<ResponseFormatSpec> {
    let Some(value) = raw else {
        return Ok(ResponseFormatSpec::Text);
    };
    if value.is_null() {
        return Ok(ResponseFormatSpec::Text);
    }
    let object = value
        .as_object()
        .context("response_format must be a JSON object")?;
    let format_type = object
        .get("type")
        .and_then(Value::as_str)
        .context("response_format.type must be a string")?;
    match format_type {
        "text" => Ok(ResponseFormatSpec::Text),
        "json_object" => Ok(ResponseFormatSpec::JsonObject),
        "json_schema" => {
            let inner = object
                .get("json_schema")
                .and_then(Value::as_object)
                .context("response_format.json_schema must be an object when type is json_schema")?;
            let schema = inner
                .get("schema")
                .context("response_format.json_schema.schema is required")?
                .clone();
            if !schema.is_object() && !schema.is_boolean() {
                bail!("response_format.json_schema.schema must be a JSON object or boolean");
            }
            let name = inner
                .get("name")
                .and_then(Value::as_str)
                .filter(|label| !label.trim().is_empty())
                .unwrap_or("response")
                .to_string();
            let strict = inner
                .get("strict")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Ok(ResponseFormatSpec::JsonSchema {
                name,
                schema,
                strict,
            })
        }
        "regex" => {
            let pattern = object
                .get("regex")
                .or_else(|| object.get("pattern"))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .context("response_format.regex (or pattern) must be a non-empty string")?;
            Ok(ResponseFormatSpec::Regex(pattern.to_string()))
        }
        "grammar" => {
            let grammar = object
                .get("grammar")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
                .context("response_format.grammar must be a non-empty Lark string")?;
            Ok(ResponseFormatSpec::Grammar(grammar.to_string()))
        }
        other => bail!(
            "Unsupported response_format.type `{other}` (expected text, json_object, json_schema, regex, or grammar)"
        ),
    }
}

/// Parse CLI `--json-object` / `--json-schema <path-or-inline-json>` flags.
pub fn load_cli_response_format(
    json_object: bool,
    json_schema: Option<&str>,
) -> Result<ResponseFormatSpec> {
    if json_object && json_schema.is_some() {
        bail!("Pass either --json-object or --json-schema, not both");
    }
    if json_object {
        return Ok(ResponseFormatSpec::JsonObject);
    }
    let Some(schema_arg) = json_schema else {
        return Ok(ResponseFormatSpec::Text);
    };
    let trimmed = schema_arg.trim();
    if trimmed.is_empty() {
        bail!("--json-schema must be a JSON schema string or a path to a schema file");
    }
    let schema_path = Path::new(trimmed);
    let schema_text = if schema_path.is_file() {
        fs::read_to_string(schema_path).with_context(|| {
            format!("Failed to read JSON schema file {}", schema_path.display())
        })?
    } else {
        trimmed.to_string()
    };
    let parsed_schema: Value = serde_json::from_str(&schema_text)
        .context("Invalid JSON in --json-schema")?;
    if !parsed_schema.is_object() && !parsed_schema.is_boolean() {
        bail!("--json-schema must parse to a JSON object or boolean");
    }
    Ok(ResponseFormatSpec::JsonSchema {
        name: "cli_schema".to_string(),
        schema: parsed_schema,
        strict: true,
    })
}

pub struct StructuredEngine {
    factory: Arc<ParserFactory>,
    vocab_size: usize,
    eos_token: u32,
}

impl StructuredEngine {
    pub fn from_tokenizer(tokenizer: &Tokenizer, vocab_size: usize) -> Result<Self> {
        let byte_tokenizer = ByteTokenizer::from_tokenizer(tokenizer.clone())
            .context("Failed to adapt HuggingFace tokenizer for structured outputs")?;
        let token_env = ByteTokenizerEnv::new(byte_tokenizer, Some(vocab_size))
            .context("Failed to build token trie for structured outputs")?
            .to_env();
        let eos_token = token_env.tok_trie().eos_token();
        let mut factory = ParserFactory::new_simple(&token_env)
            .context("Failed to initialize llguidance parser factory")?;
        factory.set_stderr_log_level(0);
        factory.set_buffer_log_level(0);
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size,
            eos_token,
        })
    }

    pub fn create_constraint(
        &self,
        spec: &ResponseFormatSpec,
        wait_for_close_think: bool,
    ) -> Result<Option<StructuredConstraint>> {
        let grammar = match spec {
            ResponseFormatSpec::Text => return Ok(None),
            ResponseFormatSpec::JsonObject => {
                TopLevelGrammar::from_json_schema(json!({ "type": "object" }))
            }
            ResponseFormatSpec::JsonSchema { schema, .. } => {
                TopLevelGrammar::from_json_schema(schema.clone())
            }
            ResponseFormatSpec::Regex(pattern) => TopLevelGrammar::from_regex(pattern),
            ResponseFormatSpec::Grammar(lark) => TopLevelGrammar::from_lark(lark.clone()),
        };
        let parser = self
            .factory
            .create_parser(grammar)
            .context("Failed to compile response_format into llguidance grammar")?;
        let constraint = Constraint::new(parser);
        Ok(Some(StructuredConstraint {
            constraint,
            eos_token: self.eos_token,
            vocab_size: self.vocab_size,
            waiting_for_close_think: wait_for_close_think,
        }))
    }
}

pub struct StructuredConstraint {
    constraint: Constraint,
    eos_token: u32,
    vocab_size: usize,
    waiting_for_close_think: bool,
}

impl StructuredConstraint {
    pub fn waiting_for_close_think(&self) -> bool {
        self.waiting_for_close_think
    }

    pub fn is_eos_token(&self, token_id: usize) -> bool {
        !self.waiting_for_close_think && token_id as u32 == self.eos_token
    }

    #[cfg(test)]
    pub fn mask_logits(&mut self, logits: &mut [f32], stop_tokens: &[usize]) -> Result<MaskOutcome> {
        if self.waiting_for_close_think {
            return Ok(MaskOutcome::Continue);
        }
        let step_result = self
            .constraint
            .compute_mask()
            .context("Failed to compute grammar token mask")?;
        if step_result.is_stop() {
            return Ok(MaskOutcome::Stop);
        }
        if let Some(ref allowed_mask) = step_result.sample_mask {
            let eos_allowed = allowed_mask.is_allowed(self.eos_token);
            let limit = logits.len().min(self.vocab_size);
            let mut any_finite = false;
            for (index, logit) in logits.iter_mut().enumerate() {
                let keep = index < limit
                    && (allowed_mask.is_allowed(index as u32)
                        || (eos_allowed && stop_tokens.contains(&index)));
                if keep && logit.is_finite() {
                    any_finite = true;
                } else if !keep {
                    *logit = f32::NEG_INFINITY;
                }
            }
            if !any_finite {
                return Ok(MaskOutcome::Stop);
            }
        }
        Ok(MaskOutcome::Continue)
    }

    /// Mask disallowed tokens and sample strictly over allowed finite logits without weakening
    /// `argmax`/`sampling_sparse` finiteness checks for unconstrained generation.
    pub fn sample_next(
        &mut self,
        logits: &[f32],
        history: &[i32],
        stop_tokens: &[usize],
        sampling: SamplingParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<Option<usize>> {
        if self.waiting_for_close_think {
            let token_id = if sampling.has_penalties() {
                let mut adjusted = logits.to_vec();
                apply_sampling_penalties(&mut adjusted, history, sampling);
                sampling_sparse(&adjusted, sampling)?.sample(rng)
            } else {
                sampling_sparse(logits, sampling)?.sample(rng)
            };
            return Ok(Some(token_id));
        }
        let step_result = self
            .constraint
            .compute_mask()
            .context("Failed to compute grammar token mask")?;
        if step_result.is_stop() {
            return Ok(None);
        }
        let Some(allowed_mask) = step_result.sample_mask.as_ref() else {
            let token_id = if sampling.has_penalties() {
                let mut adjusted = logits.to_vec();
                apply_sampling_penalties(&mut adjusted, history, sampling);
                sampling_sparse(&adjusted, sampling)?.sample(rng)
            } else {
                sampling_sparse(logits, sampling)?.sample(rng)
            };
            return Ok(Some(token_id));
        };
        let adjusted_owned;
        let source_logits = if sampling.has_penalties() {
            let mut adjusted = logits.to_vec();
            apply_sampling_penalties(&mut adjusted, history, sampling);
            adjusted_owned = adjusted;
            adjusted_owned.as_slice()
        } else {
            logits
        };
        let eos_allowed = allowed_mask.is_allowed(self.eos_token);
        let limit = source_logits.len().min(self.vocab_size);
        let mut allowed_indices: Vec<usize> = Vec::new();
        let mut allowed_logits: Vec<f32> = Vec::new();
        for (index, &logit) in source_logits.iter().enumerate().take(limit) {
            if !logit.is_finite() {
                continue;
            }
            if allowed_mask.is_allowed(index as u32) || (eos_allowed && stop_tokens.contains(&index))
            {
                allowed_indices.push(index);
                allowed_logits.push(logit);
            }
        }
        if allowed_logits.is_empty() {
            return Ok(None);
        }
        let compact_pick = sampling_sparse(&allowed_logits, sampling)?.sample(rng);
        Ok(Some(allowed_indices[compact_pick]))
    }

    pub fn commit_token(&mut self, token_id: usize, decoded_so_far: &str) -> Result<bool> {
        if self.waiting_for_close_think {
            if decoded_so_far.contains("</think>") {
                self.waiting_for_close_think = false;
            }
            return Ok(false);
        }
        let commit_result = self
            .constraint
            .commit_token(Some(token_id as u32))
            .context("Failed to advance grammar parser state")?;
        Ok(commit_result.stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;

    fn build_ascii_byte_tokenizer() -> (Tokenizer, usize) {
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        vocab.insert("<|endoftext|>".to_string(), json!(next_id));
        let eos_id = next_id;
        next_id += 1;
        vocab.insert("</think>".to_string(), json!(next_id));
        let think_end_id = next_id;
        next_id += 1;
        for byte in 32u8..=126u8 {
            let character = if byte == b' ' {
                '\u{0120}'
            } else {
                byte as char
            };
            vocab.insert(character.to_string(), json!(next_id));
            next_id += 1;
        }
        vocab.insert('\u{010A}'.to_string(), json!(next_id));

        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {
                    "id": eos_id,
                    "content": "<|endoftext|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": think_end_id,
                    "content": "</think>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false
                }
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes()).unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);
        (tokenizer, vocab_size)
    }

    #[test]
    fn parse_response_format_handles_text_json_object_schema_and_errors() {
        assert_eq!(parse_response_format(None).unwrap(), ResponseFormatSpec::Text);
        assert_eq!(
            parse_response_format(Some(&json!({"type": "text"}))).unwrap(),
            ResponseFormatSpec::Text
        );
        assert_eq!(
            parse_response_format(Some(&json!({"type": "json_object"}))).unwrap(),
            ResponseFormatSpec::JsonObject
        );
        let schema_spec = parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "strict": true,
                "schema": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        })))
        .unwrap();
        match schema_spec {
            ResponseFormatSpec::JsonSchema { name, strict, .. } => {
                assert_eq!(name, "weather");
                assert!(strict);
            }
            other => panic!("expected JsonSchema, got {other:?}"),
        }
        assert!(parse_response_format(Some(&json!({"type": "xml"}))).is_err());
        assert!(parse_response_format(Some(&json!({"type": "json_schema"}))).is_err());
        assert!(load_cli_response_format(true, Some("{\"type\":\"object\"}")).is_err());
    }

    #[test]
    fn json_schema_constraint_enforces_valid_typed_output_under_adversarial_logits() {
        let (tokenizer, vocab_size) = build_ascii_byte_tokenizer();
        let engine = StructuredEngine::from_tokenizer(&tokenizer, vocab_size).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "minLength": 1, "maxLength": 6 },
                "temp_c": { "type": "integer", "minimum": -100, "maximum": 100 },
                "unit": { "type": "string", "enum": ["C", "F"] },
                "ok": { "type": "boolean" }
            },
            "required": ["city", "temp_c", "unit", "ok"],
            "additionalProperties": false
        });
        let spec = ResponseFormatSpec::JsonSchema {
            name: "weather".to_string(),
            schema,
            strict: true,
        };
        let mut active = engine.create_constraint(&spec, false).unwrap().unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut generated: Vec<u32> = Vec::new();
        let stop_tokens = [0usize];

        for _ in 0..256 {
            let mut logits: Vec<f32> = (0..vocab_size)
                .map(|_| rng.gen_range(-10.0f32..10.0f32))
                .collect();
            if matches!(
                active.mask_logits(&mut logits, &stop_tokens).unwrap(),
                MaskOutcome::Stop
            ) {
                break;
            }
            let (next_token, _) = logits
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .unwrap();
            if next_token == 0 || active.is_eos_token(next_token) {
                break;
            }
            generated.push(next_token as u32);
            if active.commit_token(next_token, "").unwrap() {
                break;
            }
        }
        let text = tokenizer.decode(&generated, true).unwrap();
        let parsed: Value = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("Invalid constrained JSON `{text}`: {error}"));
        let object = parsed.as_object().unwrap();
        assert_eq!(object.len(), 4, "unexpected keys in {text}");
        assert!(object["city"].is_string());
        assert!(object["temp_c"].is_i64() || object["temp_c"].is_u64());
        assert!(matches!(object["unit"].as_str(), Some("C") | Some("F")));
        assert!(object["ok"].is_boolean());
    }

    #[test]
    fn think_handoff_defers_json_constraint_until_close_think() {
        let (tokenizer, vocab_size) = build_ascii_byte_tokenizer();
        let engine = StructuredEngine::from_tokenizer(&tokenizer, vocab_size).unwrap();
        let mut active = engine
            .create_constraint(&ResponseFormatSpec::JsonObject, true)
            .unwrap()
            .unwrap();
        assert!(active.waiting_for_close_think());

        let mut logits = vec![0.0f32; vocab_size];
        assert!(matches!(
            active.mask_logits(&mut logits, &[0]).unwrap(),
            MaskOutcome::Continue
        ));
        assert!(logits.iter().all(|value| *value == 0.0));
        assert!(!active.commit_token(1, "thinking... </think>").unwrap());
        assert!(!active.waiting_for_close_think());

        let mut post_logits = vec![1.0f32; vocab_size];
        assert!(matches!(
            active.mask_logits(&mut post_logits, &[0]).unwrap(),
            MaskOutcome::Continue
        ));
        assert!(post_logits.iter().any(|value| value.is_infinite() && value.is_sign_negative()));
    }

    #[test]
    fn regex_and_lark_grammar_constraints_compile_and_restrict_tokens() {
        let (tokenizer, vocab_size) = build_ascii_byte_tokenizer();
        let engine = StructuredEngine::from_tokenizer(&tokenizer, vocab_size).unwrap();

        let token_id_of = |text: &str| -> usize {
            let encoded = tokenizer.encode(text, false).unwrap();
            assert_eq!(encoded.get_ids().len(), 1);
            encoded.get_ids()[0] as usize
        };
        let regex_spec =
            parse_response_format(Some(&json!({"type": "regex", "regex": "YES|NO"}))).unwrap();
        assert_eq!(regex_spec, ResponseFormatSpec::Regex("YES|NO".to_string()));
        let mut regex_constraint = engine.create_constraint(&regex_spec, false).unwrap().unwrap();
        let mut logits = vec![0.0f32; vocab_size];
        assert!(matches!(
            regex_constraint.mask_logits(&mut logits, &[0]).unwrap(),
            MaskOutcome::Continue
        ));
        assert!(logits[token_id_of("Y")].is_finite());
        assert!(logits[token_id_of("N")].is_finite());
        assert!(
            logits[token_id_of("A")].is_infinite()
                && logits[token_id_of("A")].is_sign_negative()
        );

        let lark_src = r#"start: "ok" | "err""#;
        let grammar_spec =
            parse_response_format(Some(&json!({"type": "grammar", "grammar": lark_src}))).unwrap();
        assert_eq!(grammar_spec, ResponseFormatSpec::Grammar(lark_src.to_string()));
        let mut grammar_constraint = engine
            .create_constraint(&grammar_spec, false)
            .unwrap()
            .unwrap();
        let mut g_logits = vec![0.0f32; vocab_size];
        assert!(matches!(
            grammar_constraint.mask_logits(&mut g_logits, &[0]).unwrap(),
            MaskOutcome::Continue
        ));
        assert!(g_logits[token_id_of("o")].is_finite());
        assert!(g_logits[token_id_of("e")].is_finite());
        assert!(
            g_logits[token_id_of("z")].is_infinite()
                && g_logits[token_id_of("z")].is_sign_negative()
        );
    }
}
