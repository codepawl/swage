//! Pluggable speculative decoding drafters and lossless verification.

use anyhow::{bail, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::decoder::{DFlashModel, Decoder};

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
}

impl SamplingParams {
    pub fn validate(self) -> Result<()> {
        if self.temperature < 0.0
            || !self.temperature.is_finite()
            || !(self.top_p > 0.0 && self.top_p <= 1.0)
        {
            bail!("Use nonnegative temperature/top_k and 0 < top_p <= 1");
        }
        Ok(())
    }

    pub fn is_greedy(self) -> bool {
        self.temperature == 0.0
    }
}

pub struct DraftProposal {
    pub tokens: Vec<i32>,
    /// Filtered proposal probabilities `q_i` for each drafted token, or `None`
    /// for greedy decoding and deterministic drafters (one-hot `q(d_i) = 1.0`).
    pub distributions: Option<Vec<Vec<f64>>>,
}

pub trait Drafter {
    fn mode_name(&self) -> &'static str;
    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()>;
    fn draft(
        &mut self,
        target: &Decoder,
        history: &[i32],
        max_tokens: usize,
        sampling: SamplingParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<DraftProposal>;
    fn on_accept(
        &mut self,
        accepted_tokens: &[i32],
        bonus_token: i32,
        accepted_count: usize,
        drafted_count: usize,
        base_kv_len: usize,
    ) -> Result<()>;
}

pub struct SuffixDrafter {
    min_ngram: usize,
    max_ngram: usize,
}

impl SuffixDrafter {
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        Self {
            min_ngram: min_ngram.max(1),
            max_ngram: max_ngram.max(min_ngram.max(1)),
        }
    }
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(2, 8)
    }
}

impl Drafter for SuffixDrafter {
    fn mode_name(&self) -> &'static str {
        "suffix"
    }

    fn prefill(&mut self, _prompt_ids: &[i32]) -> Result<()> {
        Ok(())
    }

    fn draft(
        &mut self,
        _target: &Decoder,
        history: &[i32],
        max_tokens: usize,
        _sampling: SamplingParams,
        _rng: &mut ChaCha8Rng,
    ) -> Result<DraftProposal> {
        if max_tokens == 0 || history.len() <= self.min_ngram {
            return Ok(DraftProposal {
                tokens: Vec::new(),
                distributions: None,
            });
        }
        let upper = self.max_ngram.min(history.len() - 1);
        for ngram_len in (self.min_ngram..=upper).rev() {
            let suffix_start = history.len() - ngram_len;
            let suffix = &history[suffix_start..];
            // Scan backwards for the most recent earlier match with at least one continuation token.
            for match_start in (0..suffix_start).rev() {
                if &history[match_start..match_start + ngram_len] == suffix {
                    let cont_start = match_start + ngram_len;
                    let cont_end = (cont_start + max_tokens).min(history.len());
                    if cont_start < cont_end {
                        return Ok(DraftProposal {
                            tokens: history[cont_start..cont_end].to_vec(),
                            distributions: None,
                        });
                    }
                }
            }
        }
        Ok(DraftProposal {
            tokens: Vec::new(),
            distributions: None,
        })
    }

    fn on_accept(
        &mut self,
        _accepted_tokens: &[i32],
        _bonus_token: i32,
        _accepted_count: usize,
        _drafted_count: usize,
        _base_kv_len: usize,
    ) -> Result<()> {
        Ok(())
    }
}

pub struct ModelDrafter {
    decoder: Decoder,
}

impl ModelDrafter {
    pub fn new(decoder: Decoder) -> Self {
        Self { decoder }
    }
}

impl Drafter for ModelDrafter {
    fn mode_name(&self) -> &'static str {
        "draft"
    }

    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()> {
        let _ = self.decoder.prefill(prompt_ids)?;
        Ok(())
    }

    fn draft(
        &mut self,
        _target: &Decoder,
        history: &[i32],
        max_tokens: usize,
        sampling: SamplingParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<DraftProposal> {
        sampling.validate()?;
        if max_tokens == 0 || history.is_empty() {
            return Ok(DraftProposal {
                tokens: Vec::new(),
                distributions: None,
            });
        }
        let mut tokens = Vec::with_capacity(max_tokens);
        let mut distributions = if sampling.is_greedy() {
            None
        } else {
            Some(Vec::with_capacity(max_tokens))
        };
        let mut feed_token = *history.last().unwrap();
        for _ in 0..max_tokens {
            let logits = self.decoder.decode_step(feed_token)?;
            let next_token = if sampling.is_greedy() {
                argmax(&logits)? as i32
            } else {
                let probs = sampling_probs(&logits, sampling)?;
                let drawn = sample_from_probs(&probs, rng) as i32;
                if let Some(ref mut dist_list) = distributions {
                    dist_list.push(probs);
                }
                drawn
            };
            tokens.push(next_token);
            feed_token = next_token;
        }
        Ok(DraftProposal {
            tokens,
            distributions,
        })
    }

    fn on_accept(
        &mut self,
        accepted_tokens: &[i32],
        _bonus_token: i32,
        accepted_count: usize,
        drafted_count: usize,
        base_kv_len: usize,
    ) -> Result<()> {
        let target_len = base_kv_len + 1 + accepted_count;
        if accepted_count < drafted_count {
            self.decoder.kv_truncate(target_len)?;
        } else if drafted_count > 0 {
            let _ = self.decoder.decode_step(accepted_tokens[drafted_count - 1])?;
        }
        Ok(())
    }
}

pub struct DFlashDrafter {
    model: DFlashModel,
    pending_ctx_len: usize,
}

impl DFlashDrafter {
    pub fn new(model: DFlashModel) -> Self {
        Self {
            model,
            pending_ctx_len: 0,
        }
    }
}

impl Drafter for DFlashDrafter {
    fn mode_name(&self) -> &'static str {
        "dflash"
    }

    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()> {
        self.model.reset()?;
        self.pending_ctx_len = prompt_ids.len();
        Ok(())
    }

    fn draft(
        &mut self,
        target: &Decoder,
        history: &[i32],
        max_tokens: usize,
        sampling: SamplingParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<DraftProposal> {
        sampling.validate()?;
        let block_size = (max_tokens + 1).min(16);
        if block_size < 2 || history.is_empty() {
            return Ok(DraftProposal {
                tokens: Vec::new(),
                distributions: None,
            });
        }
        let mut block_ids = vec![self.model.mask_token_id; block_size];
        block_ids[0] = *history.last().unwrap();
        let ctx_len = self.pending_ctx_len;
        self.pending_ctx_len = 0;
        if sampling.is_greedy() {
            let tokens = self.model.step_greedy(target, ctx_len, &block_ids)?;
            Ok(DraftProposal {
                tokens,
                distributions: None,
            })
        } else {
            let logits = self.model.step_logits(target, ctx_len, &block_ids)?;
            let draft_n = block_size - 1;
            let vocab = self.model.vocab;
            let mut tokens = Vec::with_capacity(draft_n);
            let mut dists = Vec::with_capacity(draft_n);
            for i in 0..draft_n {
                let row = &logits[i * vocab..(i + 1) * vocab];
                let probs = sampling_probs(row, sampling)?;
                let drawn = sample_from_probs(&probs, rng) as i32;
                tokens.push(drawn);
                dists.push(probs);
            }
            Ok(DraftProposal {
                tokens,
                distributions: Some(dists),
            })
        }
    }

    fn on_accept(
        &mut self,
        _accepted_tokens: &[i32],
        _bonus_token: i32,
        accepted_count: usize,
        _drafted_count: usize,
        _base_kv_len: usize,
    ) -> Result<()> {
        self.pending_ctx_len = accepted_count + 1;
        Ok(())
    }
}

pub fn argmax(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() || logits.iter().any(|score| !score.is_finite()) {
        bail!("Expected finite 1D logits");
    }
    let mut best_index = 0usize;
    let mut best_value = f64::from(logits[0]);
    for (index, &score) in logits.iter().enumerate().skip(1) {
        let value = f64::from(score);
        if value > best_value {
            best_value = value;
            best_index = index;
        }
    }
    Ok(best_index)
}

pub fn sampling_probs(logits: &[f32], sampling: SamplingParams) -> Result<Vec<f64>> {
    sampling.validate()?;
    if logits.is_empty() || logits.iter().any(|score| !score.is_finite()) {
        bail!("Expected finite 1D logits");
    }
    if sampling.is_greedy() {
        let mut one_hot = vec![0.0f64; logits.len()];
        one_hot[argmax(logits)?] = 1.0;
        return Ok(one_hot);
    }
    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(index, &score)| (index, f64::from(score) / sampling.temperature))
        .collect();
    pairs.sort_by(|left, right| right.1.total_cmp(&left.1));
    if sampling.top_k > 0 && sampling.top_k < pairs.len() {
        pairs.truncate(sampling.top_k);
    }
    let max_score = pairs[0].1;
    let mut weights: Vec<(usize, f64)> = pairs
        .into_iter()
        .map(|(index, score)| (index, (score - max_score).exp()))
        .collect();
    let total_weight: f64 = weights.iter().map(|(_, weight)| *weight).sum();
    for (_, weight) in &mut weights {
        *weight /= total_weight;
    }
    if sampling.top_p < 1.0 {
        let mut cumulative = 0.0f64;
        let mut keep = 0usize;
        for (_, weight) in &weights {
            cumulative += *weight;
            keep += 1;
            if cumulative >= sampling.top_p {
                break;
            }
        }
        weights.truncate(keep.max(1));
        let renorm: f64 = weights.iter().map(|(_, weight)| *weight).sum();
        for (_, weight) in &mut weights {
            *weight /= renorm;
        }
    }
    let mut probs = vec![0.0f64; logits.len()];
    for (index, weight) in weights {
        probs[index] = weight;
    }
    Ok(probs)
}

pub fn sample_from_probs(probs: &[f64], rng: &mut ChaCha8Rng) -> usize {
    let threshold: f64 = rng.gen();
    let mut cumulative = 0.0f64;
    let mut last_nonzero = 0usize;
    for (index, &prob) in probs.iter().enumerate() {
        if prob > 0.0 {
            last_nonzero = index;
            cumulative += prob;
            if threshold <= cumulative {
                return index;
            }
        }
    }
    last_nonzero
}

pub fn verify_proposal(
    proposal: &DraftProposal,
    all_target_logits: &[f32],
    vocab: usize,
    sampling: SamplingParams,
    rng: &mut ChaCha8Rng,
) -> Result<(usize, i32)> {
    sampling.validate()?;
    let drafted_count = proposal.tokens.len();
    let expected_len = (drafted_count + 1) * vocab;
    if all_target_logits.len() != expected_len {
        bail!(
            "Expected {expected_len} target logits for {drafted_count} drafted tokens, got {}",
            all_target_logits.len()
        );
    }
    if sampling.is_greedy() {
        let mut accepted = 0usize;
        for step_index in 0..drafted_count {
            let row_start = step_index * vocab;
            let target_token = argmax(&all_target_logits[row_start..row_start + vocab])? as i32;
            if target_token == proposal.tokens[step_index] {
                accepted += 1;
            } else {
                return Ok((accepted, target_token));
            }
        }
        let bonus_start = drafted_count * vocab;
        let bonus_token = argmax(&all_target_logits[bonus_start..bonus_start + vocab])? as i32;
        return Ok((accepted, bonus_token));
    }

    let mut accepted = 0usize;
    for step_index in 0..drafted_count {
        let row_start = step_index * vocab;
        let target_probs = sampling_probs(&all_target_logits[row_start..row_start + vocab], sampling)?;
        let drafted_id = proposal.tokens[step_index] as usize;
        if drafted_id >= vocab {
            bail!("Drafted token ID {drafted_id} exceeds vocab {vocab}");
        }
        let uniform: f64 = rng.gen();
        if let Some(ref draft_dists) = proposal.distributions {
            let draft_probs = &draft_dists[step_index];
            let draft_prob = draft_probs[drafted_id];
            if uniform * draft_prob < target_probs[drafted_id] {
                accepted += 1;
            } else {
                let mut residual: Vec<f64> = target_probs
                    .iter()
                    .zip(draft_probs.iter())
                    .map(|(p_val, q_val)| (p_val - q_val).max(0.0))
                    .collect();
                let residual_sum: f64 = residual.iter().sum();
                let bonus = if residual_sum > 0.0 {
                    for value in &mut residual {
                        *value /= residual_sum;
                    }
                    sample_from_probs(&residual, rng) as i32
                } else {
                    sample_from_probs(&target_probs, rng) as i32
                };
                return Ok((accepted, bonus));
            }
        } else {
            // Deterministic drafter corresponds to one-hot q(drafted_id) = 1.0.
            if uniform < target_probs[drafted_id] {
                accepted += 1;
            } else {
                let mut residual = target_probs.clone();
                residual[drafted_id] = 0.0;
                let residual_sum: f64 = residual.iter().sum();
                let bonus = if residual_sum > 0.0 {
                    for value in &mut residual {
                        *value /= residual_sum;
                    }
                    sample_from_probs(&residual, rng) as i32
                } else {
                    sample_from_probs(&target_probs, rng) as i32
                };
                return Ok((accepted, bonus));
            }
        }
    }
    let bonus_start = drafted_count * vocab;
    let bonus_probs = sampling_probs(&all_target_logits[bonus_start..bonus_start + vocab], sampling)?;
    let bonus_token = sample_from_probs(&bonus_probs, rng) as i32;
    Ok((accepted, bonus_token))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn suffix_drafter_prefers_longest_and_most_recent_match() {
        let target_cfg = crate::config::parse_config(serde_json::json!({
            "model_type": "llama",
            "tie_word_embeddings": true,
            "hidden_act": "silu",
            "hidden_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 96,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 32
        }))
        .unwrap();
        let target = Decoder::new(
            &target_cfg,
            1,
            8,
            crate::decoder::DecoderOptions {
                graph: false,
                seed: 1,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let mut drafter = SuffixDrafter::new(2, 6);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let greedy = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        };
        let history = vec![10, 20, 30, 40, 10, 20, 50, 60, 20, 30];
        let proposal = drafter.draft(&target, &history, 4, greedy, &mut rng).unwrap();
        assert_eq!(proposal.tokens, vec![40, 10, 20, 50]);
        assert!(proposal.distributions.is_none());

        let no_match = vec![1, 2, 3, 4, 5];
        let empty = drafter.draft(&target, &no_match, 4, greedy, &mut rng).unwrap();
        assert!(empty.tokens.is_empty());

        let recent_history = vec![7, 8, 100, 7, 8, 200, 7, 8];
        let recent_prop = drafter
            .draft(&target, &recent_history, 3, greedy, &mut rng)
            .unwrap();
        assert_eq!(recent_prop.tokens, vec![200, 7, 8]);
    }

    #[test]
    fn greedy_verify_accepts_partial_and_full_proposals() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let greedy = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        };
        let vocab = 4usize;
        let all_logits = vec![
            0.0, 5.0, 0.0, 0.0, // argmax 1
            0.0, 0.0, 5.0, 0.0, // argmax 2
            0.0, 0.0, 0.0, 5.0, // argmax 3
        ];

        let partial = DraftProposal {
            tokens: vec![1, 0],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&partial, &all_logits, vocab, greedy, &mut rng).unwrap(),
            (1, 2)
        );

        let none_accepted = DraftProposal {
            tokens: vec![3, 2],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&none_accepted, &all_logits, vocab, greedy, &mut rng).unwrap(),
            (0, 1)
        );

        let full = DraftProposal {
            tokens: vec![1, 2],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&full, &all_logits, vocab, greedy, &mut rng).unwrap(),
            (2, 3)
        );
    }

    #[test]
    fn stochastic_rejection_sampling_preserves_target_distribution() {
        let target_logits = vec![1.2f32, 0.4, -0.3, 0.9];
        let draft_logits = vec![0.1f32, 1.5, 0.6, -0.2];
        let sampling = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
        };
        let target_probs = sampling_probs(&target_logits, sampling).unwrap();
        let draft_probs = sampling_probs(&draft_logits, sampling).unwrap();
        let draws = 50_000usize;
        let mut rng = ChaCha8Rng::seed_from_u64(12345);

        let mut all_logits = Vec::with_capacity(target_logits.len() * 2);
        all_logits.extend_from_slice(&target_logits);
        all_logits.extend_from_slice(&target_logits);

        // Full distribution q.
        let mut counts_full = [0usize; 4];
        for _ in 0..draws {
            let drafted = sample_from_probs(&draft_probs, &mut rng) as i32;
            let proposal = DraftProposal {
                tokens: vec![drafted],
                distributions: Some(vec![draft_probs.clone()]),
            };
            let (accepted, bonus) =
                verify_proposal(&proposal, &all_logits, 4, sampling, &mut rng).unwrap();
            let emitted = if accepted == 1 { drafted } else { bonus };
            counts_full[emitted as usize] += 1;
        }
        for token_index in 0..4 {
            let empirical = counts_full[token_index] as f64 / draws as f64;
            let error = (empirical - target_probs[token_index]).abs();
            assert!(error < 0.015, "full q token={token_index} err={error}");
        }

        // One-hot deterministic draft (q = None).
        let mut counts_onehot = [0usize; 4];
        for _ in 0..draws {
            let proposal = DraftProposal {
                tokens: vec![1],
                distributions: None,
            };
            let (accepted, bonus) =
                verify_proposal(&proposal, &all_logits, 4, sampling, &mut rng).unwrap();
            let emitted = if accepted == 1 { 1 } else { bonus };
            counts_onehot[emitted as usize] += 1;
        }
        for token_index in 0..4 {
            let empirical = counts_onehot[token_index] as f64 / draws as f64;
            let error = (empirical - target_probs[token_index]).abs();
            assert!(error < 0.015, "one-hot q token={token_index} err={error}");
        }
    }
}
