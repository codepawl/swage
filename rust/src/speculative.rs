//! Pluggable speculative decoding drafters, fast sparse sampling, and lossless verification.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::{bail, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::decoder::{DFlashModel, Decoder};

const REPEAT_PENALTY_WINDOW: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repeat_penalty: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl SamplingParams {
    pub fn validate(self) -> Result<()> {
        if self.temperature < 0.0
            || !self.temperature.is_finite()
            || !(self.top_p > 0.0 && self.top_p <= 1.0)
            || !self.repeat_penalty.is_finite()
            || self.repeat_penalty < 1.0
            || !self.min_p.is_finite()
            || !(0.0..=1.0).contains(&self.min_p)
            || !self.presence_penalty.is_finite()
            || !(-2.0..=2.0).contains(&self.presence_penalty)
            || !self.frequency_penalty.is_finite()
            || !(-2.0..=2.0).contains(&self.frequency_penalty)
        {
            bail!(
                "Use nonnegative temperature/top_k, 0 < top_p <= 1, 0 <= min_p <= 1, repeat_penalty >= 1.0, and presence/frequency penalties in [-2, 2]"
            );
        }
        Ok(())
    }

    pub fn has_penalties(self) -> bool {
        self.repeat_penalty > 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    pub fn is_greedy(self) -> bool {
        self.temperature == 0.0
    }
}

/// Sparse filtered probability distribution over vocabulary indices.
#[derive(Debug, Clone)]
pub struct SparseDist {
    pub entries: Vec<(usize, f64)>,
}

impl SparseDist {
    pub fn prob_of(&self, token_id: usize) -> f64 {
        for &(index, prob) in &self.entries {
            if index == token_id {
                return prob;
            }
        }
        0.0
    }

    pub fn sample(&self, rng: &mut ChaCha8Rng) -> usize {
        let threshold: f64 = rng.gen();
        let mut cumulative = 0.0f64;
        let mut last_token = self.entries[0].0;
        for &(index, prob) in &self.entries {
            if prob > 0.0 {
                last_token = index;
                cumulative += prob;
                if threshold <= cumulative {
                    return index;
                }
            }
        }
        last_token
    }

    #[cfg(test)]
    pub fn to_dense(&self, vocab: usize) -> Vec<f64> {
        let mut dense = vec![0.0f64; vocab];
        for &(index, prob) in &self.entries {
            dense[index] = prob;
        }
        dense
    }
}

/// Apply standard HuggingFace-style repetition penalty in place over a recent lookback window.
pub fn apply_repeat_penalty(logits: &mut [f32], history: &[i32], penalty: f64) {
    if penalty <= 1.0 || history.is_empty() {
        return;
    }
    let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
    let penalty_f32 = penalty as f32;
    let vocab_len = logits.len();
    let mut seen: Vec<i32> = Vec::with_capacity(history.len() - start);
    for &token_id in &history[start..] {
        if token_id < 0 || (token_id as usize) >= vocab_len || seen.contains(&token_id) {
            continue;
        }
        seen.push(token_id);
        let entry = &mut logits[token_id as usize];
        if *entry < 0.0 {
            *entry *= penalty_f32;
        } else {
            *entry /= penalty_f32;
        }
    }
}

/// Apply repetition, presence, and frequency penalties over the recent lookback window.
pub fn apply_sampling_penalties(logits: &mut [f32], history: &[i32], sampling: SamplingParams) {
    apply_repeat_penalty(logits, history, sampling.repeat_penalty);
    if (sampling.presence_penalty == 0.0 && sampling.frequency_penalty == 0.0)
        || history.is_empty()
    {
        return;
    }
    let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
    let vocab_len = logits.len();
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &token_id in &history[start..] {
        if token_id >= 0 && (token_id as usize) < vocab_len {
            *counts.entry(token_id as usize).or_insert(0) += 1;
        }
    }
    for (token_idx, count) in counts {
        let penalty =
            sampling.presence_penalty + sampling.frequency_penalty * (count as f64);
        logits[token_idx] -= penalty as f32;
    }
}

pub struct DraftProposal {
    pub tokens: Vec<i32>,
    /// Sparse filtered proposal probabilities `q_i` for each drafted token, or `None`
    /// for greedy decoding and deterministic drafters (one-hot `q(d_i) = 1.0`).
    pub distributions: Option<Vec<SparseDist>>,
}

pub trait Drafter {
    fn mode_name(&self) -> &'static str;
    fn uses_target_taps(&self) -> bool {
        false
    }
    fn supports_adaptive_fallback(&self) -> bool {
        false
    }
    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()>;
    fn draft_and_verify_greedy(
        &mut self,
        _target: &Decoder,
        _cur_token: i32,
        _max_tokens: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        Ok(None)
    }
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
    fn on_fallback_token(&mut self, _token_id: i32) -> Result<()> {
        Ok(())
    }
    fn flush_before_target_append(&mut self, _target: &Decoder) -> Result<()> {
        Ok(())
    }
    fn on_target_appended(&mut self, _delta_ids: &[i32]) -> Result<()> {
        Ok(())
    }
}

pub struct AdaptiveFallback {
    enabled: bool,
    min_ema: f64,
    streak_threshold: usize,
    base_pause_tokens: usize,
    current_pause_tokens: usize,
    ema_accept: f64,
    has_sample: bool,
    low_streak: usize,
    pause_remaining: usize,
    pub total_fallback_tokens: usize,
}

impl AdaptiveFallback {
    pub fn new(enabled: bool) -> Self {
        let env_disabled = std::env::var("SWAGE_NO_SPEC_FALLBACK").as_deref() == Ok("1");
        Self {
            enabled: enabled && !env_disabled,
            min_ema: 1.5,
            streak_threshold: 3,
            base_pause_tokens: 24,
            current_pause_tokens: 24,
            ema_accept: 0.0,
            has_sample: false,
            low_streak: 0,
            pause_remaining: 0,
            total_fallback_tokens: 0,
        }
    }

    pub fn should_bypass(&self) -> bool {
        self.enabled && self.pause_remaining > 0
    }

    pub fn consume_bypass_token(&mut self) {
        if self.pause_remaining > 0 {
            self.pause_remaining -= 1;
        }
        self.total_fallback_tokens += 1;
    }

    pub fn record_verify(&mut self, accepted_count: usize) {
        if !self.enabled {
            return;
        }
        let sample = accepted_count as f64;
        if !self.has_sample {
            self.ema_accept = sample;
            self.has_sample = true;
        } else {
            self.ema_accept = 0.5 * self.ema_accept + 0.5 * sample;
        }
        if accepted_count < 2 && self.ema_accept < self.min_ema {
            self.low_streak += 1;
            if self.low_streak >= self.streak_threshold {
                self.pause_remaining = self.current_pause_tokens;
                self.current_pause_tokens = (self.current_pause_tokens * 2).min(64);
                self.low_streak = 0;
            }
        } else {
            self.low_streak = 0;
            if self.ema_accept >= self.min_ema + 0.5 {
                self.current_pause_tokens = self.base_pause_tokens;
            }
        }
    }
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
    deferred_tokens: Vec<i32>,
}

impl ModelDrafter {
    pub fn new(decoder: Decoder) -> Self {
        Self {
            decoder,
            deferred_tokens: Vec::new(),
        }
    }

    fn flush_deferred(&mut self) -> Result<()> {
        if self.deferred_tokens.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.deferred_tokens);
        let _ = self.decoder.prefill_append(&pending)?;
        Ok(())
    }
}

impl Drafter for ModelDrafter {
    fn mode_name(&self) -> &'static str {
        "draft"
    }

    fn supports_adaptive_fallback(&self) -> bool {
        true
    }

    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()> {
        self.deferred_tokens.clear();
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
        self.flush_deferred()?;
        let mut tokens = Vec::with_capacity(max_tokens);
        let mut distributions = if sampling.is_greedy() {
            None
        } else {
            Some(Vec::with_capacity(max_tokens))
        };
        let mut local_history: Vec<i32> = if sampling.has_penalties() {
            let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
            history[start..].to_vec()
        } else {
            Vec::new()
        };
        let mut feed_token = *history.last().unwrap();
        for _ in 0..max_tokens {
            let mut logits = self.decoder.decode_step(feed_token)?;
            if sampling.has_penalties() {
                apply_sampling_penalties(&mut logits, &local_history, sampling);
            }
            let next_token = if sampling.is_greedy() {
                argmax(&logits)? as i32
            } else {
                let dist = sampling_sparse(&logits, sampling)?;
                let drawn = dist.sample(rng) as i32;
                if let Some(ref mut dist_list) = distributions {
                    dist_list.push(dist);
                }
                drawn
            };
            tokens.push(next_token);
            if sampling.has_penalties() {
                local_history.push(next_token);
            }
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

    fn on_fallback_token(&mut self, token_id: i32) -> Result<()> {
        self.deferred_tokens.push(token_id);
        Ok(())
    }

    fn flush_before_target_append(&mut self, _target: &Decoder) -> Result<()> {
        self.flush_deferred()
    }

    fn on_target_appended(&mut self, delta_ids: &[i32]) -> Result<()> {
        if !delta_ids.is_empty() {
            let _ = self.decoder.prefill_append(delta_ids)?;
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

    fn uses_target_taps(&self) -> bool {
        true
    }

    fn supports_adaptive_fallback(&self) -> bool {
        // Round 2B Marlin m=8 verify+draft matches m=1 gemv_marlin latency (~21-22 ms),
        // so bypassing into gemv_marlin fallback slows DFlash down and risks near-tie drift.
        false
    }

    fn prefill(&mut self, prompt_ids: &[i32]) -> Result<()> {
        self.model.reset()?;
        self.pending_ctx_len = prompt_ids.len();
        Ok(())
    }

    fn draft_and_verify_greedy(
        &mut self,
        target: &Decoder,
        cur_token: i32,
        max_tokens: usize,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        let block_size = (max_tokens + 1).min(16);
        if block_size < 2 {
            return Ok(None);
        }
        let ctx_len = self.pending_ctx_len;
        match self
            .model
            .draft_and_verify_greedy(target, ctx_len, cur_token, block_size)?
        {
            Some(result) => {
                self.pending_ctx_len = 0;
                Ok(Some(result))
            }
            None => Ok(None),
        }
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
        if sampling.is_greedy() && sampling.repeat_penalty <= 1.0 {
            let tokens = self.model.step_greedy(target, ctx_len, &block_ids)?;
            Ok(DraftProposal {
                tokens,
                distributions: None,
            })
        } else {
            let mut logits = self.model.step_logits(target, ctx_len, &block_ids)?;
            let draft_n = block_size - 1;
            let vocab = self.model.vocab;
            let mut local_history: Vec<i32> = if sampling.has_penalties() {
                let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
                history[start..].to_vec()
            } else {
                Vec::new()
            };
            let mut tokens = Vec::with_capacity(draft_n);
            let mut dists = if sampling.is_greedy() {
                None
            } else {
                Some(Vec::with_capacity(draft_n))
            };
            for step_index in 0..draft_n {
                let row = &mut logits[step_index * vocab..(step_index + 1) * vocab];
                if sampling.has_penalties() {
                    apply_sampling_penalties(row, &local_history, sampling);
                }
                let drawn = if sampling.is_greedy() {
                    argmax(row)? as i32
                } else {
                    let dist = sampling_sparse(row, sampling)?;
                    let picked = dist.sample(rng) as i32;
                    if let Some(ref mut dist_list) = dists {
                        dist_list.push(dist);
                    }
                    picked
                };
                tokens.push(drawn);
                if sampling.has_penalties() {
                    local_history.push(drawn);
                }
            }
            Ok(DraftProposal {
                tokens,
                distributions: dists,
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

    fn on_fallback_token(&mut self, _token_id: i32) -> Result<()> {
        self.pending_ctx_len += 1;
        Ok(())
    }

    fn flush_before_target_append(&mut self, target: &Decoder) -> Result<()> {
        if self.pending_ctx_len > 0 {
            self.model.ingest_ctx(target, self.pending_ctx_len)?;
            self.pending_ctx_len = 0;
        }
        Ok(())
    }

    fn on_target_appended(&mut self, delta_ids: &[i32]) -> Result<()> {
        self.pending_ctx_len = delta_ids.len();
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

#[derive(Clone, Copy)]
struct MinHeapEntry {
    score: f32,
    index: usize,
}

impl PartialEq for MinHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.index == other.index
    }
}

impl Eq for MinHeapEntry {}

impl PartialOrd for MinHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so BinaryHeap behaves as a min-heap (smallest score / largest index on top).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.index.cmp(&other.index))
    }
}

fn select_top_k_fast(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    if top_k <= 128 {
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        let mut min_score = f32::INFINITY;
        let mut min_pos = 0usize;
        let mut min_index = 0usize;
        for (index, &score) in logits.iter().enumerate() {
            if kept.len() < top_k {
                kept.push((index, score));
                if score < min_score || (score == min_score && index > min_index) {
                    min_score = score;
                    min_index = index;
                    min_pos = kept.len() - 1;
                }
            } else if score > min_score {
                kept[min_pos] = (index, score);
                min_score = kept[0].1;
                min_index = kept[0].0;
                min_pos = 0;
                for (pos, &(cand_index, cand_score)) in kept.iter().enumerate().skip(1) {
                    if cand_score < min_score || (cand_score == min_score && cand_index > min_index) {
                        min_score = cand_score;
                        min_index = cand_index;
                        min_pos = pos;
                    }
                }
            }
        }
        kept.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        return kept;
    }

    let mut heap: BinaryHeap<MinHeapEntry> = BinaryHeap::with_capacity(top_k + 1);
    for (index, &score) in logits.iter().enumerate() {
        let entry = MinHeapEntry { score, index };
        if heap.len() < top_k {
            heap.push(entry);
        } else if let Some(&worst) = heap.peek() {
            if score > worst.score {
                heap.pop();
                heap.push(entry);
            }
        }
    }
    let mut kept: Vec<(usize, f32)> = heap
        .into_iter()
        .map(|entry| (entry.index, entry.score))
        .collect();
    kept.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    kept
}

/// Fast O(V) sparse top-k / top-p sampling distribution without full-vocab sorting.
pub fn sampling_sparse(logits: &[f32], sampling: SamplingParams) -> Result<SparseDist> {
    sampling.validate()?;
    if logits.is_empty() || logits.iter().any(|score| !score.is_finite()) {
        bail!("Expected finite 1D logits");
    }
    if sampling.is_greedy() {
        return Ok(SparseDist {
            entries: vec![(argmax(logits)?, 1.0)],
        });
    }

    let mut pairs: Vec<(usize, f64)> = if sampling.top_k > 0 && sampling.top_k < logits.len() {
        select_top_k_fast(logits, sampling.top_k)
            .into_iter()
            .map(|(index, score)| (index, f64::from(score) / sampling.temperature))
            .collect()
    } else {
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_logit - (20.0 * sampling.temperature) as f32;
        let mut filtered: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &score)| score >= cutoff)
            .map(|(index, &score)| (index, f64::from(score) / sampling.temperature))
            .collect();
        filtered.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        filtered
    };

    let max_score = pairs[0].1;
    for pair in &mut pairs {
        pair.1 = (pair.1 - max_score).exp();
    }
    let total_weight: f64 = pairs.iter().map(|(_, weight)| *weight).sum();
    for pair in &mut pairs {
        pair.1 /= total_weight;
    }
    if sampling.min_p > 0.0 && !pairs.is_empty() {
        let threshold = sampling.min_p * pairs[0].1;
        let mut keep = 0usize;
        for &(_, weight) in &pairs {
            if weight >= threshold {
                keep += 1;
            } else {
                break;
            }
        }
        pairs.truncate(keep.max(1));
        let renorm: f64 = pairs.iter().map(|(_, weight)| *weight).sum();
        for pair in &mut pairs {
            pair.1 /= renorm;
        }
    }
    if sampling.top_p < 1.0 {
        let mut cumulative = 0.0f64;
        let mut keep = 0usize;
        for &(_, weight) in &pairs {
            cumulative += weight;
            keep += 1;
            if cumulative >= sampling.top_p {
                break;
            }
        }
        pairs.truncate(keep.max(1));
        let renorm: f64 = pairs.iter().map(|(_, weight)| *weight).sum();
        for pair in &mut pairs {
            pair.1 /= renorm;
        }
    }
    Ok(SparseDist { entries: pairs })
}

#[cfg(test)]
pub fn sampling_probs(logits: &[f32], sampling: SamplingParams) -> Result<Vec<f64>> {
    Ok(sampling_sparse(logits, sampling)?.to_dense(logits.len()))
}

fn sample_residual_sparse(
    target_dist: &SparseDist,
    draft_dist: Option<&SparseDist>,
    dropped_onehot: Option<usize>,
    rng: &mut ChaCha8Rng,
) -> usize {
    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(target_dist.entries.len());
    let mut residual_sum = 0.0f64;
    for &(token_id, target_prob) in &target_dist.entries {
        let draft_prob = if let Some(draft) = draft_dist {
            draft.prob_of(token_id)
        } else if dropped_onehot == Some(token_id) {
            1.0
        } else {
            0.0
        };
        let diff = (target_prob - draft_prob).max(0.0);
        if diff > 0.0 {
            entries.push((token_id, diff));
            residual_sum += diff;
        }
    }
    if residual_sum > 0.0 {
        for entry in &mut entries {
            entry.1 /= residual_sum;
        }
        SparseDist { entries }.sample(rng)
    } else {
        target_dist.sample(rng)
    }
}

pub fn verify_proposal(
    proposal: &DraftProposal,
    all_target_logits: &[f32],
    vocab: usize,
    history: &[i32],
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
    let use_penalty = sampling.has_penalties();
    let mut local_history: Vec<i32> = if use_penalty {
        let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
        history[start..].to_vec()
    } else {
        Vec::new()
    };
    let mut scratch: Vec<f32> = if use_penalty {
        vec![0.0f32; vocab]
    } else {
        Vec::new()
    };

    let prepare_row = |step_index: usize,
                       local_history: &[i32],
                       scratch: &mut Vec<f32>|
     -> Result<()> {
        if use_penalty {
            let row_start = step_index * vocab;
            scratch.copy_from_slice(&all_target_logits[row_start..row_start + vocab]);
            apply_sampling_penalties(scratch, local_history, sampling);
        }
        Ok(())
    };

    if sampling.is_greedy() {
        let mut accepted = 0usize;
        for step_index in 0..drafted_count {
            prepare_row(step_index, &local_history, &mut scratch)?;
            let row = if use_penalty {
                scratch.as_slice()
            } else {
                let row_start = step_index * vocab;
                &all_target_logits[row_start..row_start + vocab]
            };
            let target_token = argmax(row)? as i32;
            if target_token == proposal.tokens[step_index] {
                accepted += 1;
                if use_penalty {
                    local_history.push(target_token);
                }
            } else {
                return Ok((accepted, target_token));
            }
        }
        prepare_row(drafted_count, &local_history, &mut scratch)?;
        let bonus_row = if use_penalty {
            scratch.as_slice()
        } else {
            let bonus_start = drafted_count * vocab;
            &all_target_logits[bonus_start..bonus_start + vocab]
        };
        let bonus_token = argmax(bonus_row)? as i32;
        return Ok((accepted, bonus_token));
    }

    let mut accepted = 0usize;
    for step_index in 0..drafted_count {
        prepare_row(step_index, &local_history, &mut scratch)?;
        let row = if use_penalty {
            scratch.as_slice()
        } else {
            let row_start = step_index * vocab;
            &all_target_logits[row_start..row_start + vocab]
        };
        let target_dist = sampling_sparse(row, sampling)?;
        let drafted_id = proposal.tokens[step_index] as usize;
        if drafted_id >= vocab {
            bail!("Drafted token ID {drafted_id} exceeds vocab {vocab}");
        }
        let uniform: f64 = rng.gen();
        if let Some(ref draft_dists) = proposal.distributions {
            let draft_dist = &draft_dists[step_index];
            let draft_prob = draft_dist.prob_of(drafted_id);
            let target_prob = target_dist.prob_of(drafted_id);
            if uniform * draft_prob < target_prob {
                accepted += 1;
                if use_penalty {
                    local_history.push(drafted_id as i32);
                }
            } else {
                let bonus = sample_residual_sparse(&target_dist, Some(draft_dist), None, rng) as i32;
                return Ok((accepted, bonus));
            }
        } else if uniform < target_dist.prob_of(drafted_id) {
            accepted += 1;
            if use_penalty {
                local_history.push(drafted_id as i32);
            }
        } else {
            let bonus = sample_residual_sparse(&target_dist, None, Some(drafted_id), rng) as i32;
            return Ok((accepted, bonus));
        }
    }
    prepare_row(drafted_count, &local_history, &mut scratch)?;
    let bonus_row = if use_penalty {
        scratch.as_slice()
    } else {
        let bonus_start = drafted_count * vocab;
        &all_target_logits[bonus_start..bonus_start + vocab]
    };
    let bonus_dist = sampling_sparse(bonus_row, sampling)?;
    let bonus_token = bonus_dist.sample(rng) as i32;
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
        let greedy = SamplingParams::default();
        let history = vec![10, 20, 30, 40, 10, 20, 50, 60, 20, 30];
        let proposal = drafter
            .draft(&target, &history, 4, greedy, &mut rng)
            .unwrap();
        assert_eq!(proposal.tokens, vec![40, 10, 20, 50]);
        assert!(proposal.distributions.is_none());

        let no_match = vec![1, 2, 3, 4, 5];
        let empty = drafter
            .draft(&target, &no_match, 4, greedy, &mut rng)
            .unwrap();
        assert!(empty.tokens.is_empty());

        let recent_history = vec![7, 8, 100, 7, 8, 200, 7, 8];
        let recent_prop = drafter
            .draft(&target, &recent_history, 3, greedy, &mut rng)
            .unwrap();
        assert_eq!(recent_prop.tokens, vec![200, 7, 8]);
    }

    #[test]
    fn sparse_sampling_matches_dense_reference() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let logits: Vec<f32> = (0..512).map(|_| rng.gen_range(-8.0f32..8.0f32)).collect();
        for (top_k, top_p) in [(40usize, 0.95f64), (200, 0.9), (0, 0.9), (0, 1.0)] {
            let params = SamplingParams {
                temperature: 0.7,
                top_k,
                top_p,
                repeat_penalty: 1.0,
                ..SamplingParams::default()
            };
            let sparse = sampling_sparse(&logits, params).unwrap().to_dense(logits.len());
            let mut pairs: Vec<(usize, f64)> = logits
                .iter()
                .enumerate()
                .map(|(index, &score)| (index, f64::from(score) / params.temperature))
                .collect();
            pairs.sort_by(|left, right| right.1.total_cmp(&left.1));
            if top_k > 0 && top_k < pairs.len() {
                pairs.truncate(top_k);
            }
            let max_score = pairs[0].1;
            let mut weights: Vec<(usize, f64)> = pairs
                .into_iter()
                .map(|(index, score)| (index, (score - max_score).exp()))
                .collect();
            let sum: f64 = weights.iter().map(|(_, weight)| *weight).sum();
            for entry in &mut weights {
                entry.1 /= sum;
            }
            if top_p < 1.0 {
                let mut cumulative = 0.0;
                let mut keep = 0;
                for &(_, weight) in &weights {
                    cumulative += weight;
                    keep += 1;
                    if cumulative >= top_p {
                        break;
                    }
                }
                weights.truncate(keep.max(1));
                let renorm: f64 = weights.iter().map(|(_, weight)| *weight).sum();
                for entry in &mut weights {
                    entry.1 /= renorm;
                }
            }
            let mut dense = vec![0.0f64; logits.len()];
            for (index, weight) in weights {
                dense[index] = weight;
            }
            let max_diff = sparse
                .iter()
                .zip(dense.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-7, "top_k={top_k} top_p={top_p} max_diff={max_diff}");
        }
    }

    #[test]
    fn adaptive_fallback_pauses_and_recovers() {
        let mut fallback = AdaptiveFallback::new(true);
        fallback.enabled = true;
        assert!(!fallback.should_bypass());
        fallback.record_verify(1);
        fallback.record_verify(0);
        assert!(!fallback.should_bypass());
        fallback.record_verify(1);
        assert!(fallback.should_bypass());
        for _ in 0..24 {
            fallback.consume_bypass_token();
        }
        assert!(!fallback.should_bypass());
        assert_eq!(fallback.total_fallback_tokens, 24);
        fallback.record_verify(4);
        fallback.record_verify(5);
        assert!(!fallback.should_bypass());
    }

    #[test]
    fn greedy_verify_accepts_partial_and_full_proposals() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let greedy = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        let vocab = 4usize;
        let all_logits = vec![
            0.0, 5.0, 0.0, 0.0,
            0.0, 0.0, 5.0, 0.0,
            0.0, 0.0, 0.0, 5.0,
        ];
        let partial = DraftProposal {
            tokens: vec![1, 0],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&partial, &all_logits, vocab, &[], greedy, &mut rng).unwrap(),
            (1, 2)
        );
        let none_accepted = DraftProposal {
            tokens: vec![3, 2],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&none_accepted, &all_logits, vocab, &[], greedy, &mut rng).unwrap(),
            (0, 1)
        );
        let full = DraftProposal {
            tokens: vec![1, 2],
            distributions: None,
        };
        assert_eq!(
            verify_proposal(&full, &all_logits, vocab, &[], greedy, &mut rng).unwrap(),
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
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        let target_probs = sampling_probs(&target_logits, sampling).unwrap();
        let draft_dist = sampling_sparse(&draft_logits, sampling).unwrap();
        let draws = 50_000usize;
        let mut rng = ChaCha8Rng::seed_from_u64(12345);

        let mut all_logits = Vec::with_capacity(target_logits.len() * 2);
        all_logits.extend_from_slice(&target_logits);
        all_logits.extend_from_slice(&target_logits);

        let mut counts_full = [0usize; 4];
        for _ in 0..draws {
            let drafted = draft_dist.sample(&mut rng) as i32;
            let proposal = DraftProposal {
                tokens: vec![drafted],
                distributions: Some(vec![draft_dist.clone()]),
            };
            let (accepted, bonus) =
                verify_proposal(&proposal, &all_logits, 4, &[], sampling, &mut rng).unwrap();
            let emitted = if accepted == 1 { drafted } else { bonus };
            counts_full[emitted as usize] += 1;
        }
        for token_index in 0..4 {
            let empirical = counts_full[token_index] as f64 / draws as f64;
            let error = (empirical - target_probs[token_index]).abs();
            assert!(error < 0.015, "full q token={token_index} err={error}");
        }

        let mut counts_onehot = [0usize; 4];
        for _ in 0..draws {
            let proposal = DraftProposal {
                tokens: vec![1],
                distributions: None,
            };
            let (accepted, bonus) =
                verify_proposal(&proposal, &all_logits, 4, &[], sampling, &mut rng).unwrap();
            let emitted = if accepted == 1 { 1 } else { bonus };
            counts_onehot[emitted as usize] += 1;
        }
        for token_index in 0..4 {
            let empirical = counts_onehot[token_index] as f64 / draws as f64;
            let error = (empirical - target_probs[token_index]).abs();
            assert!(error < 0.015, "one-hot q token={token_index} err={error}");
        }
    }

    #[test]
    fn min_p_and_openai_penalties_behave_as_specified() {
        let logits = vec![4.0f32, 3.0, 0.0, -5.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.1,
            ..SamplingParams::default()
        };
        let dist = sampling_sparse(&logits, params).unwrap();
        assert_eq!(dist.entries.len(), 2);
        assert_eq!(dist.entries[0].0, 0);
        assert_eq!(dist.entries[1].0, 1);

        let mut penalized = vec![2.0f32, 2.0, 2.0];
        let pen_params = SamplingParams {
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..SamplingParams::default()
        };
        apply_sampling_penalties(&mut penalized, &[0, 0, 1], pen_params);
        assert!((penalized[0] - 1.0).abs() < 1e-6);
        assert!((penalized[1] - 1.25).abs() < 1e-6);
        assert!((penalized[2] - 2.0).abs() < 1e-6);
    }
}
