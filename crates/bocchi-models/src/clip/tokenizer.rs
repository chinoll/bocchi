//! Minimal CLIP tokenizer stub.
//!
//! Provides a placeholder tokenizer that produces fixed-length token sequences
//! suitable for the CLIP text encoder.  Real BPE tokenization can be added
//! later (e.g. via the `tokenizers` crate).

/// Special token ID for Start-Of-Text.
pub const SOT_TOKEN: u32 = 49406;

/// Special token ID for End-Of-Text.
pub const EOT_TOKEN: u32 = 49407;

/// Stub CLIP tokenizer.
///
/// In a full implementation this would hold the BPE vocabulary and merges
/// table.  For now it performs simple whitespace splitting with a trivial
/// hash-based token ID assignment.
pub struct ClipTokenizer {
    max_length: usize,
}

impl ClipTokenizer {
    /// Create a new tokenizer with the default maximum sequence length of 77.
    pub fn new() -> Self {
        Self { max_length: 77 }
    }

    /// Create a tokenizer with a custom maximum sequence length.
    pub fn with_max_length(max_length: usize) -> Self {
        Self { max_length }
    }

    /// Return the configured maximum sequence length.
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// Encode a text prompt into a fixed-length token ID sequence.
    ///
    /// The returned vector always has exactly `max_length` elements:
    /// `[SOT, ...token_ids..., EOT, 0, 0, ...]`
    ///
    /// This is a **placeholder** implementation that performs simple whitespace
    /// tokenization with a deterministic hash for token ID assignment.  It does
    /// not implement true BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens = vec![SOT_TOKEN];

        // Simple whitespace tokenization with a cheap hash for each word.
        let capacity = self.max_length.saturating_sub(2); // room for SOT + EOT
        for word in text.split_whitespace().take(capacity) {
            // Deterministic but crude mapping into the vocab range [1, 49405].
            let hash = word
                .bytes()
                .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
            let token_id = (hash % 49405) + 1; // avoid 0 (padding) and special tokens
            tokens.push(token_id);
        }

        // Append EOT if there is room.
        if tokens.len() < self.max_length {
            tokens.push(EOT_TOKEN);
        }

        // Pad or truncate to max_length.
        tokens.resize(self.max_length, 0);
        tokens
    }
}

impl Default for ClipTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_returns_correct_length() {
        let tok = ClipTokenizer::new();
        let tokens = tok.encode("a cat sitting on a mat");
        assert_eq!(tokens.len(), 77);
    }

    #[test]
    fn encode_starts_with_sot_and_has_eot() {
        let tok = ClipTokenizer::new();
        let tokens = tok.encode("hello world");
        assert_eq!(tokens[0], SOT_TOKEN);
        // SOT + 2 words + EOT = index 3 should be EOT
        assert_eq!(tokens[3], EOT_TOKEN);
    }

    #[test]
    fn encode_empty_string() {
        let tok = ClipTokenizer::new();
        let tokens = tok.encode("");
        assert_eq!(tokens.len(), 77);
        assert_eq!(tokens[0], SOT_TOKEN);
        assert_eq!(tokens[1], EOT_TOKEN);
        // Rest should be padding zeros
        assert!(tokens[2..].iter().all(|&t| t == 0));
    }

    #[test]
    fn encode_long_string_truncates() {
        let tok = ClipTokenizer::with_max_length(5);
        // More words than capacity (5 - 2 = 3 word slots)
        let tokens = tok.encode("a b c d e f g h");
        assert_eq!(tokens.len(), 5);
        assert_eq!(tokens[0], SOT_TOKEN);
    }
}
