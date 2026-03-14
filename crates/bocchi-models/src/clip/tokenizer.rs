//! CLIP BPE tokenizer.
//!
//! Implements the byte-level BPE tokenizer used by OpenAI's CLIP model.
//! Supports loading vocabulary and merge rules from `vocab.json` and
//! `merges.txt` files (the format shipped with HuggingFace models).
//!
//! When no vocabulary is loaded (via `ClipTokenizer::new()`), a simple
//! hash-based stub is used for testing.

use std::collections::HashMap;
use std::path::Path;

use regex::Regex;

/// Special token ID for `<|startoftext|>`.
pub const SOT_TOKEN: u32 = 49406;

/// Special token ID for `<|endoftext|>`.
pub const EOT_TOKEN: u32 = 49407;

// ---------------------------------------------------------------------------
// Byte ↔ Unicode mapping (OpenAI's bytes_to_unicode)
// ---------------------------------------------------------------------------

/// Build the byte → unicode character mapping.
///
/// This avoids mapping bytes to whitespace/control characters that would
/// break BPE processing. Bytes that are already printable map to themselves;
/// the remaining bytes are mapped to codepoints starting at U+0100.
fn bytes_to_unicode() -> HashMap<u8, char> {
    let mut bs: Vec<u8> = Vec::new();
    // ASCII printable (33..=126), Latin-1 supplement subsets
    bs.extend(b'!'..=b'~'); // 33-126
    bs.extend(0xA1u8..=0xACu8); // 161-172
    bs.extend(0xAEu8..=0xFFu8); // 174-255

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u16..=255 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }

    bs.into_iter()
        .zip(cs.into_iter().map(|c| char::from_u32(c).unwrap()))
        .collect()
}

/// Build the inverse mapping: unicode character → byte.
fn unicode_to_bytes(b2u: &HashMap<u8, char>) -> HashMap<char, u8> {
    b2u.iter().map(|(&b, &c)| (c, b)).collect()
}

// ---------------------------------------------------------------------------
// BPE helpers
// ---------------------------------------------------------------------------

/// Get all adjacent bigram pairs from a word represented as a sequence of tokens.
fn get_pairs(word: &[String]) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for window in word.windows(2) {
        pairs.push((window[0].clone(), window[1].clone()));
    }
    pairs
}

// ---------------------------------------------------------------------------
// ClipTokenizer
// ---------------------------------------------------------------------------

/// CLIP byte-level BPE tokenizer.
///
/// Can operate in two modes:
///
/// 1. **Full BPE mode** — loaded via [`ClipTokenizer::from_files`] or
///    [`ClipTokenizer::from_pretrained`] with a real `vocab.json` and
///    `merges.txt`. This produces the same token IDs as the Python
///    `openai/clip-vit-large-patch14` tokenizer.
///
/// 2. **Stub mode** — created via [`ClipTokenizer::new`] with no vocabulary.
///    Uses a deterministic hash for token ID assignment. Suitable for unit
///    tests only.
pub struct ClipTokenizer {
    max_length: usize,
    /// Token string → ID. Empty in stub mode.
    encoder: HashMap<String, u32>,
    /// BPE merge pair → rank (lower = higher priority).
    bpe_ranks: HashMap<(String, String), usize>,
    /// Byte value → unicode character (OpenAI's bytes_to_unicode).
    byte_encoder: HashMap<u8, char>,
    /// Pre-tokenization regex pattern.
    pat: Regex,
    /// Whether we have a real vocabulary loaded.
    has_vocab: bool,
}

impl ClipTokenizer {
    /// Create a stub tokenizer with no vocabulary (for testing).
    ///
    /// The default maximum sequence length is 77 (CLIP's context length).
    pub fn new() -> Self {
        Self {
            max_length: 77,
            encoder: HashMap::new(),
            bpe_ranks: HashMap::new(),
            byte_encoder: bytes_to_unicode(),
            pat: Self::build_pattern(),
            has_vocab: false,
        }
    }

    /// Create a tokenizer with a custom maximum sequence length (stub mode).
    pub fn with_max_length(max_length: usize) -> Self {
        Self {
            max_length,
            ..Self::new()
        }
    }

    /// Load a tokenizer from `vocab.json` and `merges.txt` files.
    ///
    /// These files are found in HuggingFace model directories (e.g.
    /// `openai/clip-vit-large-patch14`).
    ///
    /// # Arguments
    ///
    /// * `vocab_path` — Path to `vocab.json` (maps token strings to IDs)
    /// * `merges_path` — Path to `merges.txt` (BPE merge rules)
    pub fn from_files(
        vocab_path: impl AsRef<Path>,
        merges_path: impl AsRef<Path>,
    ) -> std::io::Result<Self> {
        // Load vocabulary
        let vocab_data = std::fs::read_to_string(vocab_path)?;
        let encoder: HashMap<String, u32> = serde_json::from_str(&vocab_data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        // Load merges
        let merges_data = std::fs::read_to_string(merges_path)?;
        let mut bpe_ranks = HashMap::new();
        let mut rank = 0usize;
        for line in merges_data.lines() {
            // Skip the header line (starts with "#version")
            if line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 2 {
                bpe_ranks.insert(
                    (parts[0].to_string(), parts[1].to_string()),
                    rank,
                );
                rank += 1;
            }
        }

        Ok(Self {
            max_length: 77,
            encoder,
            bpe_ranks,
            byte_encoder: bytes_to_unicode(),
            pat: Self::build_pattern(),
            has_vocab: true,
        })
    }

    /// Load a tokenizer from a pretrained model directory.
    ///
    /// Expects the directory to contain `vocab.json` and `merges.txt`.
    pub fn from_pretrained(model_dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let dir = model_dir.as_ref();
        Self::from_files(dir.join("vocab.json"), dir.join("merges.txt"))
    }

    /// Build the pre-tokenization regex pattern.
    ///
    /// This is the pattern used by CLIP to split text into pre-tokens
    /// before applying BPE. It handles contractions, words, numbers,
    /// and special tokens.
    fn build_pattern() -> Regex {
        // CLIP's pattern (case-insensitive):
        //   <\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d
        //   |[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
        Regex::new(
            r"(?i)<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
        ).unwrap()
    }

    /// Return the configured maximum sequence length.
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// Whether a real vocabulary is loaded.
    pub fn has_vocab(&self) -> bool {
        self.has_vocab
    }

    /// Vocabulary size (0 in stub mode).
    pub fn vocab_size(&self) -> usize {
        self.encoder.len()
    }

    // -----------------------------------------------------------------------
    // BPE algorithm
    // -----------------------------------------------------------------------

    /// Apply BPE merges to a single word (already converted to byte-level
    /// unicode characters).
    ///
    /// The word should already have `</w>` appended to the last character.
    fn bpe(&self, token: &str) -> Vec<String> {
        if token.len() <= 1 {
            // Single-character tokens still need the </w> suffix
            return vec![format!("{token}</w>")];
        }

        // Split into individual characters, appending </w> to the last one
        let chars: Vec<char> = token.chars().collect();
        let mut word: Vec<String> = chars[..chars.len() - 1]
            .iter()
            .map(|c| c.to_string())
            .collect();
        // Last character gets the </w> suffix
        let mut last = chars[chars.len() - 1].to_string();
        last.push_str("</w>");
        word.push(last);

        loop {
            let pairs = get_pairs(&word);
            if pairs.is_empty() {
                break;
            }

            // Find the pair with the lowest rank (highest priority merge)
            let best = pairs
                .iter()
                .filter_map(|p| {
                    self.bpe_ranks.get(p).map(|&rank| (rank, p.clone()))
                })
                .min_by_key(|&(rank, _)| rank);

            let (_, bigram) = match best {
                Some(b) => b,
                None => break, // No more merges possible
            };

            // Merge all occurrences of the best pair
            let mut new_word: Vec<String> = Vec::new();
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len()
                    && word[i] == bigram.0
                    && word[i + 1] == bigram.1
                {
                    let mut merged = word[i].clone();
                    merged.push_str(&word[i + 1]);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }

            word = new_word;

            if word.len() == 1 {
                break;
            }
        }

        word
    }

    /// Encode text to byte-level unicode string using the byte encoder.
    fn text_to_byte_unicode(&self, text: &str) -> String {
        text.as_bytes()
            .iter()
            .map(|b| self.byte_encoder.get(b).copied().unwrap_or('?'))
            .collect()
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /// Tokenize text into BPE token strings (without converting to IDs).
    ///
    /// Returns an empty vec in stub mode.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        if !self.has_vocab {
            return Vec::new();
        }

        let text = text.to_lowercase();
        let mut bpe_tokens = Vec::new();

        for mat in self.pat.find_iter(&text) {
            let word = mat.as_str();

            // Skip special tokens — they map directly
            if word == "<|startoftext|>" || word == "<|endoftext|>" {
                bpe_tokens.push(word.to_string());
                continue;
            }

            // Convert to byte-level unicode
            let byte_encoded = self.text_to_byte_unicode(word);

            // Apply BPE
            let bpe_result = self.bpe(&byte_encoded);
            bpe_tokens.extend(bpe_result);
        }

        bpe_tokens
    }

    /// Encode a text prompt into a fixed-length token ID sequence.
    ///
    /// The returned vector always has exactly `max_length` elements:
    /// `[SOT, ...token_ids..., EOT, 0, 0, ...]`
    ///
    /// In **full BPE mode** (vocabulary loaded), this produces the same
    /// token IDs as the Python CLIP tokenizer.
    ///
    /// In **stub mode** (no vocabulary), uses a deterministic hash for
    /// token ID assignment.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens = vec![SOT_TOKEN];

        if self.has_vocab {
            // Full BPE tokenization
            let bpe_tokens = self.tokenize(text);
            let capacity = self.max_length.saturating_sub(2);

            for bpe_token in bpe_tokens.into_iter().take(capacity) {
                if let Some(&id) = self.encoder.get(&bpe_token) {
                    tokens.push(id);
                }
                // Unknown tokens are silently dropped (CLIP doesn't have UNK)
            }
        } else {
            // Stub mode: simple whitespace tokenization with hash
            let capacity = self.max_length.saturating_sub(2);
            for word in text.split_whitespace().take(capacity) {
                let hash = word
                    .bytes()
                    .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
                let token_id = (hash % 49405) + 1;
                tokens.push(token_id);
            }
        }

        // Append EOT if there is room
        if tokens.len() < self.max_length {
            tokens.push(EOT_TOKEN);
        }

        // Pad or truncate to max_length (CLIP uses EOT as pad token)
        tokens.resize(self.max_length, EOT_TOKEN);
        tokens
    }

    /// Decode token IDs back to text.
    ///
    /// Only works in full BPE mode. Returns `None` in stub mode.
    pub fn decode(&self, token_ids: &[u32]) -> Option<String> {
        if !self.has_vocab {
            return None;
        }

        let decoder: HashMap<u32, &str> = self
            .encoder
            .iter()
            .map(|(k, &v)| (v, k.as_str()))
            .collect();
        let u2b = unicode_to_bytes(&self.byte_encoder);

        let mut text = String::new();
        for &id in token_ids {
            if id == SOT_TOKEN || id == EOT_TOKEN || id == 0 {
                continue;
            }
            if let Some(&token_str) = decoder.get(&id) {
                // Remove </w> suffix and replace with space
                let cleaned = token_str.replace("</w>", " ");
                // Convert byte-level unicode back to actual bytes
                for c in cleaned.chars() {
                    if let Some(&byte) = u2b.get(&c) {
                        text.push(byte as char);
                    } else {
                        text.push(c);
                    }
                }
            }
        }

        Some(text.trim().to_string())
    }
}

impl Default for ClipTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- Stub mode tests ---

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
        assert!(tokens[2..].iter().all(|&t| t == EOT_TOKEN));
    }

    #[test]
    fn encode_long_string_truncates() {
        let tok = ClipTokenizer::with_max_length(5);
        let tokens = tok.encode("a b c d e f g h");
        assert_eq!(tokens.len(), 5);
        assert_eq!(tokens[0], SOT_TOKEN);
    }

    // --- Byte encoding tests ---

    #[test]
    fn bytes_to_unicode_covers_all_256() {
        let b2u = bytes_to_unicode();
        assert_eq!(b2u.len(), 256);
        // All 256 byte values should be mapped
        for b in 0u8..=255 {
            assert!(b2u.contains_key(&b), "missing mapping for byte {b}");
        }
        // All mapped characters should be unique
        let chars: std::collections::HashSet<char> = b2u.values().copied().collect();
        assert_eq!(chars.len(), 256);
    }

    #[test]
    fn bytes_to_unicode_roundtrip() {
        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes(&b2u);
        for b in 0u8..=255 {
            let c = b2u[&b];
            assert_eq!(u2b[&c], b);
        }
    }

    // --- Pattern tests ---

    #[test]
    fn pattern_matches_words() {
        let pat = ClipTokenizer::build_pattern();
        let matches: Vec<&str> = pat
            .find_iter("hello world")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(matches, vec!["hello", "world"]);
    }

    #[test]
    fn pattern_matches_contractions() {
        let pat = ClipTokenizer::build_pattern();
        let matches: Vec<&str> = pat
            .find_iter("it's a test")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(matches, vec!["it", "'s", "a", "test"]);
    }

    #[test]
    fn pattern_matches_numbers() {
        let pat = ClipTokenizer::build_pattern();
        let matches: Vec<&str> = pat
            .find_iter("test 123")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(matches, vec!["test", "1", "2", "3"]);
    }

    #[test]
    fn pattern_matches_special_tokens() {
        let pat = ClipTokenizer::build_pattern();
        let matches: Vec<&str> = pat
            .find_iter("<|startoftext|>hello<|endoftext|>")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(
            matches,
            vec!["<|startoftext|>", "hello", "<|endoftext|>"]
        );
    }

    // --- BPE tests ---

    #[test]
    fn get_pairs_basic() {
        let word = vec!["a".into(), "b".into(), "c".into()];
        let pairs = get_pairs(&word);
        assert_eq!(
            pairs,
            vec![
                ("a".to_string(), "b".to_string()),
                ("b".to_string(), "c".to_string()),
            ]
        );
    }

    #[test]
    fn get_pairs_single() {
        let word = vec!["a".into()];
        let pairs = get_pairs(&word);
        assert!(pairs.is_empty());
    }

    #[test]
    fn bpe_no_merges() {
        // With no merges loaded, BPE should just split into characters + </w>
        let tok = ClipTokenizer::new();
        let result = tok.bpe("hi");
        assert_eq!(result, vec!["h", "i</w>"]);
    }

    #[test]
    fn stub_not_has_vocab() {
        let tok = ClipTokenizer::new();
        assert!(!tok.has_vocab());
        assert_eq!(tok.vocab_size(), 0);
    }

    #[test]
    fn stub_decode_returns_none() {
        let tok = ClipTokenizer::new();
        assert!(tok.decode(&[SOT_TOKEN, 1, 2, EOT_TOKEN]).is_none());
    }

    // --- from_files test (creates temp files) ---

    #[test]
    fn from_files_loads_vocab_and_merges() {
        use std::io::Write;

        let dir = std::env::temp_dir().join("bocchi_tokenizer_test");
        std::fs::create_dir_all(&dir).unwrap();

        // Write a minimal vocab.json
        let vocab_path = dir.join("vocab.json");
        let mut vocab_file = std::fs::File::create(&vocab_path).unwrap();
        // Minimal vocab: byte-level chars + a few merges + special tokens
        let mut vocab = HashMap::new();
        let b2u = bytes_to_unicode();
        for (i, b) in (b'a'..=b'z').enumerate() {
            let c = b2u[&b];
            vocab.insert(c.to_string(), i as u32);
        }
        // Add </w> suffixed versions
        for (i, b) in (b'a'..=b'z').enumerate() {
            let c = b2u[&b];
            vocab.insert(format!("{c}</w>"), (26 + i) as u32);
        }
        // Add a merged token
        let h = b2u[&b'h'];
        let i_char = b2u[&b'i'];
        vocab.insert(format!("{h}{i_char}"), 52);
        vocab.insert(format!("{h}{i_char}</w>"), 53);
        // Special tokens
        vocab.insert("<|startoftext|>".to_string(), SOT_TOKEN);
        vocab.insert("<|endoftext|>".to_string(), EOT_TOKEN);
        write!(vocab_file, "{}", serde_json::to_string(&vocab).unwrap()).unwrap();

        // Write merges
        let merges_path = dir.join("merges.txt");
        let mut merges_file = std::fs::File::create(&merges_path).unwrap();
        writeln!(merges_file, "#version: 0.2").unwrap();
        // The word "hi" becomes ["h", "i</w>"] in BPE, so the merge
        // pair is ("h", "i</w>").
        writeln!(merges_file, "{h} {i_char}</w>").unwrap();

        // Load tokenizer
        let tok = ClipTokenizer::from_files(&vocab_path, &merges_path).unwrap();
        assert!(tok.has_vocab());
        assert!(tok.vocab_size() > 0);

        // Tokenize "hi" → should merge h+i
        let bpe_result = tok.tokenize("hi");
        // "hi" lowercased → "hi" → byte encode → merge h+i → "hi</w>"
        assert!(
            bpe_result.contains(&format!("{h}{i_char}</w>")),
            "expected merged token, got {bpe_result:?}"
        );

        // Encode should produce valid token IDs
        let encoded = tok.encode("hi");
        assert_eq!(encoded.len(), 77);
        assert_eq!(encoded[0], SOT_TOKEN);
        // The merged "hi</w>" should map to ID 53
        assert_eq!(encoded[1], 53);
        assert_eq!(encoded[2], EOT_TOKEN);

        // Cleanup
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_pretrained_convenience() {
        use std::io::Write;

        let dir = std::env::temp_dir().join("bocchi_tokenizer_pretrained_test");
        std::fs::create_dir_all(&dir).unwrap();

        let mut vocab_file = std::fs::File::create(dir.join("vocab.json")).unwrap();
        write!(vocab_file, "{{}}").unwrap();
        let mut merges_file = std::fs::File::create(dir.join("merges.txt")).unwrap();
        writeln!(merges_file, "#version: 0.2").unwrap();

        let tok = ClipTokenizer::from_pretrained(&dir).unwrap();
        assert!(tok.has_vocab());
        assert_eq!(tok.vocab_size(), 0); // empty vocab is technically "loaded"

        let _ = std::fs::remove_dir_all(&dir);
    }
}
