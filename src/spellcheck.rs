use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use directories::BaseDirs;
use regex::Regex;
use spellbook::Dictionary;
use unicode_normalization::UnicodeNormalization;

pub fn strip_accents(text: &str) -> String {
    text.nfd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .collect()
}

pub fn get_user_dictionary_path() -> PathBuf {
    if let Some(dirs) = BaseDirs::new() {
        let dir = dirs.config_dir().join("AntiText");
        let _ = std::fs::create_dir_all(&dir);
        return dir.join("user_dictionary.txt");
    }
    PathBuf::from("user_dictionary.txt")
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out: String = first.to_uppercase().collect();
            out.push_str(&chars.as_str().to_lowercase());
            out
        }
    }
}

fn preserve_case(suggestion: &str, original: &str) -> String {
    if original.is_empty() {
        return suggestion.to_string();
    }
    let char_count = original.chars().count();
    let is_all_upper = original
        .chars()
        .all(|c| !c.is_alphabetic() || c.is_uppercase());
    if is_all_upper && char_count > 1 {
        return suggestion.to_uppercase();
    }
    let mut chars = original.chars();
    if let Some(first) = chars.next()
        && first.is_uppercase()
        && chars.all(|c| !c.is_alphabetic() || c.is_lowercase())
    {
        return capitalize_first(suggestion);
    }
    suggestion.to_string()
}

fn is_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'á'
            | 'à'
            | 'â'
            | 'ã'
            | 'é'
            | 'ê'
            | 'í'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ú'
            | 'ü'
            | 'A'
            | 'E'
            | 'I'
            | 'O'
            | 'U'
            | 'Á'
            | 'À'
            | 'Â'
            | 'Ã'
            | 'É'
            | 'Ê'
            | 'Í'
            | 'Ó'
            | 'Ô'
            | 'Õ'
            | 'Ú'
            | 'Ü'
    )
}

fn diacritic_subs(c: char) -> Option<&'static [char]> {
    match c {
        'a' => Some(&['á', 'à', 'â', 'ã']),
        'e' => Some(&['é', 'ê']),
        'i' => Some(&['í']),
        'o' => Some(&['ó', 'ô', 'õ']),
        'u' => Some(&['ú', 'ü']),
        'c' => Some(&['ç']),
        _ => None,
    }
}

fn is_ocr_confusion_pair(a: char, b: char) -> bool {
    matches!(
        (a, b),
        ('c', 'ç')
            | ('ç', 'c')
            | ('i', 'l')
            | ('l', 'i')
            | ('o', '0')
            | ('0', 'o')
            | ('e', 'c')
            | ('c', 'e')
            | ('a', 'á')
            | ('a', 'ã')
            | ('a', 'â')
            | ('a', 'à')
            | ('e', 'é')
            | ('e', 'ê')
            | ('i', 'í')
            | ('o', 'ó')
            | ('o', 'ô')
            | ('o', 'õ')
            | ('u', 'ú')
    )
}

fn damerau_or_ocr_close(a: &str, b: &str) -> bool {
    if a == b || strip_accents(a) == strip_accents(b) {
        return true;
    }
    let norm_a = a.replace("rn", "m").replace("cl", "d");
    let norm_b = b.replace("rn", "m").replace("cl", "d");
    if strip_accents(&norm_a) == strip_accents(&norm_b) {
        return true;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len() == bc.len() {
        let diffs: Vec<(char, char)> = ac
            .iter()
            .copied()
            .zip(bc.iter().copied())
            .filter(|(ca, cb)| ca != cb)
            .collect();
        if diffs.len() == 1 {
            let (ca, cb) = diffs[0];
            if is_ocr_confusion_pair(ca, cb)
                || strip_accents(&ca.to_string()) == strip_accents(&cb.to_string())
            {
                return true;
            }
        }
    }
    false
}

pub struct PortugueseSpellChecker {
    dict: Dictionary,
    accent_index: HashMap<String, Vec<String>>,
    extra_words: HashSet<String>,
    user_dict_path: PathBuf,
    user_words: Mutex<HashSet<String>>,
    lookup_cache: Mutex<HashMap<String, bool>>,
    skip_patterns: Vec<Regex>,
    word_re: Regex,
    roman_re: Regex,
    chemical_re: Regex,
}

impl PortugueseSpellChecker {
    pub fn load(assets_dir: &Path, user_dict_path: Option<PathBuf>) -> Result<Self> {
        let dic_dir = assets_dir.join("dictionaries");
        let aff_path = dic_dir.join("pt_BR.aff");
        let dic_path = dic_dir.join("pt_BR.dic");
        let extra_path = dic_dir.join("extra_pt_br.txt");

        let aff_raw = std::fs::read_to_string(&aff_path)
            .with_context(|| format!("Falha ao ler {}", aff_path.display()))?;
        let dic_raw = std::fs::read_to_string(&dic_path)
            .with_context(|| format!("Falha ao ler {}", dic_path.display()))?;

        let aff = aff_raw.trim_start_matches('\u{feff}');
        let dic = dic_raw.trim_start_matches('\u{feff}');

        let dict = Dictionary::new(aff, dic)
            .map_err(|e| anyhow::anyhow!("Falha ao carregar dicionário VERO: {e}"))?;

        let mut accent_index: HashMap<String, Vec<String>> = HashMap::new();
        for (idx, line) in dic.lines().enumerate() {
            if idx == 0 && line.trim().chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let stem = line.trim().split('/').next().unwrap_or("").trim();
            if stem.is_empty() {
                continue;
            }
            let lower = stem.to_lowercase();
            let stripped = strip_accents(&lower);
            if stripped != lower {
                let bucket = accent_index.entry(stripped).or_default();
                if !bucket.iter().any(|s| s == stem) {
                    bucket.push(stem.to_string());
                }
            }
        }

        let mut extra_words = HashSet::new();
        if extra_path.exists()
            && let Ok(extra_raw) = std::fs::read_to_string(&extra_path)
        {
            for line in extra_raw.lines() {
                let t = line.trim();
                if !t.is_empty() && !t.starts_with('#') {
                    extra_words.insert(t.to_lowercase());
                }
            }
        }

        let resolved_user_path = user_dict_path.unwrap_or_else(get_user_dictionary_path);
        let mut user_words = HashSet::new();
        if resolved_user_path.exists()
            && let Ok(u_raw) = std::fs::read_to_string(&resolved_user_path)
        {
            for line in u_raw.lines() {
                let t = line.trim();
                if !t.is_empty() && !t.starts_with('#') {
                    user_words.insert(t.to_lowercase());
                }
            }
        }

        let skip_patterns = vec![
            Regex::new(r"(?i)https?://\S+")?,
            Regex::new(r"(?i)\bwww\.\S+")?,
            Regex::new(r"(?i)\b[a-z0-9._-]+\.(?:com\.br|com|org\.br|org|net\.br|net|gov\.br|edu\.br|io|app|br)\b(?:/\S*)?")?,
            Regex::new(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")?,
            Regex::new(r"(?:^|[^a-zA-Z0-9_])[@#][A-Za-zÀ-ÖØ-öø-ÿ0-9_.-]+")?,
            Regex::new(r"(?:R|US)\$\s*\d+(?:[.,]\d+)?")?,
            Regex::new(r"(?i)\b\d+(?:[.,]\d+)?\s*[x×]\s*\d+(?:[.,]\d+)?(?:\s*(?:mm|cm|m|px))?\b")?,
            Regex::new(r"(?i)\b\d+\s*h(?:\d{1,2})?\b")?,
            Regex::new(r"(?i)\b\d+(?:[.,]\d+)?\s*(?:ml|cl|dl|l|mg|g|kg|mm|cm|m|km|kb|mb|gb|tb|x|k|%|º|ª|°)\b")?,
            Regex::new(r"\b[A-Z]{2,4}-\d[\w-]*\b")?,
        ];

        let word_re = Regex::new(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ]+)*")?;
        let roman_re = Regex::new(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")?;
        let chemical_re = Regex::new(r"^([A-Z][a-z]?){2,4}$")?;

        Ok(Self {
            dict,
            accent_index,
            extra_words,
            user_dict_path: resolved_user_path,
            user_words: Mutex::new(user_words),
            lookup_cache: Mutex::new(HashMap::new()),
            skip_patterns,
            word_re,
            roman_re,
            chemical_re,
        })
    }

    pub fn get_user_words(&self) -> Vec<String> {
        let mut list: Vec<String> = self
            .user_words
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        list.sort();
        list
    }

    pub fn add_user_word(&self, word: &str) {
        let clean = word.trim();
        if clean.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.user_words.lock() {
            guard.insert(clean.to_lowercase());
            self.save_user_words(&guard);
        }
        if let Ok(mut cache) = self.lookup_cache.lock() {
            cache.clear();
        }
    }

    pub fn remove_user_word(&self, word: &str) {
        let clean = word.trim().to_lowercase();
        if clean.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.user_words.lock() {
            guard.remove(&clean);
            self.save_user_words(&guard);
        }
        if let Ok(mut cache) = self.lookup_cache.lock() {
            cache.clear();
        }
    }

    fn save_user_words(&self, words: &HashSet<String>) {
        if let Some(parent) = self.user_dict_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut sorted: Vec<&String> = words.iter().collect();
        sorted.sort();
        let mut content = sorted
            .into_iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if !content.is_empty() {
            content.push('\n');
        }
        let _ = std::fs::write(&self.user_dict_path, content);
    }

    /// Extract spellcheck-worthy Portuguese words with exact byte spans inside `line_text`.
    pub fn extract_candidate_words(&self, line_text: &str) -> Vec<(String, usize, usize)> {
        if line_text.is_empty() {
            return Vec::new();
        }

        let n = line_text.len();
        let mut masked = vec![false; n];
        for pat in &self.skip_patterns {
            for m in pat.find_iter(line_text) {
                for b in m.start()..m.end() {
                    masked[b] = true;
                }
            }
        }

        let bytes = line_text.as_bytes();
        let mut out = Vec::new();

        for m in self.word_re.find_iter(line_text) {
            let start = m.start();
            let end = m.end();
            if masked[start..end].iter().any(|&v| v) {
                continue;
            }

            let word = m.as_str();
            let char_len = word.chars().count();
            if char_len <= 1 {
                continue;
            }

            let all_upper = word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
            if all_upper && char_len <= 6 && self.roman_re.is_match(word) {
                continue;
            }

            // Skip short all-uppercase pure-consonant acronyms (CPF, CNPJ, RGB, DSD, GLB, etc.)
            if all_upper && (2..=4).contains(&char_len) && !word.chars().any(is_vowel) {
                continue;
            }

            // Skip dashed-border OCR artifacts consisting solely of vertical strokes (Il, ii, ll)
            if char_len <= 3 && word.chars().all(|c| matches!(c, 'I' | 'l' | 'i')) {
                continue;
            }

            // Skip chemical alloy symbols like FeCr, FeSi, FeSiMn
            if self.chemical_re.is_match(word) && word.chars().any(|c| c.is_lowercase()) {
                continue;
            }

            // Skip words directly attached to digits (e.g., FP3, S1, S5)
            let left_digit = start > 0 && bytes[start - 1].is_ascii_digit();
            let right_digit = end < n && bytes[end].is_ascii_digit();
            if left_digit || right_digit {
                continue;
            }

            out.push((word.to_string(), start, end));
        }

        out
    }

    pub fn is_valid(&self, word: &str) -> bool {
        if word.is_empty() {
            return true;
        }
        if let Ok(cache) = self.lookup_cache.lock()
            && let Some(&cached) = cache.get(word)
        {
            return cached;
        }

        let lower = word.to_lowercase();
        let mut valid = self.extra_words.contains(&lower);
        if !valid
            && let Ok(guard) = self.user_words.lock()
            && guard.contains(&lower)
        {
            valid = true;
        }

        if !valid {
            if self.dict.check(word) {
                valid = true;
            } else {
                let is_upper = word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
                let is_title = {
                    let mut ch = word.chars();
                    ch.next().is_some_and(|c| c.is_uppercase())
                        && ch.all(|c| !c.is_alphabetic() || c.is_lowercase())
                };
                if (is_upper || is_title)
                    && (self.dict.check(&lower) || self.dict.check(&capitalize_first(word)))
                {
                    valid = true;
                }
            }
        }

        if let Ok(mut cache) = self.lookup_cache.lock() {
            cache.insert(word.to_string(), valid);
        }
        valid
    }

    fn diacritic_candidates(&self, word_lower: &str) -> Vec<String> {
        let chars: Vec<char> = word_lower.chars().collect();
        let mut found = Vec::new();
        let mut seen = HashSet::new();
        let mut one_char_variants = Vec::new();

        for (i, &ch) in chars.iter().enumerate() {
            if let Some(subs) = diacritic_subs(ch) {
                for &rep in subs {
                    let mut cand_chars = chars.clone();
                    cand_chars[i] = rep;
                    let cand: String = cand_chars.iter().collect();
                    if self.dict.check(&cand) && seen.insert(cand.clone()) {
                        found.push(cand.clone());
                    }
                    one_char_variants.push(cand_chars);
                }
            }
        }

        if chars.len() <= 22 {
            for base in &one_char_variants {
                for (i, &ch) in base.iter().enumerate() {
                    if let Some(subs) = diacritic_subs(ch) {
                        for &rep in subs {
                            let mut cand_chars = base.clone();
                            cand_chars[i] = rep;
                            let cand: String = cand_chars.iter().collect();
                            if self.dict.check(&cand) && seen.insert(cand.clone()) {
                                found.push(cand);
                                if found.len() >= 5 {
                                    return found;
                                }
                            }
                        }
                    }
                }
            }
        }

        found
    }

    pub fn suggest(&self, word: &str, limit: usize) -> Vec<String> {
        let lower = word.to_lowercase();
        let stripped = strip_accents(&lower);

        let mut candidates = Vec::new();
        let mut seen = HashSet::new();

        if let Some(stems) = self.accent_index.get(&stripped) {
            for stem in stems {
                if self.dict.check(stem) || self.dict.check(&stem.to_lowercase()) {
                    push_suggestion(&mut candidates, &mut seen, stem, word, &lower);
                }
                if candidates.len() >= limit {
                    return candidates;
                }
            }
        }

        for cand in self.diacritic_candidates(&lower) {
            push_suggestion(&mut candidates, &mut seen, &cand, word, &lower);
            if candidates.len() >= limit {
                return candidates;
            }
        }

        if !candidates.is_empty() {
            candidates.truncate(limit);
            return candidates;
        }

        let is_all_upper = word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
        let query = if is_all_upper { lower.as_str() } else { word };
        let mut raw_sug = Vec::new();
        self.dict.suggest(query, &mut raw_sug);
        let mut fallback_spaced = Vec::new();
        for s in raw_sug {
            if s.contains(' ') {
                fallback_spaced.push(s);
            } else {
                push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                if candidates.len() >= limit {
                    break;
                }
            }
        }

        if candidates.is_empty() && query != lower {
            let mut raw_sug_low = Vec::new();
            self.dict.suggest(&lower, &mut raw_sug_low);
            for s in raw_sug_low {
                if s.contains(' ') {
                    fallback_spaced.push(s);
                } else {
                    push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                    if candidates.len() >= limit {
                        break;
                    }
                }
            }
        }

        // Try 1-diacritic substitutions + Hunspell suggest for double errors (e.g. "impresindivel" -> "imprescindível")
        if candidates.is_empty() && lower.chars().count() <= 22 {
            let chars: Vec<char> = lower.chars().collect();
            let mut pool: Vec<String> = Vec::new();
            let mut pool_seen: HashSet<String> = HashSet::new();
            for (i, &ch) in chars.iter().enumerate() {
                if let Some(subs) = diacritic_subs(ch) {
                    for &rep in subs {
                        let mut v = chars.clone();
                        v[i] = rep;
                        let variant: String = v.iter().collect();
                        let mut var_sug = Vec::new();
                        self.dict.suggest(&variant, &mut var_sug);
                        for s in var_sug {
                            if !s.contains(' ') {
                                let sl = s.to_lowercase();
                                if sl != lower && pool_seen.insert(sl) {
                                    pool.push(s);
                                }
                            }
                        }
                    }
                }
            }
            let stripped_orig = strip_accents(&lower);
            pool.sort_by_key(|s| {
                let sl = s.to_lowercase();
                (
                    levenshtein(&strip_accents(&sl), &stripped_orig),
                    levenshtein(&sl, &lower),
                )
            });
            for s in pool {
                push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                if candidates.len() >= limit {
                    return candidates;
                }
            }
        }

        if candidates.is_empty() {
            for s in fallback_spaced {
                push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                if candidates.len() >= limit {
                    break;
                }
            }
        }

        candidates.truncate(limit);
        candidates
    }

    pub fn is_ocr_accent_or_glyph_fix(&self, orig_word: &str, reread_word: &str) -> bool {
        if reread_word.is_empty() || !self.is_valid(reread_word) {
            return false;
        }
        damerau_or_ocr_close(&orig_word.to_lowercase(), &reread_word.to_lowercase())
    }

    /// Score how plausible `line_text` is as upright Portuguese/measurement text versus upside-down OCR gibberish.
    pub fn orientation_plausibility(&self, line_text: &str) -> f32 {
        let has_skip_match = self.skip_patterns.iter().any(|re| re.is_match(line_text));
        let cands = self.extract_candidate_words(line_text);

        if cands.is_empty() {
            if has_skip_match || line_text.chars().any(|c| c.is_ascii_digit()) {
                return 0.45;
            }
            if line_text.chars().any(|c| c.is_alphabetic()) {
                return 0.30;
            }
            return 0.0;
        }

        let mut valid = 0usize;
        let mut near_pt = 0usize;
        let mut invalid = 0usize;

        for (word, _, _) in &cands {
            if self.is_valid(word) {
                valid += 1;
            } else if self
                .accent_index
                .contains_key(&strip_accents(&word.to_lowercase()))
            {
                near_pt += 1;
            } else {
                invalid += 1;
            }
        }

        let n = cands.len() as f32;
        let mut score =
            0.55 * (valid as f32 / n) + 0.30 * (near_pt as f32 / n) - 0.35 * (invalid as f32 / n);

        let has_artifact = line_text.split_whitespace().any(|tok| {
            let chars: Vec<char> = tok.chars().collect();
            if chars.len() < 2 {
                return false;
            }
            let alpha_trimmed = tok.trim_matches(|c: char| !c.is_alphabetic());
            let mixed_case = chars
                .windows(2)
                .any(|w| w[0].is_lowercase() && w[1].is_uppercase())
                && !alpha_trimmed.is_empty()
                && !self.is_valid(alpha_trimmed);
            let digit_in_word = chars.len() >= 4
                && chars.iter().any(|c| c.is_ascii_digit())
                && chars.iter().filter(|c| c.is_alphabetic()).count() >= 2
                && !has_skip_match;
            mixed_case || digit_in_word
        });

        if has_artifact {
            score -= 0.15;
        }

        score
    }
}

fn push_suggestion(
    candidates: &mut Vec<String>,
    seen: &mut HashSet<String>,
    cand: &str,
    original: &str,
    orig_lower: &str,
) {
    let cl = cand.to_lowercase();
    if cl != orig_lower && seen.insert(cl) {
        candidates.push(preserve_case(cand, original));
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}
