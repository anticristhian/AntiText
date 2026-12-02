use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use anyhow::{Context, Result};
use directories::BaseDirs;
use regex::Regex;
use spellbook::Dictionary;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpellLanguage {
    #[default]
    PtBr,
    EnUs,
    Both,
}

impl SpellLanguage {
    pub fn label(self) -> &'static str {
        match self {
            Self::PtBr => "PT-BR",
            Self::EnUs => "EN-US",
            Self::Both => "PT-BR + EN-US",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::PtBr => "português",
            Self::EnUs => "inglês",
            Self::Both => "português e inglês",
        }
    }

    pub fn includes_pt(self) -> bool {
        matches!(self, Self::PtBr | Self::Both)
    }

    pub fn includes_en(self) -> bool {
        matches!(self, Self::EnUs | Self::Both)
    }

    pub fn parse_cli(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "pt" | "pt-br" | "pt_br" | "ptbr" | "portugues" | "português" => Some(Self::PtBr),
            "en" | "en-us" | "en_us" | "enus" | "english" | "ingles" | "inglês" => Some(Self::EnUs),
            "both" | "ambos" | "pt+en" | "en+pt" | "all" => Some(Self::Both),
            _ => None,
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            Self::PtBr => 0,
            Self::EnUs => 1,
            Self::Both => 2,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EnUs,
            2 => Self::Both,
            _ => Self::PtBr,
        }
    }
}

pub fn strip_accents(text: &str) -> String {
    text.nfd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .collect()
}

fn normalize_apostrophes(text: &str) -> String {
    if text.contains('’') {
        text.replace('’', "'")
    } else {
        text.to_string()
    }
}

fn is_element_symbol(sym: &str) -> bool {
    matches!(
        sym,
        "H" | "He"
            | "Li"
            | "Be"
            | "B"
            | "C"
            | "N"
            | "O"
            | "F"
            | "Ne"
            | "Na"
            | "Mg"
            | "Al"
            | "Si"
            | "P"
            | "S"
            | "Cl"
            | "Ar"
            | "K"
            | "Ca"
            | "Sc"
            | "Ti"
            | "V"
            | "Cr"
            | "Mn"
            | "Fe"
            | "Co"
            | "Ni"
            | "Cu"
            | "Zn"
            | "Ga"
            | "Ge"
            | "As"
            | "Se"
            | "Br"
            | "Kr"
            | "Rb"
            | "Sr"
            | "Y"
            | "Zr"
            | "Nb"
            | "Mo"
            | "Tc"
            | "Ru"
            | "Rh"
            | "Pd"
            | "Ag"
            | "Cd"
            | "In"
            | "Sn"
            | "Sb"
            | "Te"
            | "I"
            | "Xe"
            | "Cs"
            | "Ba"
            | "La"
            | "Ce"
            | "Pr"
            | "Nd"
            | "Pm"
            | "Sm"
            | "Eu"
            | "Gd"
            | "Tb"
            | "Dy"
            | "Ho"
            | "Er"
            | "Tm"
            | "Yb"
            | "Lu"
            | "Hf"
            | "Ta"
            | "W"
            | "Re"
            | "Os"
            | "Ir"
            | "Pt"
            | "Au"
            | "Hg"
            | "Tl"
            | "Pb"
            | "Bi"
            | "Po"
            | "At"
            | "Rn"
            | "Fr"
            | "Ra"
            | "Ac"
            | "Th"
            | "Pa"
            | "U"
            | "Np"
            | "Pu"
            | "Am"
            | "Cm"
            | "Bk"
            | "Cf"
            | "Es"
            | "Fm"
            | "Md"
            | "No"
            | "Lr"
            | "Rf"
            | "Db"
            | "Sg"
            | "Bh"
            | "Hs"
            | "Mt"
            | "Ds"
            | "Rg"
            | "Cn"
            | "Nh"
            | "Fl"
            | "Mc"
            | "Lv"
            | "Ts"
            | "Og"
    )
}

fn is_one_char_word(lower: &str, lang: SpellLanguage) -> bool {
    (lang.includes_pt() && matches!(lower, "a" | "e" | "o" | "à" | "é"))
        || (lang.includes_en() && matches!(lower, "a" | "i"))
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
    en_dict: Dictionary,
    language: AtomicU8,
    accent_index: HashMap<String, Vec<String>>,
    extra_words: HashSet<String>,
    extra_en_words: HashSet<String>,
    user_dict_path: PathBuf,
    user_words: Mutex<HashSet<String>>,
    lookup_cache: Mutex<HashMap<String, bool>>,
    suggest_cache: Mutex<HashMap<(String, usize), Vec<String>>>,
    skip_patterns: Vec<Regex>,
    word_re: Regex,
    roman_re: Regex,
}

impl PortugueseSpellChecker {
    pub fn load(assets_dir: &Path, user_dict_path: Option<PathBuf>) -> Result<Self> {
        let dic_dir = assets_dir.join("dictionaries");
        let aff_path = dic_dir.join("pt_BR.aff");
        let dic_path = dic_dir.join("pt_BR.dic");
        let extra_path = dic_dir.join("extra_pt_br.txt");
        let en_aff_path = dic_dir.join("en_US.aff");
        let en_dic_path = dic_dir.join("en_US.dic");
        let extra_en_path = dic_dir.join("extra_en_us.txt");

        let aff_raw = std::fs::read_to_string(&aff_path)
            .with_context(|| format!("Falha ao ler {}", aff_path.display()))?;
        let dic_raw = std::fs::read_to_string(&dic_path)
            .with_context(|| format!("Falha ao ler {}", dic_path.display()))?;

        let aff = aff_raw.trim_start_matches('\u{feff}');
        let dic = dic_raw.trim_start_matches('\u{feff}');

        let dict = Dictionary::new(aff, dic)
            .map_err(|e| anyhow::anyhow!("Falha ao carregar dicionário VERO: {e}"))?;

        let en_aff_raw = std::fs::read_to_string(&en_aff_path)
            .with_context(|| format!("Falha ao ler {}", en_aff_path.display()))?;
        let en_dic_raw = std::fs::read_to_string(&en_dic_path)
            .with_context(|| format!("Falha ao ler {}", en_dic_path.display()))?;

        let en_aff = en_aff_raw.trim_start_matches('\u{feff}');
        let en_dic = en_dic_raw.trim_start_matches('\u{feff}');

        let en_dict = Dictionary::new(en_aff, en_dic)
            .map_err(|e| anyhow::anyhow!("Falha ao carregar dicionário EN-US: {e}"))?;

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
                    extra_words.insert(normalize_apostrophes(t).to_lowercase());
                }
            }
        }

        let mut extra_en_words = HashSet::new();
        if extra_en_path.exists()
            && let Ok(extra_en_raw) = std::fs::read_to_string(&extra_en_path)
        {
            for line in extra_en_raw.lines() {
                let t = line.trim();
                if !t.is_empty() && !t.starts_with('#') {
                    extra_en_words.insert(normalize_apostrophes(t).to_lowercase());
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
                    user_words.insert(normalize_apostrophes(t).to_lowercase());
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
            Regex::new(r"(?i)\b\d+(?:[.,]\d+)?\s*(?:ml|cl|dl|l|mg|g|kg|mm|cm|m|km|kb|mb|gb|tb|oz|lb|lbs|ft|mi|mph|am|pm|x|k|%|º|ª|°)\b")?,
            Regex::new(r"\b[A-Z]{2,4}-\d[\w-]*\b")?,
        ];

        let word_re = Regex::new(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'’][A-Za-zÀ-ÖØ-öø-ÿ]+)*")?;
        let roman_re = Regex::new(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")?;

        Ok(Self {
            dict,
            en_dict,
            language: AtomicU8::new(SpellLanguage::PtBr.to_u8()),
            accent_index,
            extra_words,
            extra_en_words,
            user_dict_path: resolved_user_path,
            user_words: Mutex::new(user_words),
            lookup_cache: Mutex::new(HashMap::new()),
            suggest_cache: Mutex::new(HashMap::new()),
            skip_patterns,
            word_re,
            roman_re,
        })
    }

    pub fn language(&self) -> SpellLanguage {
        SpellLanguage::from_u8(self.language.load(Ordering::Relaxed))
    }

    pub fn set_language(&self, lang: SpellLanguage) {
        let prev = self.language.swap(lang.to_u8(), Ordering::Relaxed);
        if prev != lang.to_u8() {
            if let Ok(mut cache) = self.lookup_cache.lock() {
                cache.clear();
            }
            if let Ok(mut sc) = self.suggest_cache.lock() {
                sc.clear();
            }
        }
    }

    fn check_active_dicts(&self, word: &str, lang: SpellLanguage) -> bool {
        (lang.includes_pt() && self.dict.check(word))
            || (lang.includes_en() && self.en_dict.check(word))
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
        let clean = normalize_apostrophes(word.trim());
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
        if let Ok(mut sc) = self.suggest_cache.lock() {
            sc.clear();
        }
    }

    pub fn remove_user_word(&self, word: &str) {
        let clean = normalize_apostrophes(word.trim()).to_lowercase();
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
        if let Ok(mut sc) = self.suggest_cache.lock() {
            sc.clear();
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

    fn is_chemical_formula(&self, word: &str) -> bool {
        if !word.is_ascii()
            || !word.chars().any(|c| c.is_ascii_lowercase())
            || word.chars().filter(|c| c.is_ascii_uppercase()).count() < 2
        {
            return false;
        }
        if self
            .accent_index
            .contains_key(&strip_accents(&word.to_lowercase()))
        {
            return false;
        }

        let bytes = word.as_bytes();
        let mut i = 0usize;
        let mut chunks = 0usize;
        while i < bytes.len() {
            if !bytes[i].is_ascii_uppercase() {
                return false;
            }
            let end = if i + 1 < bytes.len() && bytes[i + 1].is_ascii_lowercase() {
                i + 2
            } else {
                i + 1
            };
            let sym = &word[i..end];
            if !is_element_symbol(sym) {
                return false;
            }
            chunks += 1;
            if chunks > 4 {
                return false;
            }
            i = end;
        }
        (2..=4).contains(&chunks)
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
                masked[m.start()..m.end()].fill(true);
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
            if self.is_chemical_formula(word) {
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
        let lang = self.language();
        let norm = normalize_apostrophes(word);
        let key = norm.as_str();

        if let Ok(cache) = self.lookup_cache.lock()
            && let Some(&cached) = cache.get(key)
        {
            return cached;
        }

        let lower = key.to_lowercase();
        let mut valid = (lang.includes_pt() && self.extra_words.contains(&lower))
            || (lang.includes_en() && self.extra_en_words.contains(&lower));
        if !valid
            && let Ok(guard) = self.user_words.lock()
            && guard.contains(&lower)
        {
            valid = true;
        }

        if !valid {
            if self.check_active_dicts(key, lang) {
                valid = true;
            } else {
                let is_upper = key.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
                let is_title = {
                    let mut ch = key.chars();
                    ch.next().is_some_and(|c| c.is_uppercase())
                        && ch.all(|c| !c.is_alphabetic() || c.is_lowercase())
                };
                if (is_upper || is_title)
                    && (self.check_active_dicts(&lower, lang)
                        || self.check_active_dicts(&capitalize_first(key), lang))
                {
                    valid = true;
                }
            }
        }

        if let Ok(mut cache) = self.lookup_cache.lock() {
            if cache.len() >= 16_384 {
                cache.clear();
            }
            cache.insert(key.to_string(), valid);
        }
        valid
    }

    fn is_valid_split_token(&self, tok: &str) -> bool {
        let count = tok.chars().count();
        if count == 0 {
            return false;
        }
        if count == 1 {
            return is_one_char_word(&tok.to_lowercase(), self.language());
        }
        self.is_valid(tok)
    }

    fn valid_spaced_suggestion(&self, cand: &str) -> bool {
        let parts: Vec<&str> = cand.split_whitespace().collect();
        if parts.len() < 2 {
            return false;
        }
        parts.iter().all(|p| self.is_valid_split_token(p))
    }

    fn find_two_word_splits(&self, word_lower: &str, lang: SpellLanguage) -> Vec<String> {
        let chars: Vec<char> = word_lower.chars().collect();
        if chars.len() < 4 || chars.len() > 28 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for split in 1..chars.len() {
            let left_len = split;
            let right_len = chars.len() - split;
            let left: String = chars[..split].iter().collect();
            let right: String = chars[split..].iter().collect();

            let left_ok = if left_len == 1 {
                is_one_char_word(&left, lang) && right_len >= 4
            } else {
                self.check_active_dicts(&left, lang)
            };
            if !left_ok {
                continue;
            }
            let right_ok = if right_len == 1 {
                is_one_char_word(&right, lang) && left_len >= 4
            } else {
                self.check_active_dicts(&right, lang)
            };
            if right_ok {
                out.push(format!("{left} {right}"));
            }
        }
        out
    }

    fn diacritic_candidates(&self, word_base: &str) -> Vec<String> {
        let chars: Vec<char> = word_base.chars().collect();
        let mut found = Vec::new();
        let mut seen = HashSet::new();

        for (i, &ch) in chars.iter().enumerate() {
            if let Some(subs) = diacritic_subs(ch) {
                for &rep in subs {
                    let mut cand_chars = chars.clone();
                    cand_chars[i] = rep;
                    let cand: String = cand_chars.iter().collect();
                    if self.dict.check(&cand) && seen.insert(cand.clone()) {
                        found.push(cand);
                    }
                }
            }
        }

        if chars.len() <= 22 {
            for i in 0..chars.len() {
                let Some(subs_i) = diacritic_subs(chars[i]) else {
                    continue;
                };
                for &rep_i in subs_i {
                    for j in (i + 1)..chars.len() {
                        let Some(subs_j) = diacritic_subs(chars[j]) else {
                            continue;
                        };
                        for &rep_j in subs_j {
                            let mut cand_chars = chars.clone();
                            cand_chars[i] = rep_i;
                            cand_chars[j] = rep_j;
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
        let lang = self.language();
        let norm_word = normalize_apostrophes(word);
        let word = norm_word.as_str();
        if let Ok(sc) = self.suggest_cache.lock()
            && let Some(cached) = sc.get(&(word.to_string(), limit))
        {
            return cached.clone();
        }

        let lower = word.to_lowercase();
        let stripped = strip_accents(&lower);

        let mut candidates = Vec::new();
        let mut seen = HashSet::new();

        if lang.includes_pt() {
            if let Some(stems) = self.accent_index.get(&stripped) {
                for stem in stems {
                    if self.dict.check(stem) || self.dict.check(&stem.to_lowercase()) {
                        push_suggestion(&mut candidates, &mut seen, stem, word, &lower);
                    }
                    if candidates.len() >= limit {
                        break;
                    }
                }
            }

            if candidates.len() < limit {
                for cand in self.diacritic_candidates(&stripped) {
                    push_suggestion(&mut candidates, &mut seen, &cand, word, &lower);
                    if candidates.len() >= limit {
                        break;
                    }
                }
            }
        }

        if candidates.is_empty() {
            for split in self.find_two_word_splits(&lower, lang) {
                push_suggestion(&mut candidates, &mut seen, &split, word, &lower);
                if candidates.len() >= limit {
                    break;
                }
            }

            let is_all_upper = word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
            let query = if is_all_upper { lower.as_str() } else { word };
            let mut raw_sug = Vec::new();
            if lang.includes_pt() {
                self.dict.suggest(query, &mut raw_sug);
            }
            if lang.includes_en() {
                let mut en_sug = Vec::new();
                self.en_dict.suggest(query, &mut en_sug);
                raw_sug.extend(en_sug);
            }
            if lang == SpellLanguage::Both {
                let stripped_orig = strip_accents(&lower);
                raw_sug.sort_by_key(|s| {
                    let sl = s.to_lowercase();
                    (
                        levenshtein(&strip_accents(&sl), &stripped_orig),
                        levenshtein(&sl, &lower),
                    )
                });
            }

            let mut fallback_spaced = Vec::new();
            for s in raw_sug {
                if s.contains(' ') {
                    if self.valid_spaced_suggestion(&s) {
                        fallback_spaced.push(s);
                    }
                } else {
                    push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                    if candidates.len() >= limit {
                        break;
                    }
                }
            }

            if candidates.is_empty() && query != lower {
                let mut raw_sug_low = Vec::new();
                if lang.includes_pt() {
                    self.dict.suggest(&lower, &mut raw_sug_low);
                }
                if lang.includes_en() {
                    let mut en_sug_low = Vec::new();
                    self.en_dict.suggest(&lower, &mut en_sug_low);
                    raw_sug_low.extend(en_sug_low);
                }
                if lang == SpellLanguage::Both {
                    let stripped_orig = strip_accents(&lower);
                    raw_sug_low.sort_by_key(|s| {
                        let sl = s.to_lowercase();
                        (
                            levenshtein(&strip_accents(&sl), &stripped_orig),
                            levenshtein(&sl, &lower),
                        )
                    });
                }
                for s in raw_sug_low {
                    if s.contains(' ') {
                        if self.valid_spaced_suggestion(&s) {
                            fallback_spaced.push(s);
                        }
                    } else {
                        push_suggestion(&mut candidates, &mut seen, &s, word, &lower);
                        if candidates.len() >= limit {
                            break;
                        }
                    }
                }
            }

            // Try 1-diacritic substitutions + Hunspell suggest for double errors in PT-BR (e.g. "impresindivel" -> "imprescindível")
            if lang.includes_pt() && candidates.is_empty() && lower.chars().count() <= 22 {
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
                        break;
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
        }

        candidates.truncate(limit);
        if let Ok(mut sc) = self.suggest_cache.lock() {
            if sc.len() >= 4_096 {
                sc.clear();
            }
            sc.insert((word.to_string(), limit), candidates.clone());
        }
        candidates
    }

    pub fn is_ocr_accent_or_glyph_fix(&self, orig_word: &str, reread_word: &str) -> bool {
        if reread_word.is_empty() || !self.is_valid(reread_word) {
            return false;
        }
        let o = normalize_apostrophes(orig_word).to_lowercase();
        let r = normalize_apostrophes(reread_word).to_lowercase();
        damerau_or_ocr_close(&o, &r)
    }

    /// Detect when 2nd-pass zoom OCR splits a space-merged 1st-pass token (e.g. `"osriscos"` -> `"os riscos"`).
    pub fn is_ocr_merged_words_fix(&self, orig_word: &str, reread_line: &str) -> bool {
        let orig_low = normalize_apostrophes(orig_word).to_lowercase();
        let tokens: Vec<&str> = self
            .word_re
            .find_iter(reread_line)
            .map(|m| m.as_str())
            .collect();
        if tokens.len() < 2 {
            return false;
        }
        for win_len in 2..=3 {
            if tokens.len() < win_len {
                break;
            }
            for w in tokens.windows(win_len) {
                if !w.iter().all(|tok| self.is_valid_split_token(tok)) {
                    continue;
                }
                let joined = normalize_apostrophes(&w.concat()).to_lowercase();
                if damerau_or_ocr_close(&orig_low, &joined) {
                    return true;
                }
            }
        }
        false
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

        let lang = self.language();
        let mut valid = 0usize;
        let mut near_pt = 0usize;
        let mut invalid = 0usize;

        for (word, _, _) in &cands {
            if self.is_valid(word) {
                valid += 1;
            } else if lang.includes_pt()
                && self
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;
    use crate::models::resolve_assets_dir;

    fn checker() -> &'static PortugueseSpellChecker {
        static SC: OnceLock<PortugueseSpellChecker> = OnceLock::new();
        SC.get_or_init(|| {
            let tmp = std::env::temp_dir().join("antitext_spellcheck_unit_dict.txt");
            let _ = std::fs::remove_file(&tmp);
            PortugueseSpellChecker::load(&resolve_assets_dir(), Some(tmp))
                .expect("Failed to load spellchecker")
        })
    }

    #[test]
    fn test_extract_candidates_filters_and_camel_case() {
        let sc = checker();
        let line = "Visite www.loja.com.br ou contato@loja.com.br @perfil #promo R$ 49,90 500ml FeCr FeSiMn VoCe NaO sant’ana FP3";
        let words: Vec<String> = sc
            .extract_candidate_words(line)
            .into_iter()
            .map(|(w, _, _)| w)
            .collect();
        assert!(words.contains(&"Visite".to_string()));
        assert!(words.contains(&"ou".to_string()));
        assert!(words.contains(&"VoCe".to_string()));
        assert!(words.contains(&"NaO".to_string()));
        assert!(words.contains(&"sant’ana".to_string()));
        assert!(!words.iter().any(|w| w == "FeCr" || w == "FeSiMn"));
        assert!(!words.iter().any(|w| w.contains("loja") || w == "perfil" || w == "promo" || w == "FP"));
    }

    #[test]
    fn test_suggestions_accents_double_errors_and_splits() {
        let sc = checker();

        // Wrong accent on inflected word
        let inf = sc.suggest("infórmações", 5);
        assert!(inf.iter().any(|s| s == "informações"), "got {inf:?}");

        // Double error
        let imp = sc.suggest("impresindivel", 5);
        assert!(imp.iter().any(|s| s == "imprescindível"), "got {imp:?}");

        // Merged words
        let osr = sc.suggest("osriscos", 5);
        assert!(osr.iter().any(|s| s == "os riscos"), "got {osr:?}");

        let mant = sc.suggest("Mantenhaa", 5);
        assert!(mant.iter().any(|s| s == "Mantenha a"), "got {mant:?}");

        // Junk spaced suggestions filtered out
        let sg = sc.suggest("SUPERGRAF", 5);
        assert!(!sg.iter().any(|s| s.eq_ignore_ascii_case("S UPERGRAF")), "got {sg:?}");

        let epi = sc.suggest("epi's", 5);
        assert!(!epi.iter().any(|s| s == "e pi's"), "got {epi:?}");
    }

    #[test]
    fn test_ocr_fix_and_orientation_plausibility() {
        let sc = checker();
        assert!(sc.is_ocr_accent_or_glyph_fix("promocao", "promoção"));
        assert!(sc.is_ocr_merged_words_fix("osriscos", "os riscos"));
        assert!(sc.is_ocr_merged_words_fix("Mantenhaa", "Mantenha a"));
        assert!(!sc.is_ocr_merged_words_fix("promocao", "zxq wxy"));

        assert!(sc.orientation_plausibility("Condições válidas até amanhã") > 0.3);
        assert!(sc.orientation_plausibility("qwertz xkpqw vbnmz") < 0.0);
    }

    #[test]
    fn test_english_and_bilingual_modes() {
        assert_eq!(SpellLanguage::parse_cli("pt"), Some(SpellLanguage::PtBr));
        assert_eq!(SpellLanguage::parse_cli("en-US"), Some(SpellLanguage::EnUs));
        assert_eq!(SpellLanguage::parse_cli("both"), Some(SpellLanguage::Both));
        assert_eq!(SpellLanguage::parse_cli("fr"), None);

        let tmp = std::env::temp_dir().join("antitext_spellcheck_en_unit_dict.txt");
        let _ = std::fs::remove_file(&tmp);
        let sc = PortugueseSpellChecker::load(&resolve_assets_dir(), Some(tmp))
            .expect("Failed to load spellchecker");

        // EN-US mode
        sc.set_language(SpellLanguage::EnUs);
        assert!(sc.is_valid("available"));
        assert!(sc.is_valid("delivery"));
        assert!(sc.is_valid("don't"));
        assert!(sc.is_valid("WhatsApp"));
        assert!(!sc.is_valid("availble"));
        assert!(!sc.is_valid("recieve"));
        assert!(!sc.is_valid("promoção"));

        let rec_sug = sc.suggest("recieve", 5);
        assert!(rec_sug.iter().any(|s| s == "receive"), "got {rec_sug:?}");
        let sep_sug = sc.suggest("seperate", 5);
        assert!(sep_sug.iter().any(|s| s == "separate"), "got {sep_sug:?}");

        // Bilingual (PT-BR + EN-US) mode
        sc.set_language(SpellLanguage::Both);
        assert!(sc.is_valid("promoção"));
        assert!(sc.is_valid("available"));
        assert!(sc.is_valid("entrega"));
        assert!(sc.is_valid("delivery"));
        assert!(!sc.is_valid("promocao"));
        assert!(!sc.is_valid("recieve"));

        let pt_sug = sc.suggest("promocao", 5);
        assert!(pt_sug.iter().any(|s| s == "promoção"), "got {pt_sug:?}");
        let en_sug = sc.suggest("recieve", 5);
        assert!(en_sug.iter().any(|s| s == "receive"), "got {en_sug:?}");
    }
}
