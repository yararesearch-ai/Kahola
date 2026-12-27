use crate::core::Step;
use regex::Regex;
use std::sync::OnceLock;

/// Split a raw model response into optional `<think>...</think>` reasoning text
/// and visible answer text.
pub fn split_thinking(raw: &str) -> (Option<String>, String) {
    static THINK_RE: OnceLock<Regex> = OnceLock::new();
    let re = THINK_RE.get_or_init(|| {
        Regex::new(r"(?s)<think>(.*?)</think>").expect("static think regex is valid")
    });

    if let Some(caps) = re.captures(raw) {
        let reasoning = caps
            .get(1)
            .map(|m| m.as_str().trim().to_string())
            .filter(|s| !s.is_empty());
        let visible = re.replace_all(raw, "").trim().to_string();
        (reasoning, visible)
    } else {
        (None, raw.trim().to_string())
    }
}

/// Parse step-by-step reasoning text into structured `Step` entries.
/// Splits on numbered lines (`1. ...`, `Step 1: ...`) or blank-line paragraphs.
pub fn parse_steps(text: &str) -> Vec<Step> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    lines
        .into_iter()
        .enumerate()
        .map(|(idx, line)| Step::new(idx, line))
        .collect()
}

/// Extract a canonical final answer from `\boxed{...}`, `#### <ans>`,
/// or `Final Answer: <ans>` conventions.
pub fn extract_answer(text: &str) -> Option<String> {
    static BOXED_RE: OnceLock<Regex> = OnceLock::new();
    static HASH_RE: OnceLock<Regex> = OnceLock::new();
    static FINAL_RE: OnceLock<Regex> = OnceLock::new();

    let boxed = BOXED_RE
        .get_or_init(|| Regex::new(r"\\boxed\{([^{}]+)\}").expect("static boxed regex is valid"));
    if let Some(last) = boxed.captures_iter(text).last() {
        let ans = last.get(1)?.as_str().trim();
        if !ans.is_empty() {
            return Some(normalize_answer(ans));
        }
    }

    let hash = HASH_RE
        .get_or_init(|| Regex::new(r"####\s*([^\n]+)").expect("static hash regex is valid"));
    if let Some(last) = hash.captures_iter(text).last() {
        let ans = last.get(1)?.as_str().trim();
        if !ans.is_empty() {
            return Some(normalize_answer(ans));
        }
    }

    let final_re = FINAL_RE.get_or_init(|| {
        Regex::new(r"(?i)final\s+answer\s*:\s*([^\n]+)").expect("static final regex is valid")
    });
    if let Some(last) = final_re.captures_iter(text).last() {
        let ans = last.get(1)?.as_str().trim();
        if !ans.is_empty() {
            return Some(normalize_answer(ans));
        }
    }

    None
}

/// Normalize whitespace, surrounding punctuation, and numeric comma separators.
pub fn normalize_answer(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_end_matches('.')
        .trim_matches('$')
        .trim();
    let no_commas = trimmed.replace(',', "");
    if let Ok(n) = no_commas.parse::<f64>() {
        if n.is_finite() {
            if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                return format!("{}", n as i64);
            }
            return format!("{n}");
        }
    }
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_think_tags_cleanly() {
        let (think, ans) = split_thinking("<think>\nStep 1: 2 + 2 = 4\n</think>\n\\boxed{4}");
        assert_eq!(think.as_deref(), Some("Step 1: 2 + 2 = 4"));
        assert_eq!(ans, "\\boxed{4}");
    }

    #[test]
    fn extracts_boxed_hash_and_final_answer() {
        assert_eq!(extract_answer("Therefore \\boxed{42}."), Some("42".into()));
        assert_eq!(extract_answer("#### 1,200"), Some("1200".into()));
        assert_eq!(extract_answer("Final Answer: 3.5"), Some("3.5".into()));
        assert_eq!(extract_answer("no clear answer here"), None);
    }
}
