use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::BTreeSet;

static EMAIL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b").expect("valid email regex")
});

static API_KEY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{20,})\b")
        .expect("valid api key regex")
});

static CARD_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:\d{4}[ -]?){3}\d{4}\b").expect("valid card regex")
});

static SSN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").expect("valid ssn regex")
});

static PHONE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ -]\d{3}[ -]\d{4})").expect("valid phone regex")
});

/// Fast local heuristic detector inspired by Statewave sensitivity labeling.
/// Returns sorted, deduplicated labels (`pii`, `financial`, `secret`).
pub fn detect_sensitivity(text: &str) -> Vec<String> {
    let mut labels = BTreeSet::new();
    if EMAIL_RE.is_match(text) || SSN_RE.is_match(text) || PHONE_RE.is_match(text) {
        labels.insert("pii".to_string());
    }
    if CARD_RE.is_match(text) {
        labels.insert("financial".to_string());
    }
    if API_KEY_RE.is_match(text) {
        labels.insert("secret".to_string());
    }
    labels.into_iter().collect()
}

/// Redacts recognized sensitive spans in-place so safe surrounding context remains usable.
pub fn redact_sensitive(text: &str) -> String {
    let out = API_KEY_RE.replace_all(text, "[REDACTED_SECRET]");
    let out = CARD_RE.replace_all(&out, "[REDACTED_CARD]");
    let out = SSN_RE.replace_all(&out, "[REDACTED_SSN]");
    let out = EMAIL_RE.replace_all(&out, "[REDACTED_EMAIL]");
    out.into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_pii_secret_and_financial() {
        let sample = "Email me at dev@example.com, key sk-1234567890abcdef1234, card 4111-1111-1111-1111";
        let labels = detect_sensitivity(sample);
        assert_eq!(labels, vec!["financial", "pii", "secret"]);
    }

    #[test]
    fn redacts_secrets_and_emails() {
        let sample = "Contact alice@test.io with key sk-1234567890abcdef1234";
        let redacted = redact_sensitive(sample);
        assert!(redacted.contains("[REDACTED_EMAIL]"));
        assert!(redacted.contains("[REDACTED_SECRET]"));
        assert!(!redacted.contains("sk-1234567890abcdef1234"));
    }
}
