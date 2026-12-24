//! Keyboard hints in the window's wording, "Press Run (F5)", shown only when
//! Settings > General > Show keyboard shortcuts in hints is on (ui/hints.py).

/// `text` with its key hints taken out: `\s*\((?:F\d{1,2}|(?:Ctrl|Shift|Alt)\+[^()]{1,16})\)`.
pub fn without_keys(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('(') {
        match rest[open + 1..].find(['(', ')']) {
            Some(n) if rest[open + 1 + n..].starts_with(')') && is_key(&rest[open + 1..open + 1 + n]) => {
                out.push_str(rest[..open].trim_end_matches(is_space));
                rest = &rest[open + n + 2..];
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out + rest
}

/// What Python's `\s` matches.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn is_key(s: &str) -> bool {
    if let Some(n) = s.strip_prefix('F') {
        return (1..=2).contains(&n.chars().count()) && n.chars().all(char::is_numeric);
    }
    ["Ctrl+", "Shift+", "Alt+"].iter().any(|p| s.strip_prefix(p).is_some_and(|k| (1..=16).contains(&k.chars().count())))
}
