/// Temporal and comparative query modality classified with zero LLM calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryModality {
    /// Latest active non-superseded factual state.
    Current,
    /// Point-in-time historical snapshot anchored to a 4-digit year (`YYYY`).
    AsOf(i32),
    /// State-transition / comparative query requiring `[prev, curr]` evidence pairs.
    Diff,
    /// Enumeration, count, sum, average, or multi-entity synthesis across active facts.
    Aggregate,
}

/// Deterministically classifies `query` into [`QueryModality`] across English,
/// Japanese, and Chinese temporal & comparative lexical cues (`0` LLM tokens).
pub fn classify_query_modality(query: &str) -> QueryModality {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return QueryModality::Current;
    }

    let years = extract_all_years(&q);

    const DIFF_CUES: &[&str] = &[
        "diff ",
        "difference",
        "compare ",
        "comparison",
        " vs ",
        " vs.",
        "versus",
        "changed",
        "change ",
        "change?",
        "changes ",
        "before and after",
        "transition",
        "evolution",
        "migrated",
        "superseded",
        "history of",
        "timeline of",
        "previous and current",
        "old vs new",
        // Japanese
        "差分",
        "違い",
        "比較",
        "変更",
        "どう変わ",
        "変わっ",
        "変遷",
        "推移",
        "新旧",
        "前後",
        "履歴",
        // Chinese
        "差异",
        "区别",
        "比较",
        "对比",
        "变化",
        "变更",
        "演变",
        "新旧",
        "前后",
        "历史",
    ];
    if DIFF_CUES.iter().any(|c| q.contains(c)) || years.len() >= 2 {
        return QueryModality::Diff;
    }

    const AGG_CUES: &[&str] = &[
        "how many",
        "total ",
        "total?",
        "sum of",
        "average",
        "mean ",
        "median",
        "count of",
        "list all",
        "all active",
        "across all",
        "every ",
        "summarize",
        "summary of",
        "breakdown",
        // Japanese
        "合計",
        "総数",
        "総計",
        "平均",
        "一覧",
        "すべて",
        "全て",
        "いくつ",
        "何件",
        "何個",
        "何人",
        "件数",
        "集計",
        "まとめ",
        "内訳",
        // Chinese
        "总计",
        "合计",
        "总数",
        "平均",
        "所有",
        "全部",
        "多少个",
        "多少条",
        "汇总",
        "统计",
        "列表",
    ];
    if AGG_CUES.iter().any(|c| q.contains(c)) {
        return QueryModality::Aggregate;
    }

    if let Some(&year) = years.first() {
        if q.contains("before ")
            || q.contains("prior to ")
            || q.contains("より前")
            || q.contains("之前")
        {
            return QueryModality::AsOf(year - 1);
        }
        const AS_OF_CUES: &[&str] = &[
            "as of",
            "in ",
            "during ",
            "at the end of",
            "back in",
            "circa",
            "on ",
            // Japanese
            "時点",
            "当時",
            "年現在",
            "年の",
            "年における",
            "において",
            "年",
            // Chinese
            "截至",
            "当时",
            "年时",
            "年的",
            "在",
        ];
        if AS_OF_CUES.iter().any(|c| q.contains(c)) {
            return QueryModality::AsOf(year);
        }
    }

    QueryModality::Current
}
fn extract_all_years(q_lower: &str) -> Vec<i32> {
    let bytes = q_lower.as_bytes();
    let mut years = Vec::new();
    if bytes.len() < 4 {
        return years;
    }
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 4 < bytes.len() && bytes[i + 4].is_ascii_digit();
            if !prev_digit && !next_digit {
                if let Ok(s) = std::str::from_utf8(&bytes[i..i + 4]) {
                    if let Ok(y) = s.parse::<i32>() {
                        if (1800..=2200).contains(&y) && !years.contains(&y) {
                            years.push(y);
                        }
                    }
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    years
}
