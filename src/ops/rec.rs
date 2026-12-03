//! CTC 识别解码（PP-OCRv6）。
//!
//! 忠实移植 Python 参考实现 `ch_ppocr_rec/utils.py` 中的 `CTCLabelDecode`：
//! 识别模型输出已经是 softmax 之后的概率（形状 `[batch, time, classes]`），
//! 本模块负责把这些概率解码成文本与置信度。
//!
//! 对应的 Python 逻辑：
//! - `get_character`：先在末尾追加 `" "`，再在开头插入 `"blank"`；
//! - `read_character_file`：逐行读取，`strip("\n")` 后再 `strip("\r\n")`；
//! - `decode(..., remove_duplicate=True)`：先去掉连续重复 token（保留第一个），
//!   再去掉 CTC blank（索引 0），最后用选中 token 的概率求均值作为置信度。
use serde::Serialize;

/// 解码后的单个文本区域结果。
#[derive(Clone, Debug, Serialize)]
pub struct RecResult {
    /// 识别出的文本。
    pub text: String,
    /// 选中 token 的平均置信度（0..=1）。
    pub confidence: f32,
}

/// CTC blank 在字符表中的索引（Python 参考里 `get_ignored_tokens()` 返回 `[0]`）。
const CTC_BLANK_INDEX: usize = 0;

/// blank 在字符表里的显示名（Python 参考插入的字符串同样是 `"blank"`）。
const CTC_BLANK_TOKEN: &str = "blank";

/// 构建模型使用的字符表。
///
/// 布局与 Python 一致：索引 0 是 CTC blank，接着是字典字符，最后追加一个空格。
/// 因此 `character[i]` 对应的 token 索引就是 `i`，索引 0 会被解码阶段丢弃。
///
/// `raw` 只包含字典字符（不含 blank、不含空格）。
pub fn build_character(raw: &[String]) -> Vec<String> {
    let mut table: Vec<String> = Vec::with_capacity(raw.len() + 2);
    table.push(CTC_BLANK_TOKEN.to_string());
    table.extend(raw.iter().cloned());
    table.push(" ".to_string());
    table
}

/// 解析字典文件：每行一个字符，UTF-8 编码，行尾的 `\r\n` / `\n` 会被去掉。
///
/// 空行会被保留（对应 Python 里 `readlines()` 的每一行都会进列表）。
/// 返回的是**原始**字符（不含 blank、不含空格），需要再经过 [`build_character`]
/// 才能得到最终字符表。
pub fn read_character_file(bytes: &[u8]) -> Vec<String> {
    // Python 读取的是二进制再 `decode("utf-8")`，遇到非法 UTF-8 会抛异常；
    // Rust 这里用有损解码，保证不 panic（非法字节替换成 U+FFFD）。
    let content = String::from_utf8_lossy(bytes);
    content
        .split_inclusive('\n')
        .map(|line| {
            // 对应 Python 的 `line.decode("utf-8").strip("\n").strip("\r\n")`：
            // 先去掉两端的 `\n`，再去掉两端的 `\r` / `\n`。
            line.trim_matches('\n')
                .trim_matches(|c| c == '\r' || c == '\n')
                .to_string()
        })
        .collect()
}

/// 贪心 CTC 解码。
///
/// `logits` 是行主序的 `[time][classes]`（时间步 × 类别），取值已经过 softmax
/// （0..=1）。`character` 是 [`build_character`] 得到的字符表。
///
/// 返回解码文本与选中 token 的平均置信度。
pub fn decode(logits: &[f32], time: usize, classes: usize, character: &[String]) -> RecResult {
    let empty = || RecResult {
        text: String::new(),
        confidence: 0.0,
    };

    if time == 0 || classes == 0 {
        return empty();
    }
    let expected = match time.checked_mul(classes) {
        Some(n) => n,
        // time * classes 溢出：按无效输入处理，不做任何解码。
        None => return empty(),
    };
    if logits.len() < expected {
        return empty();
    }

    let mut text = String::new();
    let mut conf_sum = 0.0f64;
    let mut conf_count = 0usize;
    let mut prev_index: Option<usize> = None;

    for t in 0..time {
        let row = &logits[t * classes..(t + 1) * classes];
        let (best_index, best_value) = argmax(row);

        // 去重：对应 Python 的 `selection[1:] = token_indices[1:] != token_indices[:-1]`，
        // 即连续重复只保留第一个（注意比较的是**原始** token 序列，blank 也要参与比较）。
        if prev_index == Some(best_index) {
            continue;
        }
        prev_index = Some(best_index);

        // 丢弃 CTC blank：`selection &= token_indices != ignored_token`。
        if best_index == CTC_BLANK_INDEX {
            continue;
        }

        // 与 Python 参考实现的差异：Python 在这里用 `self.character[text_id]` 索引，
        // 字符表越界会抛 IndexError；Rust 改为跳过该 token，并且不把它计入置信度均值。
        let ch = match character.get(best_index) {
            Some(ch) => ch,
            None => continue,
        };
        text.push_str(ch);

        // Python 先把每个 token 的置信度四舍五入到 5 位小数再求均值，这里保持一致。
        let conf = (best_value as f64 * 100000.0).round() / 100000.0;
        conf_sum += conf;
        conf_count += 1;
    }

    if conf_count == 0 {
        // Python 里 `conf_list = [0]`（没有选中任何 token）。
        return RecResult {
            text,
            confidence: 0.0,
        };
    }

    let mean = conf_sum / conf_count as f64;
    let confidence = ((mean * 100000.0).round() / 100000.0) as f32;
    RecResult { text, confidence }
}

/// 取一行里的最大值及其索引：与 numpy 的 `argmax` / `max` 一致，
/// 最大值并列时取第一个索引。
fn argmax(row: &[f32]) -> (usize, f32) {
    let mut best_index = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in row.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best_index = index;
        }
    }
    (best_index, best_value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(chars: &[&str]) -> Vec<String> {
        chars.iter().map(|c| c.to_string()).collect()
    }

    #[test]
    fn build_character_places_blank_first_and_space_last() {
        let table = build_character(&s(&["A", "B"]));
        assert_eq!(table, s(&["blank", "A", "B", " "]));
        assert_eq!(table.len(), 4);
    }

    #[test]
    fn build_character_handles_empty_dictionary() {
        let table = build_character(&[]);
        assert_eq!(table, s(&["blank", " "]));
    }

    #[test]
    fn read_character_file_trims_line_endings() {
        assert_eq!(read_character_file(b"A\nB\n"), s(&["A", "B"]));
        assert_eq!(read_character_file(b"A\r\nB\r\n"), s(&["A", "B"]));
    }

    #[test]
    fn read_character_file_keeps_empty_lines() {
        assert_eq!(read_character_file(b"A\n\nB\n"), s(&["A", "", "B"]));
        assert_eq!(read_character_file(b""), Vec::<String>::new());
    }

    #[test]
    fn read_character_file_keeps_multibyte_utf8() {
        let chars = read_character_file("中文\n🙂\n".as_bytes());
        assert_eq!(chars, s(&["中文", "🙂"]));
    }

    #[test]
    fn decode_collapses_repeats_and_excludes_blank_from_confidence() {
        let character = build_character(&s(&["A", "B"]));
        assert_eq!(character.len(), 4);
        let logits = vec![
            0.05, 0.90, 0.03, 0.02, // step0 -> "A"（0.90）
            0.05, 0.90, 0.03, 0.02, // step1 -> "A"（0.90），与 step0 重复
            0.95, 0.02, 0.02, 0.01, // step2 -> blank（0.95）
        ];
        let result = decode(&logits, 3, 4, &character);
        assert_eq!(result.text, "A");
        // 置信度只统计被选中的 token：blank 的 0.95 不参与。
        assert!(
            (result.confidence - 0.90).abs() < 1e-6,
            "confidence = {}",
            result.confidence
        );
    }

    #[test]
    fn decode_confidence_averages_only_selected_tokens() {
        let character = build_character(&s(&["A"]));
        assert_eq!(character.len(), 3); // ["blank", "A", " "]
        let logits = vec![
            0.15, 0.80, 0.05, // step0 -> "A"（0.80）
            0.25, 0.60, 0.15, // step1 -> "A"（0.60），与 step0 重复
        ];
        let result = decode(&logits, 2, 3, &character);
        assert_eq!(result.text, "A");
        // 与 Python 一致：重复 token 被折叠后只剩第一个 A，均值里只有 0.80。
        assert!(
            (result.confidence - 0.80).abs() < 1e-6,
            "confidence = {}",
            result.confidence
        );
    }

    #[test]
    fn decode_can_emit_the_space_character() {
        let character = build_character(&s(&["A", "B"]));
        assert_eq!(character.len(), 4); // ["blank", "A", "B", " "]
        let logits = vec![0.01, 0.02, 0.03, 0.94];
        let result = decode(&logits, 1, 4, &character);
        assert_eq!(result.text, " ");
        assert!(
            (result.confidence - 0.94).abs() < 1e-6,
            "confidence = {}",
            result.confidence
        );
    }

    #[test]
    fn decode_skips_out_of_range_character_index() {
        // 字符表只有 2 项，而 classes 是 4：索引 2/3 越界。
        let character = s(&["blank", "A"]);
        let logits = vec![
            0.01, 0.02, 0.03, 0.94, // step0 -> 索引 3，字符表越界
            0.02, 0.90, 0.04, 0.04, // step1 -> 索引 1 -> "A"
        ];
        let result = decode(&logits, 2, 4, &character);
        assert_eq!(result.text, "A");
        // 越界 token 被跳过，且不计入置信度。
        assert!(
            (result.confidence - 0.90).abs() < 1e-6,
            "confidence = {}",
            result.confidence
        );
    }

    #[test]
    fn decode_with_short_logits_returns_empty() {
        let character = build_character(&s(&["A"]));
        let logits = vec![0.1, 0.9, 0.2]; // time * classes = 8 > 3
        let result = decode(&logits, 2, 4, &character);
        assert_eq!(result.text, "");
        assert_eq!(result.confidence, 0.0);
    }

    #[test]
    fn decode_with_empty_shape_returns_empty() {
        let character = build_character(&s(&["A"]));
        let result = decode(&[], 0, 4, &character);
        assert_eq!(result.text, "");
        assert_eq!(result.confidence, 0.0);

        let result = decode(&[], 3, 0, &character);
        assert_eq!(result.text, "");
        assert_eq!(result.confidence, 0.0);
    }

    #[test]
    fn decode_all_blank_gives_zero_confidence() {
        let character = build_character(&s(&["A"]));
        let logits = vec![
            0.90, 0.05, 0.05, // step0 -> blank
            0.80, 0.10, 0.10, // step1 -> blank
        ];
        let result = decode(&logits, 2, 3, &character);
        assert_eq!(result.text, "");
        assert_eq!(result.confidence, 0.0);
    }
}
