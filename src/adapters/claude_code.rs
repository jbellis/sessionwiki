use super::{
    bounded_redacted_output, ok_or_flag, parse_ts, redacted_truncate, title_from_messages, Adapter,
    Discovered,
};
use crate::model::{Message, Role, Session, ToolCall, ToolResult};
use crate::util::short_id;
use anyhow::Result;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Claude Code stores one JSONL file per session under
/// `~/.claude/projects/<sanitized-cwd>/<session-uuid>.jsonl`.
/// Each line is an event: user/assistant messages, tool results,
/// summaries, and harness bookkeeping.
///
/// `ClaudeCode::default()` reads the stock `~/.claude` install. An embedder
/// that runs several installs in different homes builds one adapter per
/// install with [`ClaudeCode::in_home`].
#[derive(Default)]
pub struct ClaudeCode {
    /// Explicit projects directory, or `None` for the stock location.
    root: Option<PathBuf>,
}

impl ClaudeCode {
    /// An adapter for the Claude Code install rooted at `home` (e.g.
    /// `~/.claude4`). The projects sub-directory layout is the adapter's
    /// business, not the caller's.
    pub fn in_home(home: impl Into<PathBuf>) -> Self {
        ClaudeCode {
            root: Some(home.into().join("projects")),
        }
    }
}

/// Under `subagents/` only `agent-*.jsonl` is a transcript. A workflow keeps
/// its bookkeeping there too (`workflows/wf_*/journal.jsonl`: which agent
/// started and what it returned), which is not a conversation.
fn is_transcript(path: &Path) -> bool {
    !path.components().any(|c| c.as_os_str() == "subagents")
        || path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("agent-"))
}

impl Adapter for ClaudeCode {
    fn native_id(&self, key: &str) -> Option<String> {
        super::filename_stem(Path::new(key))
    }

    fn name(&self) -> &'static str {
        "claude-code"
    }

    fn root(&self) -> Option<PathBuf> {
        match &self.root {
            Some(root) => Some(root.clone()),
            None => Some(dirs::home_dir()?.join(".claude").join("projects")),
        }
    }

    /// Every install speaks only for the rows under the root it scans.
    fn reconcile_scope(&self) -> Option<String> {
        super::root_scope(self.root().as_deref())
    }

    fn discover(&self) -> Discovered {
        // Main sessions live at <project>/<uuid>.jsonl; subagent transcripts
        // at <project>/<uuid>/subagents/agent-*.jsonl and nest further when
        // subagents spawn subagents, so no depth limit here.
        let Some(root) = self.root() else {
            return Vec::new().into();
        };
        if !root.exists() {
            return Vec::new().into(); // no store on this machine - normal
        }
        let mut had_error = false;
        let files = WalkDir::new(root)
            .into_iter()
            .filter_map(|e| ok_or_flag(e, &mut had_error))
            .filter(|e| e.file_type().is_file())
            .filter(|e| e.path().extension().is_some_and(|x| x == "jsonl"))
            .filter(|e| is_transcript(e.path()))
            .map(|e| e.into_path())
            .collect();
        Discovered { files, had_error }
    }

    fn is_subagent_file(&self, path: &Path) -> bool {
        path.components().any(|c| c.as_os_str() == "subagents")
    }

    fn parse(&self, path: &Path) -> Result<Session> {
        anyhow::ensure!(
            path.symlink_metadata()?.is_file(),
            "Claude transcript is not a regular file"
        );
        // A session over the byte cap is WINDOWED (head+tail) rather than
        // dropped, so the biggest sessions - the ones most worth referencing -
        // stay searchable and partially readable.
        // Past the cap, the conversation is still read from the middle; only
        // its tool output is windowed.
        let (lines, windowed) = crate::util::session_lines_keeping(path, |line| {
            (line.contains("\"type\":\"user\"") && !line.contains("\"tool_result\""))
                || (line.contains("\"type\":\"assistant\"") && line.contains("\"type\":\"text\""))
        })?;

        let mut native = NativeEvidence::default();
        let mut messages: Vec<Message> = Vec::new();
        let mut summary: Option<String> = None;
        let mut ai_title: Option<String> = None;
        let mut started = None;
        let mut ended = None;

        for line in &lines {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };

            if !windowed {
                native.observe(&v, false);
            }
            if compact_marker(&v) {
                continue;
            }
            if let Some(ts) = v
                .get("timestamp")
                .and_then(Value::as_str)
                .and_then(parse_ts)
            {
                if started.is_none() {
                    started = Some(ts);
                }
                ended = Some(ts);
            }

            match v.get("type").and_then(Value::as_str) {
                Some("summary") => {
                    if summary.is_none() {
                        summary = v.get("summary").and_then(Value::as_str).map(String::from);
                    }
                }
                Some("ai-title") => {
                    if ai_title.is_none() {
                        ai_title = v.get("aiTitle").and_then(Value::as_str).map(String::from);
                    }
                }
                Some("user") => {
                    // Skip harness meta lines; keep real prompts and tool results.
                    if v.get("isMeta").and_then(Value::as_bool) == Some(true) {
                        continue;
                    }
                    let ts = v
                        .get("timestamp")
                        .and_then(Value::as_str)
                        .and_then(parse_ts);
                    let Some(content) = v.pointer("/message/content") else {
                        continue;
                    };
                    match content {
                        Value::String(s) => push(&mut messages, Role::User, s, ts),
                        Value::Array(blocks) => {
                            for b in blocks {
                                match b.get("type").and_then(Value::as_str) {
                                    Some("text") => {
                                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                                            push(&mut messages, Role::User, t, ts);
                                        }
                                    }
                                    Some("tool_result") => {
                                        let output =
                                            bounded_redacted_output(&block_text(b.get("content")));
                                        messages.push(Message::tool_result(
                                            ts,
                                            ToolResult {
                                                call_id: b
                                                    .get("tool_use_id")
                                                    .and_then(Value::as_str)
                                                    .filter(|id| !id.is_empty())
                                                    .map(str::to_owned),
                                                text: output,
                                                is_error: b
                                                    .get("is_error")
                                                    .and_then(Value::as_bool)
                                                    .unwrap_or(false),
                                            },
                                        ));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Some("assistant") => {
                    let ts = v
                        .get("timestamp")
                        .and_then(Value::as_str)
                        .and_then(parse_ts);
                    let Some(Value::Array(blocks)) = v.pointer("/message/content") else {
                        continue;
                    };
                    for b in blocks {
                        match b.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    push(&mut messages, Role::Assistant, t, ts);
                                }
                            }
                            Some("tool_use") => {
                                let name = b.get("name").and_then(Value::as_str).unwrap_or("?");
                                let mut args = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                redact_json_strings(&mut args);
                                messages.push(Message::tool_call(
                                    ts,
                                    ToolCall {
                                        id: b
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .filter(|id| !id.is_empty())
                                            .map(str::to_owned),
                                        name: name.to_owned(),
                                        args,
                                    },
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        if windowed {
            native = scan_native(path, true)?;
        }
        let mut raw_paths = native.take_paths();
        if let Some(stem) = path.file_stem() {
            let session_dir = path.with_file_name(stem);
            // WalkDir checks the root and its entries. Check the intermediate
            // session directory as well so a symlink there cannot escape.
            if session_dir.symlink_metadata().is_ok_and(|m| m.is_dir()) {
                for file in super::nested_jsonl(&session_dir.join("subagents"))? {
                    raw_paths.extend(scan_native(&file, false)?.take_paths());
                }
            }
        }
        let raw_cwd = native.cwd;
        let project = raw_cwd.clone().unwrap_or_else(|| {
            // Fall back to the sanitized directory name.
            path.parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        let base_title = summary
            .or(ai_title)
            .map(|s| redacted_truncate(&s, 80))
            .unwrap_or_else(|| title_from_messages(&messages));
        // Flag a windowed session so search/list/window make the partial read obvious.
        let title = if windowed {
            format!("[large] {base_title}")
        } else {
            base_title
        };
        let subagent = path.to_string_lossy().contains("/subagents/");

        Ok(Session {
            id: short_id(&path.to_string_lossy()),
            tool: self.name(),
            path: path.to_path_buf(),
            project,
            started,
            ended,
            title,
            subagent,
            messages,
            raw_cwd,
            operational_edited_paths: super::dedup_raw_paths(raw_paths),
            compacted_prefix: native.compacted_prefix,
        })
    }
}

/// Pull the file a Claude Code edit tool acted on from its `input`. Only the
/// tools that write to disk count; reads, searches and shell commands do not
/// establish authorship. The field name varies by tool (`file_path`,
/// `notebook_path`, or the generic `path`).
fn edited_path(name: &str, input: Option<&Value>) -> Option<String> {
    let writes = matches!(
        name,
        "Edit" | "Write" | "MultiEdit" | "NotebookEdit" | "str_replace_based_edit_tool"
    );
    if !writes {
        return None;
    }
    let input = input?;
    if name == "str_replace_based_edit_tool" && input["command"] == "view" {
        return None;
    }
    for key in ["file_path", "notebook_path", "path"] {
        if let Some(p) = input.get(key).and_then(Value::as_str) {
            if !p.is_empty() {
                return Some(p.to_string());
            }
        }
    }
    None
}

fn compact_marker(record: &Value) -> bool {
    (record["type"] == "system"
        && matches!(
            record["subtype"].as_str(),
            Some("compact_boundary" | "compaction")
        ))
        || record["isCompactSummary"] == true
        || record["message"]["isCompactSummary"] == true
}

#[derive(Default)]
struct NativeEvidence {
    cwd: Option<String>,
    compacted_prefix: bool,
    saw_prompt: bool,
    candidates: Vec<(Option<String>, String)>,
    completed: std::collections::HashSet<String>,
}

impl NativeEvidence {
    fn observe(&mut self, record: &Value, _windowed: bool) {
        if self.cwd.is_none() {
            self.cwd = super::nonblank(&record["cwd"]).map(str::to_owned);
        }
        if compact_marker(record) {
            self.compacted_prefix |= !self.saw_prompt;
            return;
        }
        if record["type"] == "file-history-delta" {
            if let Some(tracking) = record["trackingPath"].as_str().filter(|p| !p.is_empty()) {
                let path = Path::new(tracking);
                let backup = record
                    .pointer("/backup/realParentDir")
                    .and_then(Value::as_str);
                let raw = match (path.is_relative(), backup, path.file_name()) {
                    (true, Some(parent), Some(name)) => {
                        Path::new(parent).join(name).to_string_lossy().into_owned()
                    }
                    _ => tracking.to_owned(),
                };
                self.candidates.push((None, raw));
            }
        }
        let content = &record["message"]["content"];
        let blocks = content.as_array().into_iter().flatten();
        match record["type"].as_str() {
            Some("user") => {
                if record["isMeta"] != true && record["isSidechain"] != true {
                    self.saw_prompt |= super::nonblank(content).is_some()
                        || blocks
                            .clone()
                            .any(|b| b["type"] == "text" && super::nonblank(&b["text"]).is_some());
                }
                for block in blocks.filter(|b| b["type"] == "tool_result") {
                    if block["is_error"] != true {
                        if let Some(id) = super::nonblank(&block["tool_use_id"]) {
                            self.completed.insert(id.to_owned());
                        }
                    }
                }
            }
            Some("assistant") => {
                for block in blocks.filter(|b| b["type"] == "tool_use") {
                    let name = block["name"].as_str().unwrap_or_default();
                    if let (Some(id), Some(raw)) =
                        (call_id(block), edited_path(name, block.get("input")))
                    {
                        self.candidates.push((Some(id), raw));
                    }
                }
            }
            _ => {}
        }
    }

    fn take_paths(&mut self) -> Vec<String> {
        std::mem::take(&mut self.candidates)
            .into_iter()
            .filter(|(id, _)| id.as_ref().is_none_or(|id| self.completed.contains(id)))
            .map(|(_, path)| path)
            .collect()
    }
}

fn scan_native(path: &Path, windowed: bool) -> Result<NativeEvidence> {
    let mut evidence = NativeEvidence::default();
    crate::util::for_each_line(path, |line| {
        if let Ok(record) = serde_json::from_str(line) {
            evidence.observe(&record, windowed);
        }
    })?;
    Ok(evidence)
}

fn call_id(block: &Value) -> Option<String> {
    block
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

fn push(
    messages: &mut Vec<Message>,
    role: Role,
    text: &str,
    ts: Option<chrono::DateTime<chrono::Utc>>,
) {
    let text = text.trim();
    if !text.is_empty() {
        messages.push(Message {
            role,
            text: text.to_string(),
            ts,
            is_thought: false,
            tool: None,
        });
    }
}

/// tool_result content is either a string or an array of text blocks.
fn block_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn redact_json_strings(value: &mut Value) {
    match value {
        Value::String(text) => *text = crate::redact::redact(text).into_owned(),
        Value::Array(values) => values.iter_mut().for_each(redact_json_strings),
        Value::Object(values) => values.values_mut().for_each(redact_json_strings),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An embedder points one adapter at each Claude Code install. The adapter
    /// must find that install's transcripts and claim only that install's rows
    /// for deletion reconciliation.
    /// `scan` counts sessions the way `list` and `stats` do: a subagent
    /// transcript belongs to its parent session.
    #[test]
    fn report_counts_subagent_transcripts_apart_from_sessions() {
        let home = tempfile::tempdir().unwrap();
        let project = home.path().join("projects").join("-repo");
        let id = "11111111-2222-3333-4444-555555555555";
        let subagents = project.join(id).join("subagents");
        std::fs::create_dir_all(&subagents).unwrap();
        let line = "{\"type\":\"user\",\"cwd\":\"/repo\"}\n";
        std::fs::write(project.join(format!("{id}.jsonl")), line).unwrap();
        for name in ["agent-a1.jsonl", "agent-a2.jsonl"] {
            std::fs::write(subagents.join(name), line).unwrap();
        }

        let report = crate::adapters::report(&ClaudeCode::in_home(home.path())).unwrap();
        assert_eq!((report.sessions, report.subagents), (1, 2));
    }

    #[test]
    fn in_home_discovers_that_installs_sessions_and_scopes_reconciliation() {
        let home = tempfile::tempdir().unwrap();
        let project = home.path().join("projects").join("-repo");
        std::fs::create_dir_all(&project).unwrap();
        let file = project.join("11111111-2222-3333-4444-555555555555.jsonl");
        std::fs::write(&file, "{\"type\":\"user\",\"cwd\":\"/repo\"}\n").unwrap();

        let adapter = ClaudeCode::in_home(home.path());
        let found = adapter.discover();
        assert!(!found.had_error);
        assert_eq!(found.files, vec![file.clone()]);

        let scope = adapter
            .reconcile_scope()
            .expect("an explicit install is scoped");
        assert!(
            file.to_string_lossy().starts_with(&scope),
            "{scope} must be a prefix of the discovered {}",
            file.display()
        );
        assert_eq!(
            ClaudeCode::default().reconcile_scope(),
            crate::adapters::root_scope(ClaudeCode::default().root().as_deref()),
            "the stock adapter speaks only for its own install"
        );
    }

    /// A windowed session kept only its first and last turns' text, so search
    /// could not find what was asked in between: one 352 MB session had 1,733
    /// prompts and 8 of them were indexed. Its conversation text is kept from
    /// the whole file; bulky tool output in the middle is still dropped.
    #[test]
    fn a_windowed_session_keeps_the_conversation_in_between() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir
            .path()
            .join("11111111-2222-3333-4444-555555555555.jsonl");
        let mut body = String::new();
        for i in 0..30 {
            body.push_str(&format!(
                "{{\"type\":\"user\",\"timestamp\":\"2026-10-01T00:00:{i:02}Z\",\"message\":{{\"content\":\"question number {i}\"}}}}\n"
            ));
            body.push_str(&format!(
                "{{\"type\":\"user\",\"message\":{{\"content\":[{{\"type\":\"tool_result\",\"tool_use_id\":\"t{i}\",\"content\":\"bulky output {i}\"}}]}}}}\n"
            ));
            body.push_str(&format!(
                "{{\"type\":\"assistant\",\"message\":{{\"content\":[{{\"type\":\"text\",\"text\":\"answer number {i}\"}}]}}}}\n"
            ));
        }
        std::fs::write(&file, body).unwrap();
        crate::util::TEST_WINDOW.with(|w| w.set(Some((2_000, 600, 600))));
        let session = ClaudeCode::default().parse(&file).unwrap();
        crate::util::TEST_WINDOW.with(|w| w.set(None));
        assert!(session.title.starts_with("[large]"), "{}", session.title);
        let text = |role: Role| -> Vec<String> {
            session
                .messages
                .iter()
                .filter(|m| m.role == role)
                .map(|m| m.text.clone())
                .collect()
        };
        let questions: Vec<String> = (0..30).map(|i| format!("question number {i}")).collect();
        let answers: Vec<String> = (0..30).map(|i| format!("answer number {i}")).collect();
        assert_eq!(text(Role::User), questions);
        assert_eq!(text(Role::Assistant), answers);
        let results = session.messages.iter().filter(|m| m.tool.is_some()).count();
        assert!(
            results < 30,
            "tool output in the middle stays windowed: {results}"
        );
    }
}
