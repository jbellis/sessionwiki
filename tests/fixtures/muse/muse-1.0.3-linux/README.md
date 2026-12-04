# Muse Code 1.0.3 native journals

These are complete main-session JSONL record sequences from two isolated
Muse Code 1.0.3-R2198.1 Linux x86_64 runs on December 4, 2026. The executable
was downloaded from Meta's [release manifest](https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version=1.0.3-R2198.1&file=manifest.json),
and its SHA-256 matched
`75a68f98c437dfd17d264730c5bc72d57e5f1e18d10472a9f53261ffcc091352`.
The runs used separate disposable HOME/XDG roots and workspaces inside
rootless Podman. All native envelope fields, payload types, nesting, event
kinds, outcomes, timestamps and retained-frame records remain. The journals
have 152 and 128 records respectively. No referenced tool output sidecar was
emitted in either main session.

- `success/session.jsonl`: Muse read `sample.txt`, then changed its contents
  from `alpha\nbeta\n` to `alpha\ngamma\n` using `edit_file`.
- `failed/session.jsonl`: a separate failed-only session tried to replace
  `zzz_absent_4391` in `sample.txt` with `delta`; no match existed and the
  file remained `alpha\nbeta\n`. Its correlated terminal has outcome kind
  `failed`; its result has no `is_error` field.

The input was sanitized: isolated workspace paths became `/work/example`,
other isolated home paths became `/home/user`, UUIDs, provider/call identifiers,
other identifier fields and content digests were deterministically replaced,
and strings longer than 200 characters (including model/system prompt and
reasoning content) were elided. Nested retained-frame JSON was parsed and
sanitized while retaining its structure; digests therefore do not validate
against the altered bytes. Timestamps are original. The fixtures are for the
SessionWiki reader and are not resumable Muse sessions. References and
correlations were checked after anonymization; credentials, host paths and
common token patterns were checked privately. No credentials or raw logs are
retained. These examples do not define every Muse version, tool or outcome;
pending and cancelled writes were not captured.
