# Muse 1.0.3 selected capture receipts

These are selected fields from two real, separately captured Muse Code
1.0.3-R2198.1 Linux x86_64 sessions, not complete journals or complete native
envelopes. Meta's [release manifest](https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version=1.0.3-R2198.1&file=manifest.json)
listed the binary SHA-256
`75a68f98c437dfd17d264730c5bc72d57e5f1e18d10472a9f53261ffcc091352`,
which matched the downloaded executable.

The December 4, 2026 capture ran inside rootless Podman with a disposable
HOME, XDG directories and `/scratch/work` workspace. Both journals' workspace
metadata reported `/scratch/work` at the time of the calls. The temporary
binary, copied credentials, workspace, raw journals and containers were removed
following capture; no authentication data or raw journal is retained here.

- `success.json`: the tool changed `sample.txt` from `alpha`/`beta` to
  `alpha`/`gamma`. Its committed edit call, effect start, completed terminal
  outcome and result all share the same call ID.
- `failed.json`: a separate failed-only session tried to replace the absent
  string `zzz_absent_4391` with `delta`; the file remained `alpha`/`gamma`.
  It contains one edit call, a matching failed terminal outcome and a matching
  result whose `is_error` field was absent. The success in the other session
  cannot mask this failure through path deduplication.

Each `records` entry is a deliberately partial projection, with original
physical journal line in `source_line`. The actual call ID was replaced by
`CALL_EDIT` consistently; envelopes, timestamps, unrelated identifiers and
fields were omitted. The safe workspace path and test data were not taken from
a personal project. `workspace_replaced` is receipt metadata, not a native
journal field. `all_main_kind_counts` inventories payload type and event kind
pairs across each entire original main journal; empty strings represent absent
values in the inventory. Reminder child journals were inspected as well; none
contained an alternate event kind matching `tool_call`.

These observations cover the captured built-in edits and this release only.
They do not establish that alternate encodings cannot occur in other modes or
versions. Pending, cancelled and denied writes were not captured. If tests wrap
these selected fields into session envelopes, those envelopes are synthetic
and must be described as constructed from captured facts, not a full native
capture.
