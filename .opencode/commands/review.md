---
description: Review current staged and unstaged Git changes
agent: code-reviewer
---

Review ONLY the current staged and unstaged Git changes.

Instructions:
1. Determine whether the staged or unstaged diff is available.
2. If no changes exist, report:
   "Working tree is clean. Nothing to review."
   Stop immediately.
3. If the diff cannot be accessed because of tool permissions,
   report that limitation and stop.
4. Never substitute a general repository audit for a Git diff review.
5. If the diff is available, inspect the changed files and
   relevant surrounding code and tests.

Review for:
- Functional correctness.
- Regressions.
- Cross-layer contract inconsistencies.
- Security and validation weaknesses.
- Missing tests.

For each finding, provide:
- Severity: Critical / High / Medium / Low.
- Classification: Confirmed bug / Potential risk.
- Exact file and line.
- Evidence and impact.
- Suggested correction.

Do not modify files or run tests.

Finish with:
- Findings by severity.
- Areas reviewed.
- Limitations.
- Overall verdict.