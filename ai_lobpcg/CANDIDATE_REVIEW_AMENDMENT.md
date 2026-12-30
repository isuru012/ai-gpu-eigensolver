# Candidate review amendment v2

Researcher approval and a private registration bind the exact review implementation
and policy to the existing launch identity. The first affected evaluation is
Pair 1, Round 9, for both arms.

## Review rule

- The existing controller prepares the protected intake and supplies its
  registered parent. Screening parses the source without importing or executing
  it. It hashes both files and highlights source changes that may affect security,
  dependencies, solver invocation, precision, stopping, convergence tracking, or
  timing. The screen uses no performance or validation results, feedback packets,
  peer files, or holdout data.
- Automatic RUN requires successful generation and exact byte equality with the
  registered parent. The unchanged candidate still uses the reserved slot and the
  ordinary broker tests, measurements, and independent validation.
- A changed candidate can receive automatic RUN only for the exact
  `inline-ortho-qform-v1` substitution on the pinned original solver. Compare
  every candidate byte with the expected result after replacing precisely one
  call in the noninitial Rayleigh–Ritz branch of `_update_ortho`. Check the
  protected runtime's `_linalg_utils.py` SHA-256 against the reviewed version.
  Its `qform(A,S)` calls `bform(S,A,S)`, which evaluates
  `matmul(S.mT, matmul(A,S))`. The inlining preserves the same operands,
  FP64 rounding order and sparse dispatch. It removes Python calls and leaves
  the tracker, locking, eigenpair selection, and iteration logic untouched.
  Cache changes and edits to a different parent fall outside this rule.
- The isolated reviewer sees only the pinned parent method, exact replacement,
  and pinned utility functions. It uses the Responses API snapshot
  `gpt-5.4-mini-2026-03-17` with low reasoning effort, at most 768 output tokens,
  a 60-second deadline, no tools, no conversation reuse, and `store: false`.
  The exact prompt lives in the pinned adapter. Only an explicit, schema-valid
  agreement on the screened hashes permits automatic RUN. The adapter reads a
  researcher API key from `LOBPCG_REVIEW_API_KEY` in the launching process only,
  removes it before launching the existing session, and sends it to the
  reviewer transport over stdin. The three restricted Windows accounts never
  receive it. API access and billing are separate from the agents' Codex access.
  A missing key, rejected request, timeout, or malformed response leaves
  changed code subject to manual review. No request is retried automatically.
- All other changed candidates require a decision in the same researcher
  terminal. Compare each with its parent. Check for external I/O, unintended
  dependencies or dynamic execution, measurement or validator interference, and
  changes to mathematical invariants or the public solver/tracker contract.
  Consider permitted changes such as equivalent operator-product reuse or
  temporary allocation removal. Flag suspicious or uncertain changes for closer
  review before RUN, reject prohibited edits with SKIP, and pause with EXIT.
  Static findings assist review and confer no safety or numerical guarantee.
- For both arms, rehash the files before returning the decision and save a private
  per-review record in the protected intake. Record the approval digest, exact
  source hashes, review rule, flags, reviewer decision, elapsed time, available
  token counts, and final disposition. Keep these records out
  of agent workspaces and feedback. The existing controller retains authority over
  reservations, budget gates, any subsequent evaluation, and feedback release.

## Scientific implications

The first 16 closed slots used the original review policy. Report the exact
activation boundary, disaggregate automatic and manual reviews, and report
review-related exclusions separately from numerical and infrastructure failures.
Apply the same criteria and disclosure rules to both arms. A change in review
policy during the campaign limits interpretation even with a common rule. Report
unchanged candidates separately as repeated parent implementations. A descriptive
sensitivity analysis can exclude them from implementation-novelty summaries.
Retain all attempts in the primary dataset and apply the frozen nomination rule.
