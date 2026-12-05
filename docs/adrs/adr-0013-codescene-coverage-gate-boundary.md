# Architectural decision record (ADR) 013: CodeScene coverage gates are not a pull-request dependency

## Status

Accepted - 2026-12-05: pull-request CI measures coverage locally; CodeScene
publication stays on the trunk workflow, and hosted coverage gates remain
owner-managed reporting rather than a merge gate.

## Date

2026-12-05

## Context and problem statement

On 2026-09-23, the `build-test` job for PR #282 failed at the "Check coverage
against CodeScene gates" step. The step reported that the project configuration
returned by the coverage service lacked a `gates` section; it did not report a
coverage-threshold violation. The pull request changed Dependabot configuration
only, so its patch could not have configured the service.

The fault is reproducible with a read-only request to the CodeScene coverage
service. The project-config endpoint for Chutoro's project returns HTTP 200
with a zero-length body:

```sh
curl -fsS -H "Authorization: Bearer ${CS_ACCESS_TOKEN}" \
  https://api.codescene.io/v2/code-coverage/projects/71838/config
```

`cs-coverage check` treats that empty document as invalid and exits 1:

```plaintext
HTTP call succeeded, but the received project-config isn't valid. Lacks the
gates configuration.
```

CodeScene configures coverage gates in its user interface at two levels: an
organization-wide default and a per-project override. The repository has no
configuration-as-code file for coverage gates. The checked-in
`.codescene/code-health-rules.json` configures Code Health rule overrides, not
coverage gates, and the public CodeScene REST API exposes no write endpoint for
coverage-gate settings. Restoring the hosted document therefore belongs to the
CodeScene project owner, operating in the CodeScene UI.

The repository had already removed the failing step. CV-005, adopted in #274,
deleted the `cs-coverage check` step from `ci.yml`, the pull-request workflow,
and left `coverage-main.yml` as the sole CodeScene publisher. Pull-request
coverage is measured by the local ratchet instead. PR #282's final head passed
`build-test` without any CodeScene step, and the repository ruleset for `main`
requires `build-test` and `verus-proofs`, not a CodeScene check.

Issue #283 asks an owner to restore the hosted gates and rerun the failed
`build-test` job until the coverage check reaches a real threshold verdict. The
repository cannot perform the hosted write, and the step whose rerun the issue
requests no longer exists. The question for this decision is therefore what the
repository should depend on, not how it should reproduce a removed step.

## Decision drivers

- A pull request must not fail because an external service is misconfigured,
  unavailable, or holding a rotated credential.
- A configuration error must not be presented as a coverage verdict.
- Workspace coverage should still be measured and compared with a baseline
  that the repository controls.
- Hosted CodeScene settings have one owner surface, the CodeScene UI, and no
  repository file can restore them.
- Required status checks must be reproducible from the repository and its
  pinned actions.

## Options considered

### Option A: restore the hosted gates and reinstate the pull-request check

Rejected. It requires an owner action in the CodeScene UI, reverses CV-005, and
makes every pull request depend on a hosted service and a credential again. The
repository would still be unable to test the hosted configuration from a pull
request, because CV-005 forbids the credential there.

### Option B: check a coverage-gates configuration into the repository

Rejected. CodeScene provides configuration as code for Code Health gates, not
for coverage gates. A checked-in file would not be read by the coverage
service, so it would document an intention without restoring the hosted
document.

### Option C: keep the coverage boundary and document the owner procedure

Accepted. Pull-request CI keeps the local ratchet and publishes nothing.
`coverage-main.yml` keeps the trunk-only upload. The hosted gates remain an
owner-managed reporting surface, and the repository records how to diagnose and
restore them without making them a merge dependency.

| Topic                | A: reinstate the check           | B: checked-in gates file    | C: current boundary       |
| -------------------- | -------------------------------- | --------------------------- | ------------------------- |
| Hosted repair needed | Yes, by the project owner        | No, but the file is ignored | Only for hosted reporting |
| Pull-request risk    | External service and credential  | None                        | None                      |
| Coverage verdict     | CodeScene, when it reaches a run | None                        | Local ratchet             |
| Reverses CV-005      | Yes                              | No                          | No                        |
| Repository-testable  | Only the workflow shape          | Not the hosted effect       | Yes                       |

_Table 1: Comparison of reinstating the hosted check, checking in an unread
configuration, and keeping the current coverage boundary._

## Decision outcome

Adopt Option C. The normative requirements are:

- No workflow reachable from a pull request may invoke CodeScene, run a
  `cs-coverage` command, or hold `CS_ACCESS_TOKEN`. CV-005 and
  `make test-workflow-contracts` enforce the boundary.
- `build-test` continues to call `generate-coverage` with
  `with-ratchet: true` and `publish-artefact: 'false'`.
- `coverage-main.yml` remains the only workflow that uploads coverage to
  CodeScene, and only for `main`, whether by a push or a manual dispatch.
- Restoring the hosted gates is an owner action for CodeScene's reporting and
  any hosted coverage check. It does not create a required check in this
  repository, and the repository does not wait for it.
- Reintroducing a pull-request CodeScene check would require a superseding ADR
  and a corresponding CV-005 contract change.

The diagnostic command and the restoration procedure are recorded under "Who
may publish coverage" in the
[developers' guide](../developers-guide.md#who-may-publish-coverage).

## Consequences

- The original completion criterion in #283, a rerun of `build-test` that
  reaches a CodeScene threshold verdict, is superseded. The step is gone, and
  no required check depends on it.
- A misconfigured or unavailable CodeScene project can no longer turn a pull
  request red.
- Coverage regression protection comes from the local ratchet. It fails a build
  whose workspace coverage falls below the 85% floor when the baseline is above
  that floor, or more than one percentage point below the baseline when the
  baseline is at or below the floor.
- CodeScene's coverage views and any hosted coverage check remain useful for
  reporting. They are not merge gates.
- The hosted project configuration remains empty until an owner saves it. The
  diagnostic request will keep returning a zero-length body until then.

## Known risks and limitations

- **Different metrics.** The local ratchet compares the workspace coverage
  percentage with a repository baseline. A baseline above the 85% floor passes
  whenever coverage stays at or above the floor, with a warning when it drops
  more than one point; a baseline at or below the floor allows any increase and
  rejects a decrease of more than one point. It is not a changed-line or
  new-code gate, it does not enforce the hosted overall threshold, and it does
  not share CodeScene's exclusion configuration.
- **Metric drift.** Changes to coverage instrumentation or the baseline can
  move the ratchet independently of CodeScene's reported coverage.
- **A missing baseline looks like a pass.** The action restores the baseline
  from a cache and treats a missing or invalid baseline as 0%. A run with no
  restored baseline therefore passes at any coverage and cannot detect a
  regression. The `ratchet-cache.restore=<state>` metric alone cannot
  distinguish a successful prefix restore (`cache-hit=false`) from no restore;
  use the cache restore log or matched key together with the printed
  `Baseline coverage` value, and treat a 0% baseline as no comparison.
- **Hosted state is invisible to CI.** A future hosted change cannot be caught
  by a pull request because the credential is deliberately unreachable there.
  The owner procedure is the only check on that state.
- **Configuration as code could change the answer.** If CodeScene adds a
  supported repository file for coverage gates, a superseding ADR should decide
  whether to adopt it.

## Validation evidence

- The read-only project-config request returns HTTP 200 with
  `Content-Length: 0` for project 71838.
- Running `cs-coverage check` against a minimal LCOV report with
  `CS_PROJECT_URL` set to the project URL exits 1 with the "Lacks the gates
  configuration" warning.
- Five other projects on the same account return a `gates` array with an
  overall-coverage threshold of 80 and a new-and-changed-code threshold of 95,
  both disabled. That is the shape the coverage service expects; it is not a
  verdict for Chutoro.
- PR #282's final head `6fc801bc` passed `build-test` with no CodeScene step.
- The `main` ruleset requires `build-test` and `verus-proofs` only.
- `make test-workflow-contracts` passes with the CV-005 boundary contracts.

## References

- [Issue #283: restore CodeScene gates configuration for coverage checks](https://github.com/leynos/chutoro/issues/283)
- [PR #282: track Rust toolchain updates in Dependabot](https://github.com/leynos/chutoro/pull/282)
- [PR #274: leave the coverage publication surface to main](https://github.com/leynos/chutoro/pull/274)
- [Failed run 35903603321, job 107325607661](https://github.com/leynos/chutoro/actions/runs/35903603321/job/107325607661)
- [CodeScene: check code coverage in pull and merge requests](https://codescene.io/docs/guides/code-coverage-gates/check-code-coverage-in-pull-and-merge-requests.html)
- [CodeScene: public REST API](https://codescene.io/docs/integrations/rest-api.html)
- [Developers' guide: who may publish coverage](../developers-guide.md#who-may-publish-coverage)
