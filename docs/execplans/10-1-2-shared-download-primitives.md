# Execution plan (ExecPlan): roadmap 10.1.2 shared download primitives

Roadmap item: 10.1.2. Requires 10.1.1 (complete). Blocks 10.1.3, 10.1.4,
10.1.5, and the whole of §10.3.

Status: APPROVED (2026-12-14 by the user). Delivered as three sequential pull
requests under this single roadmap checkbox; Stage A is in the in-flight pull
request and Stages B and C are not yet started.

Roadmap 10.1.2 is delivered as three per-stage ExecPlans, one per pull request,
so that each delivery is assessed against the whole of its own plan:

- [Stage A — integrity domain and pin contract](
  10-1-2-stage-a-integrity-domain.md): milestones M2 to M5. In progress; the
  integrity domain, the error redesign, the pin contract, and the Stage A
  validation ship in the in-flight pull request.
- [Stage B — resumable transfer](
  10-1-2-stage-b-resumable-transfer.md): milestones M6 to M11. Approved, not
  started; the transfer domain, the Verus jitter proof, the adapters, the
  context wiring, and the transfer tests.
- [Stage C — archives, documentation, final validation](
  10-1-2-stage-c-archives.md): milestones M12 to M16. Approved, not started;
  the archive domain and adapters, the milestone-wide documentation (M15), and
  the final validation that ticks roadmap 10.1.2 (M16).

The single plan these replace remains in this file's Git history. Each stage
plan stands alone, with its own Constraints, Tolerances, Risks, Progress,
Decision log, Context, Interfaces, and Revision note; decisions that span
stages are cross-referenced between the plans by relative path. The roadmap
checkbox is ticked only at Stage C's M16, when all three pull requests have
landed.

Baseline shared by all three plans: `main` at `832e7bfb` (rebased 2026-12-13;
previously `f8b48922` on 2026-12-10).
