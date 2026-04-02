# Fix Review Comment on FOR-$ARGUMENTS

Post-code-review workflow: create sub-issue + fix + fold + ship.

Default: fold before publish (automated review sees consolidated diff on parent PR).
If the user explicitly requests isolated sub-PR review, use `--isolate` flag behavior.

## Phase 1: Triage

1. Read the review comment(s) provided by the user
2. For EACH comment, classify:
   - **Fix**: correctness bug or missing edge case
   - **Redesign**: architectural issue requiring structural change
   - **Patch**: cosmetic or style adjustment
3. Present analysis with reasoning — challenge patches that should be redesigns
4. Ask for alignment before proceeding

## Phase 2: Sub-issue + Branch

For each approved fix:

1. Create a sub-issue in Linear:
   - Parent: FOR-$ARGUMENTS
   - Title: `[dfrr/<scope>] <description>`
   - Status: **In Progress**
   - Labels: inherit from parent + Bug/refactor as appropriate
2. Create stacked branch: `gt create luizf35/for-<N>-<slug> --no-interactive`
3. Do NOT publish yet — sub-branches stay local until fold.

## Phase 3: Implement + Commit

For each sub-branch:

1. Apply the fix
2. Add regression test if the fix is correctness-related
3. Run `cargo clippy --lib` + targeted `cargo nextest run --lib -E 'test(<pattern>)'`
4. Run `just fmt`
5. Stage + commit with `Closes: FOR-<N>`
6. Update Linear sub-issue status → **Done**

If multiple fixes: repeat Phase 2-3 for each, stacking sequentially.

## Phase 4: Fold + Ship

After all fixes are committed locally:

1. Fold each sub-branch into the parent (closest to parent first):
   - `gt checkout <sub-branch>`
   - `gt fold --no-interactive`
2. Verify clean stack: `gt log -s` should show only the parent with new commits
3. Submit the updated parent PR:
   - `gt submit --no-edit --no-interactive`
4. Automated review (CodeRabbit, Codex) re-triggers on the updated parent PR diff
5. Post comment on parent FOR-$ARGUMENTS in Linear summarizing all fixes

## Phase 4-ALT: Isolated Sub-PR Review (only if user requests --isolate)

Use this ONLY when human review of each fix in isolation is needed:

1. Check if downstream branches exist: `gt log -s`
2. If children exist, restack: `gt move --source <child> --onto <this-branch> --no-interactive`
3. Publish sub-PRs: `gt submit --publish --no-edit --no-interactive`
4. Update Linear sub-issue status → **In Review**
5. Wait for review approval on each sub-PR
6. THEN fold (Phase 5-ALT below)

## Phase 5-ALT: Fold After Isolated Review

Only needed if Phase 4-ALT was used:

1. Fold each sub-branch (closest to parent first):
   - `gt checkout <sub-branch>`
   - `gt fold --no-interactive`
2. Submit updated parent: `gt submit --no-edit --no-interactive --no-verify`
3. **Clean up stale remote PRs** (gt fold is local-only, remote PRs linger):
   - `gh pr close <PR#> --delete-branch` for each folded sub-branch PR
4. Verify: `gt log -s` should show only the parent
5. Post summary comment on parent Linear issue

## If automated review finds ANOTHER bug after fold

Repeat from Phase 2 — the cycle is:
`branch → fix → commit → fold → submit → re-review → (bug?) → repeat`
