# Implement FOR-$ARGUMENTS

Composed workflow: gather context + review patterns + implement + ship.

## Phase 1: Context (composes /gather-context and /review-patterns)

1. Run /gather-context $ARGUMENTS
2. Run /review-patterns with the scope from the Linear issue
3. Present findings and ask for alignment before proceeding

## Phase 2: Branch + Linear Status

1. Update Linear issue FOR-$ARGUMENTS status to **In Progress**
2. Determine the correct parent branch:
   - Check if this issue is blocked-by another issue
   - If blocked-by has an active branch, stack on top of it
   - Otherwise, stack on the current feature branch or main
3. Create branch: `gt create luizf35/for-$ARGUMENTS-<slug> --no-interactive`
4. Verify with `gt log -s`

## Phase 3: Implement

1. Write code following the patterns identified in Phase 1
2. Follow the prototype -> test -> harden -> expand loop from module 11
3. Run `just fmt` after each file change
4. Run `cargo clippy --lib` to catch issues early

## Phase 4: Verify + Commit

1. Run `just pc` (pre-commit gate: fmt + clippy + nextest unit)
2. Fix any failures
3. Stage specific files (not git add -A)
4. Commit with conventional commit format: `<type>(<scope>): <subject>\n\nCloses: FOR-$ARGUMENTS`

## Phase 5: Ship

1. Publish via Graphite (always use gt, never manual git push + gh pr create):
   - `gt submit --publish --no-edit --no-interactive`
2. If the post-commit auto-create-pr hook already fired, `gt submit` syncs instead of creating.
3. Update Linear issue FOR-$ARGUMENTS status to **In Review**
4. Post update comment to Linear issue FOR-$ARGUMENTS with:
   - What shipped (commit hash, key changes)
   - Files modified
   - Validation steps completed
   - Acceptance criteria status

## Phase 6: Post-Review

When code review (automated or human) returns:

- **Clean**: Proceed to fold/merge per the parent branch workflow.
- **Bugs found**: Use `/review-fix $ARGUMENTS` to triage + fix.
  - Default: fixes are local branches, folded before publish (automated review on parent diff).
  - If user requests `--isolate`: sub-PRs published for human review, then fold + cleanup stale PRs via `gh pr close <PR#> --delete-branch`.

## Graphite conventions

- Always use `gt submit --publish` for push + PR creation (never `git push` + `gh pr create`)
- `gt fold` is local-only — folded branches' remote PRs stay open and must be closed via `gh pr close`
- `gt repo sync` pulls remote state locally (prunes merged branches) — run after GUI merges
