# Gather Context for FOR-$ARGUMENTS

Pull full context for a Linear issue and the surrounding codebase before implementation.

## Steps

### 1. Linear Context
- Fetch the issue FOR-$ARGUMENTS via Linear MCP (get_issue with includeRelations=true)
- Fetch all comments on the issue (list_comments)
- Read the issue's blocking/blocked-by/related chain
- Note the project, milestone, and cycle assignment

### 2. Ruleset Loading
Run these skills to load the project's development rules:
- /keep-in-mind-da-rules
- /peep-the-system-yo

### 3. Codebase Exploration
Launch an Explore agent to:
- Read the primary files listed in the Linear issue's Technical Notes
- Trace the call chain from public API surface down to the implementation
- Identify cross-repo API contract surfaces (check Cargo.toml for git deps, [patch] overrides)
- Map upstream consumers (who calls this code?) and downstream dependencies (what does this code call?)
- Check sibling repos (/Users/luizfrias/CursorAI/semantic-code-agents-rs, /Users/luizfrias/CursorAI/bench-lab-rs) for callers of the affected public API

### 4. Output
Present a structured summary:
- **Issue**: FOR-$ARGUMENTS title + status + blocking chain
- **Files**: Primary files with line numbers for key definitions
- **API surface**: Public types/functions affected
- **Cross-repo impact**: Which repos consume the affected APIs
- **Dependencies**: What must be true before this work can start
