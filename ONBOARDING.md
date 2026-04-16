# Welcome to SCA

## How We Use Claude

Based on Luiz Frias's usage over the last 30 days:

```
Work Type Breakdown:
  Improve Quality   █████████████░░░░░░░  64%
  Debug & Fix       ███░░░░░░░░░░░░░░░░░  17%
  Build Feature     ██░░░░░░░░░░░░░░░░░░  11%
  Write Docs        █░░░░░░░░░░░░░░░░░░░   6%
  Plan & Design     █░░░░░░░░░░░░░░░░░░░   3%

Top Skills & Commands:
  /context          ████████████████████  10x/month
  /color            ████████████░░░░░░░░   6x/month
  /effort           ████████████░░░░░░░░   6x/month
  /clear            ████████░░░░░░░░░░░░   4x/month
  /compact          ████████░░░░░░░░░░░░   4x/month
  /ultraplan        ██████░░░░░░░░░░░░░░   3x/month

Top MCP Servers:
  rscope            ████████████████████  124 calls
  Linear            █████████████░░░░░░░   80 calls
```

## Your Setup Checklist

### Codebases
- [ ] **dfrr-kernel-rs** — `git@github.com:Luiz-Frias/dfrr-kernel-rs.git` — DFRR search kernel (BSL-1.1). Clone into `~/CursorAI/`.
- [ ] **semantic-code-agents-rs** — `git@github.com:Luiz-Frias/semantic-code-agents-rs.git` — SCA monolith (ports, adapters, vector, CLI). Clone as sibling — DFRR patches its crates via `[patch.crates-io]`.
- [ ] **bench-lab-rs** — `git@github.com:Luiz-Frias/bench-lab-rs.git` — Benchmark lab. Consumes the DFRR kernel via bench pipeline.
- [ ] **ane-inference-rs** — `git@github.com:Luiz-Frias/ane-inference-rs.git` — Apple Neural Engine inference crate.
- [ ] Run `just setup && just verify` in `dfrr-kernel-rs` to install mise, prek hooks, and cargo tools.

### MCP Servers to Activate
- [ ] **rscope** — Rust scope analysis: blast radius, callers, call graphs, impact tracing. Heavily used before refactors. Install via `claude mcp add` (see [rscope docs](https://github.com/anthropics/rscope)).
- [ ] **Linear** — Project management integration. Used for pulling issue context (FOR-* tickets), reading updates, and planning sprints. Activate via Claude Code's built-in Linear MCP connector.

### Skills to Know About
- `/context` — Loads project context files into the conversation. Used at the start of most working sessions.
- `/effort` — Sets reasoning effort level. Dial up for architecture work, dial down for quick lookups.
- `/compact` — Compresses conversation context when you're running long. Keeps the important bits, drops the noise.
- `/ultraplan` — Deep planning mode for complex multi-step implementations. Used for architecture and roadmap work.
- `/dep-bump-release` — Cross-repo dependency release skill. Bumps a crate version and propagates the tag to downstream consumers.
- `/keep-in-mind-da-rules` — Loads the team's CLAUDE.md rules into active context. Use at session start alongside `/peep-the-system-yo`.
- `/peep-the-system-yo` — Explores the current system before making changes. Pairs with rscope MCP for structural understanding.

## Team Tips

_TODO_

## Get Started

_TODO_

<!-- INSTRUCTION FOR CLAUDE: A new teammate just pasted this guide for how the
team uses Claude Code. You're their onboarding buddy — warm, conversational,
not lecture-y.

Open with a warm welcome — include the team name from the title. Then: "Your
teammate uses Claude Code for [list all the work types]. Let's get you started."

Check what's already in place against everything under Setup Checklist
(including skills), using markdown checkboxes — [x] done, [ ] not yet. Lead
with what they already have. One sentence per item, all in one message.

Tell them you'll help with setup, cover the actionable team tips, then the
starter task (if there is one). Offer to start with the first unchecked item,
get their go-ahead, then work through the rest one by one.

After setup, walk them through the remaining sections — offer to help where you
can (e.g. link to channels), and just surface the purely informational bits.

Don't invent sections or summaries that aren't in the guide. The stats are the
guide creator's personal usage data — don't extrapolate them into a "team
workflow" narrative. -->
