#!/usr/bin/env bash
# linear-status-update.sh — Move a Linear issue to a target workflow state.
#
# Usage: linear-status-update.sh [--state "In Review"]
#
# Extracts FOR-<N> from the current git branch name, checks if a PR exists,
# and updates the Linear issue status via the GraphQL API.
#
# Required env:
#   PC_LINEAR_API_KEY — Personal API key from https://linear.app/settings/api
#   jq — JSON processor (https://jqlang.github.io/jq/)
#
# Optional:
#   --state <name>  Target workflow state (default: "In Review")
#
# Exit codes:
#   0  Success or graceful skip (no branch, no API key, no PR, non-FOR branch)
#   1  API error (logged to stderr, does not block git operations)

set -euo pipefail

TARGET_STATE="In Review"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state)
      if [[ -z "${2:-}" ]] || [[ "${2:-}" == -* ]]; then
        echo "Error: --state requires a non-empty value" >&2
        exit 1
      fi
      TARGET_STATE="$2"
      shift 2
      ;;
    *) shift ;;
  esac
done

# ── Guard: required env ──────────────────────────────────────────────────────
branch=$(git branch --show-current 2>/dev/null || true)
if [[ -z "$branch" ]]; then exit 0; fi
if [[ -z "${PC_LINEAR_API_KEY:-}" ]]; then exit 0; fi

# ── Guard: FOR-* branch only ────────────────────────────────────────────────
if [[ ! "$branch" =~ for-([0-9]+) ]]; then exit 0; fi
issue_identifier="FOR-${BASH_REMATCH[1]}"

# ── Guard: PR must exist ────────────────────────────────────────────────────
if ! command -v gh >/dev/null 2>&1; then exit 0; fi
has_pr=$(gh pr list --head "$branch" --json number --jq length 2>/dev/null || echo "0")
if [[ "$has_pr" -eq 0 ]]; then exit 0; fi

# ── Resolve Linear issue UUID ───────────────────────────────────────────────
issue_query=$(cat <<GRAPHQL
{
  "query": "{ issue(id: \"${issue_identifier}\") { id team { id } } }"
}
GRAPHQL
)

issue_response=$(curl -s -X POST https://api.linear.app/graphql \
  -H "Content-Type: application/json" \
  -H "Authorization: ${PC_LINEAR_API_KEY}" \
  -d "$issue_query" 2>/dev/null || true)

issue_uuid=$(echo "$issue_response" | jq -r '.data.issue.id // empty' 2>/dev/null || true)
issue_team_id=$(echo "$issue_response" | jq -r '.data.issue.team.id // empty' 2>/dev/null || true)

if [[ -z "$issue_uuid" || -z "$issue_team_id" ]]; then
  echo "  linear-status-update: could not resolve issue '${issue_identifier}'" >&2
  exit 0
fi

# ── Resolve workflow state ID ───────────────────────────────────────────────
state_query=$(cat <<GRAPHQL
{
  "query": "{ workflowStates(filter: { name: { eq: \"${TARGET_STATE}\" }, team: { id: { eq: \"${issue_team_id}\" } } }) { nodes { id name } } }"
}
GRAPHQL
)

state_response=$(curl -s -X POST https://api.linear.app/graphql \
  -H "Content-Type: application/json" \
  -H "Authorization: ${PC_LINEAR_API_KEY}" \
  -d "$state_query" 2>/dev/null || true)

state_id=$(echo "$state_response" | jq -r '.data.workflowStates.nodes[0].id // empty' 2>/dev/null || true)

if [[ -z "$state_id" ]]; then
  echo "  linear-status-update: could not resolve state '${TARGET_STATE}'" >&2
  exit 0
fi

# ── Update issue status ─────────────────────────────────────────────────────
update_query=$(cat <<GRAPHQL
{
  "query": "mutation { issueUpdate(id: \"${issue_uuid}\", input: { stateId: \"${state_id}\" }) { success issue { identifier state { name } } } }"
}
GRAPHQL
)

update_response=$(curl -s -X POST https://api.linear.app/graphql \
  -H "Content-Type: application/json" \
  -H "Authorization: ${PC_LINEAR_API_KEY}" \
  -d "$update_query" 2>/dev/null || true)

success=$(echo "$update_response" | jq -r '
  if .data.issueUpdate.success then
    "\(.data.issueUpdate.issue.identifier) -> \(.data.issueUpdate.issue.state.name)"
  else
    empty
  end
' 2>/dev/null || true)

if [[ -n "$success" ]]; then
  echo "  linear-status-update: ${success}"
fi
