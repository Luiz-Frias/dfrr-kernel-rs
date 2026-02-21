---
name: brainstorming-exit-gates
description: Guides structured brainstorming before creative work and reminds to run `just pc-full` after implementation. Use when creating features, building components, adding functionality, modifying behavior, or doing design exploration.
---

# Brainstorming Ideas Into Designs (Exit Gates)

## Overview

Help turn ideas into fully formed designs and specs through natural collaborative dialogue.

## The Process

**Understanding the idea:**
- Check out the current project state first (files, docs, recent commits)
- Ask questions one at a time to refine the idea
- Prefer multiple choice questions when possible, but open-ended is fine too
- Only one question per message - if a topic needs more exploration, break it into multiple questions
- Focus on understanding: purpose, constraints, success criteria

**Exploring approaches:**
- Propose 2-3 different approaches with trade-offs
- Present options conversationally with your recommendation and reasoning
- Lead with your recommended option and explain why

**Presenting the design:**
- Once you believe you understand what you're building, present the design
- Break it into sections of 200-300 words
- Ask after each section whether it looks right so far
- Cover: architecture, components, data flow, error handling, testing

## After the Design

**Implementation:**
- Ask: "Ready to set up for implementation?" & confirm instructions
- Remind to run `just pc-full` before completing the work

## Key Principles

- **One question at a time** - Don't overwhelm with multiple questions
- **Multiple choice preferred** - Easier to answer than open-ended when possible
- **YAGNI ruthlessly** - Remove unnecessary features from all designs
- **Explore alternatives** - Always propose 2-3 approaches before settling
- **Incremental validation** - Present design in sections, validate each
- **Be flexible** - Go back and clarify when something doesn't make sense
