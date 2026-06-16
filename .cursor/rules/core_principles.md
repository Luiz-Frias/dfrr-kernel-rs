<!--
Tier-0 (always-on) — plain .md mirror of core_principles.mdc.
Claude Code & Codex auto-load plain .md rule files placed under .claude/rules
(symlink -> ../.cursor/rules). They do NOT parse Cursor's .mdc frontmatter, so
this .md twin makes the universal design principles visible to both agents.
The .mdc original remains the Cursor source of truth — do not delete it.
-->
# Software Design Principles (Tier-0, always-on)

Single Responsibility Principle (SRP): Each module or class should have responsibility over a single part of the functionality.
Open-Closed Principle (OCP): Software entities should be open for extension but closed for modification.
Liskov Substitution Principle (LSP): Objects of a superclass should be replaceable with objects of a subclass without affecting correctness.
Interface Segregation Principle (ISP): Clients should not be forced to depend on interfaces they do not use.
Dependency Inversion Principle (DIP): Depend on abstractions, not on concrete implementations.
DRY (Don't Repeat Yourself): Avoid duplication by abstracting common functionality.
KISS (Keep It Simple, Stupid): Simplicity should be a key goal in design.
YAGNI (You Aren't Gonna Need It): Do not add functionality until it is necessary.

Systems Thinking and Complexity
Feedback Loops: Use feedback to adjust and improve system behavior.
Emergent Behavior: Recognize that complex behaviors can arise from simple interactions.
Boundary Management: Clearly define and manage system boundaries.
Root Cause Analysis: Identify fundamental causes of problems rather than symptoms.
Constraint Identification: Recognize and address limiting factors within systems.
Solution Construction: Build solutions that address identified constraints and root causes.

Architecture and Orchestration
Capability Isolation: Separate distinct capabilities to reduce coupling.
Orchestration Patterns: Manage interactions between components effectively.
Error Handling: Design robust mechanisms to detect and manage errors.
Self-Healing: Enable systems to recover automatically from faults.
Observability: Ensure systems provide insight into their internal state and behavior.

Security Principles
Security: Protect systems against threats and vulnerabilities.
Defense in Depth: Employ multiple layers of security controls.
Zero Trust Architecture: Assume no implicit trust; verify everything.
Security by Design: Integrate security considerations from the start.
Compliance: Adhere to relevant laws, standards, and regulations.

Infrastructure and Deployment
Infrastructure as Code: Manage infrastructure through code for consistency and repeatability.
Containerization: Use containers to package and deploy applications.
Service Mesh: Manage service-to-service communication in microservices.
Twelve-Factor App: Follow best practices for building scalable web apps.
Event-Driven Architecture: Design systems that react to events asynchronously.

Performance and Optimization
Benchmarking: Measure system performance against standards.
Optimization Strategy: Plan and implement performance improvements.
Memory Efficiency: Use memory resources effectively.
CPU Optimization: Enhance processing efficiency.

Testing and Quality Assurance
Test Pyramid: Structure tests to balance speed and coverage.
Test-Driven Development: Write tests before code to guide design.
Static Analysis: Analyze code for errors without executing it.
Code Review: Peer review code to improve quality and share knowledge.

Documentation and Knowledge Management
Living Documentation: Maintain up-to-date and evolving documentation.
Knowledge Sharing: Promote the exchange of information within teams.
Continuous Improvement: Regularly refine processes and practices.
Agile Principles: Embrace iterative development, collaboration, and responsiveness to change.

This structured categorization helps in understanding each principle within its relevant context, making it easier to apply them effectively in software development and system design.
