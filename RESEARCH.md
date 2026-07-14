# RESEARCH — signals behind Development Experiment 005 (forkpoint)

Frontier sweep run on 2026-07-14 (AI/agents, MCP, dev-tool trends, observability,
emerging tech). Each signal is a link plus why it mattered to the idea selection.

## The problem this experiment attacks

Agent **behavioral non-determinism** is the standout 2026 reliability theme. Multiple
independent arXiv papers converge on the same finding, and the trace format needed to
study it was just standardized. Yet the available tooling stops at *detecting* flakiness
— nothing *localizes* it. That gap is the opening.

## Signals

1. **When Agents Disagree With Themselves: Measuring Behavioral Consistency in
   LLM-Based Agents** — arXiv:2602.11619.
   3,000 runs, 3 models, HotpotQA. ReAct agents yield 2.0–4.2 distinct action sequences
   per 10 runs; variance predicts failure (consistent 80–92% vs inconsistent 25–60%);
   **69% of divergence occurs at step 2, the first search query.**
   *Why it matters:* the core insight — divergence concentrates at specific early
   decision points — is directly operationalizable as a "find the fork step" tool.
   https://arxiv.org/abs/2602.11619

2. **How Consistent Are LLM Agents? Measuring Behavioral Reproducibility in Multi-Step
   Tool-Calling Pipelines** — arXiv:2605.28840.
   Systematically measures whether agents pick the *same tools, in the same order, with
   the same arguments* across identical invocations.
   *Why it matters:* names exactly the three axes forkpoint reports (tool set, order,
   arguments). https://arxiv.org/html/2605.28840

3. **Consistency as a Testable Property: Statistical Methods to Evaluate AI Agent
   Reliability** — arXiv:2605.10516.
   Decomposes reliability into observable (output-level) and internal (trajectory-level)
   consistency.
   *Why it matters:* validates trajectory-level analysis as the right altitude, which is
   precisely what the behavior tree operates on. https://arxiv.org/html/2605.10516v1

4. **When Agents Commit Too Soon: Diagnosing Premature Commitment in LLM Agents** —
   arXiv:2606.22936.
   Finds 32–55 percentage-point accuracy gaps between consistent and inconsistent runs.
   *Why it matters:* quantifies the cost of the very forks forkpoint surfaces.
   https://arxiv.org/pdf/2606.22936

5. **EvalView** — regression testing for AI agents (snapshot behavior, diff tool calls).
   Discovers and stores *multiple valid golden variants* (up to ~5) instead of one
   golden answer. https://github.com/hidai25/eval-view
   *Why it matters:* the closest prior art. It diffs a new run against stored goldens;
   it does **not** build a cross-run fork tree or localize the split point. forkpoint is
   a diagnostic *localizer*, not a snapshot gate — a materially different tool.

6. **AgentAssay: Token-Efficient Regression Testing for Non-Deterministic AI Agent
   Workflows** — arXiv:2603.02601.
   "Behavioral fingerprinting" for multivariate regression detection; 78–100% cost
   reduction at equivalent statistical guarantees; 86% detection power where binary
   testing has 0%. https://arxiv.org/html/2603.02601v1
   *Why it matters:* confirms statistical pass/fail is well-covered — leaving the
   *where/what* of divergence as the open, unserved question.

7. **OpenTelemetry gen_ai semantic conventions for tool-call spans.**
   OTel graduated CNCF and standardized GenAI conventions in 2026; tool execution spans
   use `gen_ai.operation.name = execute_tool`, `gen_ai.tool.name`, and
   `gen_ai.tool.call.arguments`. https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/
   *Why it matters:* a stable, vendor-neutral input format for traces means forkpoint can
   ingest real production traces from any instrumented agent — not a bespoke schema.

8. **OpenTelemetry graduation + GenAI observability (2026).**
   Standardized LLM/agent observability; each tool call, LLM invocation, and retrieval
   step becomes a child span. https://opentelemetry.io/blog/2026/genai-observability/
   *Why it matters:* the ecosystem now emits exactly the span trees forkpoint consumes.

9. **State of LLM observability 2026** — consolidation year (ClickHouse acquired Langfuse;
   Braintrust Series B) yet only ~15% of GenAI deployments instrument observability.
   https://openobserve.ai/blog/llm-observability-tools/
   *Why it matters:* dashboards show individual traces; none quantify *cross-run* fork
   structure as a first-class, CI-gateable metric. Clear whitespace.

10. **The Non-Determinism Problem: What It Takes to Evaluate Agents Reliably** —
    The Context Lab. Even at temperature 0, batch routing and server-side optimizations
    produce different tool-call paths; testing must treat non-determinism as a
    first-class property of the system under test, not suppress it.
    https://www.thecontextlab.ai/blog/non-determinism-problem-evaluating-agents-reliably
    *Why it matters:* argues for *characterizing the distribution* of behavior — the exact
    stance forkpoint takes (report the fork distribution, don't force one golden path).

11. **GitHub Trending (July 2026): agent orchestration + governance.**
    microsoft/agent-governance-toolkit (policy enforcement, reliability tooling),
    fleets-of-agents runners, local-first agent memory.
    https://startupcorners.com/digest/devtools-digest-2026-07-12
    *Why it matters:* governance/reliability tooling for autonomous agents is trending;
    a CI-gateable behavioral-stability metric fits the moment.

12. **The Remarkable Effectiveness of Natural Language Tools (NLT)** — arXiv:2607.03953.
    Replacing JSON tool calling with natural-language tool descriptions improved accuracy
    ~18.4pp across models, with lower variance.
    *Why it matters:* considered as an alternate idea; rejected because a prototype needs
    live LLM calls (paid APIs / secrets). Reinforced the decision to stay LLM-free and
    operate on *traces* instead.

## Idea selection

Scored candidates on novelty × usefulness × buildability-in-one-run (no paid APIs):

- **forkpoint — behavioral fork-point analyzer (chosen).** Novel angle (localize the
  split, don't just detect it), directly operationalizes signal #1, buildable
  deterministically from standardized OTel traces, LLM-free, high real-world CI value.
- *NLT converter* — needs live model calls. Rejected.
- *Semantic-cache safety auditor* — needs embeddings/models. Rejected.
- *MCP Tasks conformance kit* — strong but spec-heavy and risky to get exactly right in
  one unattended run; deferred.

Novelty vs. this repo's prior experiments (001 mcp-preflight, 002 mcp-chaos,
003 skill-collider, 004 context-xray): all four are **static analyzers of MCP/skill
manifests**. forkpoint operates on **runtime execution traces** and does
information-theoretic structural diffing — a materially different data object and method.
