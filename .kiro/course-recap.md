# Interview Recap — Multi-Agent Systems and Protocol Integration on AWS

One block per topic. Each block: **the idea** in a sentence, **the mechanism** that makes it work,
**the keywords** an interviewer listens for, and **the trap** — the thing that separates having built it
from having read about it. Dense on purpose. For depth, go to `course-notes.md`.

Covers the Strands Agents SDK + Amazon Bedrock AgentCore stack. Models used throughout: Nova Lite
(fast, cheap, classification), Nova Pro (balanced, drafting), Claude Sonnet (reasoning, synthesis).

---

## 0. The core thesis

**Idea.** A single agent degrades as scope grows — handles one task well, blurs on the second,
hallucinates by the third. Prompting harder doesn't fix it. The fix is architectural: smaller surface
per model, several models, a coordinator.

**Mechanism.** Decompose into single-responsibility agents, each with one model + one prompt + one tool.
A coordinator — plain Python, not an LLM — sequences them and passes data between them.

**Keywords.** Single-responsibility agent · coordinator pattern · decomposition · surface area ·
model-task matching.

**Trap.** "Multi-agent" is not the goal; it's the consequence of needing bounded scope per model. If
one agent can do it reliably, use one agent.

---

## 1. Sequential coordinator pattern

**Idea.** Chain agents so each one's output is the next one's input. The coordinator is a function,
not an agent — no model, no prompt, a fixed recipe.

**Mechanism.**
- `build_*()` functions return a fresh `Agent` per request (avoids context bleed between runs).
- Each tool writes its structured result to a **shared dict** (`_tool_results["key"] = json`) before
  returning. The coordinator reads the dict, **never parses the LLM's prose**.
- System prompts state the job *and forbid the other jobs* ("Do NOT classify urgency or book appointments").
- `temperature=0.0` for deterministic routing.

**Keywords.** Prompt chaining · fresh instance per request · tool-writes-coordinator-reads · negative
instructions in prompts · `@tool` decorator · `BedrockModel` · `Agent(model, system_prompt, tools)`.

**Trap.** Data flows *out* of a worker via the shared dict (deterministic), but *into* a worker via the
prompt string (LLM-mediated — the model has to re-extract values from prose and pass them to its tool).
The way-in half is the weaker link; that's why every system prompt spells out exactly which tool to call
with which value.

---

## 2. Multi-model systems

**Idea.** Not every step needs the frontier model. Match model to task: cheap/fast where you can,
powerful only where you must.

**Mechanism.** Same coordinator shape as §1, but each `build_*()` reads a different model ID from an
env var. Temperature scales with the task too: 0.0 classification → 0.1 structured analysis → 0.3
natural-sounding prose.

| Task shape | Model | Why |
|---|---|---|
| classification, routing | Nova Lite | pick one of few labels; no reasoning needed |
| deep reasoning, synthesis | Claude Sonnet | the step that actually thinks |
| drafting, communication | Nova Pro | good-enough prose at a fraction of Sonnet's cost |

**Keywords.** Model-task matching · config-not-code · `os.environ.get("MODEL_ID", default)` · the 80/20
rule (most calls are routing/comms; reserve Sonnet for the reasoning hot path).

**Trap.** Cost claims are *computed*, not fixed. The course's "80% savings" was actually ~58% when you
rerun its own formula. Always re-derive from current pricing. At scale, one Sonnet agent on 30% of
traffic can be 70–97% of the bill (Module 10: $5,850 of $6,000).

---

## 3. Parallelization

**Idea.** When subtasks are independent, run them concurrently. Total time = slowest task, not the sum.
Not just for speed — identical tasks run N ways + voting buys *reliability*.

**Mechanism.** `ThreadPoolExecutor(max_workers=N)` + `as_completed()` + the **dict-of-futures idiom**
(`{executor.submit(fn): "label"}`) to recover task identity from out-of-order completion. Threads are
right because LLM calls are I/O-bound — the GIL releases while waiting on Bedrock.

**Decomposition strategies:** sectioning/sharding (split a big input) · aspect-based (same input,
different questions) · identical tasks (same task N times for voting/diversity).

**Aggregation strategies:** concatenation · comparison/selection · voting/majority · synthesizer LLM.

**Keywords.** Scatter-gather · subtask independence (the golden rule) · specialist + synthesizer ·
analysis parallel, synthesis sequential · `concurrent.futures` · Future · `.result()` re-raises
worker exceptions.

**Traps.**
- Give each concurrent writer its own slot (separate dicts, or distinct keys in one dict). Never two
  threads on the same key.
- The synthesizer puts a model back in the coordination layer — the one deliberate exception to
  "coordinator is plain Python," because prose analyses can't be combined by a dict lookup.
- Speedup is capped by the sequential part. A synthesis step added to both sides of the comparison pulls
  the ratio toward 1. Measure the phase you parallelized, not the whole pipeline.
- A step that reads other steps' outputs is *not* independent — don't fan it out (Module 6's
  StatusTracker).

---

## 4. Orchestration: sequential + parallel + conditional

**Idea.** Real workflows need all three patterns at once, chosen *per phase* by dependency shape.
Dependent → sequential. Independent → parallel. Data-dependent path → conditional.

**Mechanism.** One Python orchestrator function with three phases. Phase 3 is an `if/elif` on a data
field — a code decision, not an LLM decision. The **gate** variant: a sequential precondition that
`return`s early on failure, so nothing downstream runs (saves compute on doomed work).

**Keywords.** Deterministic workflow · chains / gates / fan-out / routing (the four building blocks) ·
early return · `run_agent_with_retry` with exponential backoff (1s, 2s, 4s).

**Traps.**
- **A tool that returns an error has not failed** — it has *succeeded at returning an error*. Retry
  wrappers catch *exceptions*; a returned error dict is a normal result. If you want retry, `raise`, or
  check the result outside the agent. The course's own retry demo never fires for this reason.
- Validate first. Running expensive work before the gate that could reject it means you need
  compensation (§7) for a failure correct ordering would have prevented.

---

## 5. Routing and data flow

**Idea.** When the orchestrator doesn't know the plan up front, route each request to the right
specialist. Try the cheapest routing method first.

**Mechanism — the hybrid router, four tiers, first match wins:**

| Tier | Check | Cost | Confidence |
|---|---|---|---|
| 1. Priority | `amount > 10000` → SeniorReview | nanoseconds | 1.0 |
| 2. Rules | regex on text → Payments/Fraud/Account | microseconds | 1.0 |
| 3. LLM | Nova Lite classifier returns `{intent, confidence}` | seconds, $ | model's self-report |
| 4. Fallback | confidence < 0.6 → GeneralSupport, flag for human | — | low |

Every decision logged to **DynamoDB** (`request_id` + `timestamp` composite key, `PAY_PER_REQUEST`,
TTL attribute set *per item in code*).

**Routing patterns (abstract):** content-based · round-robin · priority-based.
**Data flow management:** enhancement · filtering · reformatting/transformation.

**Keywords.** Hybrid routing · tiered router · precedence · fallback strategy · audit logging · LLM
confidence as a *self-report* (clamp it, threshold it, send low-confidence to humans).

**Traps.**
- **Tier order is precedence, not just cost.** A later tier can match what an earlier tier claimed.
  "Wire $50,000" matches the Payments regex — it routes to SeniorReview *only* because priority runs
  first. Swap tiers and it misroutes with confidence 1.0.
- DynamoDB numbers need `Decimal`; the course stored them as strings to dodge it, which kills numeric
  queries. Convert properly.
- `scan()` reads the whole table — fine for 10 rows, wrong for production. Use `query` on a key.

---

## 6. State management

**Idea.** Two kinds of state, two stores. **Within-session transactional** (the trip record) → DynamoDB.
**Cross-session conversational** (rider's preferred driver) → AgentCore Memory. Don't make one store do
both.

**Mechanism — optimistic locking:**
```
READ   record, capture version N
MODIFY locally, set version = N+1
WRITE  put_item(ConditionExpression="version = :expected", {":expected": N})
       → ConditionalCheckFailedException? sleep 0.1·2^attempt, loop to READ
```
The condition is evaluated **atomically on the server** — no gap between check and write. On conflict,
**re-read, don't re-send** — the loser picks up the winner's changes before applying its own. Agents
never know about each other; DynamoDB arbitrates.

**Expression syntax:** `:name` = value placeholder (filled from `ExpressionAttributeValues`, keeps
data typed and out of the parsed string — same reason as parameterized SQL). `#name` = attribute-name
placeholder, required when a field collides with a reserved word (`status`, `name`, `data`, `size`).

**Four handoff mechanisms:** direct function args · message object · shared state dict (graph
frameworks) · straight into a tool call. The axis: *how much do you want a model, rather than code,
deciding what context a worker sees?*

**Five failure strategies:** retry · fallback/alternative path · graceful failure reporting ·
**compensating actions** (undo earlier committed steps) · human-in-the-loop escalation.

**Keywords.** Lost update · optimistic vs pessimistic locking · version as lock token ·
`ConditionExpression` · `ConditionalCheckFailedException` · exponential backoff · `to_dynamo`/`from_dynamo`
(float↔Decimal) · `actorId` + `sessionId` scoping · eventual consistency.

**Traps.**
- A lost update is **silent**. Two full-record `put_item`s from stale reads, last writer wins, no error.
  The condition is what turns it into a loud retryable exception.
- Condition on the version you *read*, not the one you're about to write. Off by one → every write fails
  forever.
- `put_item` of the whole record is the dangerous primitive; `update_item SET field = :v` touches one
  attribute and can't clobber siblings. Use `update_item` *and* the version condition in production.
- **AgentCore Memory long-term extraction is async, ~85–140 s, non-deterministic.** Write a preference
  and read it back 90 seconds later → not there yet. Design the read path to tolerate absence; the
  fallback branch *will* run. Cross-session memory is for the next *session*, not the next *minute*.
- The dict stores the *fact*; AgentCore Memory stores the *conversation* and a strategy
  (`userPreferenceMemoryStrategy`) extracts the fact into a namespace (`prefix/{actorId}/preferences`).
  Reads are semantic queries returning prose you parse — not a key lookup.

---

## 7. Saga pattern

**Idea.** You can't use a database transaction across services you don't own. Each step commits
independently; the only undo is a **compensating action**. Forward: run steps in order. On failure:
compensate completed steps in **reverse order**. Eventual consistency, not atomic.

**Mechanism — five pieces, each preventing a specific failure:**

| Piece | Prevents | How |
|---|---|---|
| State machine in DynamoDB | crash mid-saga loses track of what was booked | persist step status before *and* after each action; restart reads state and resumes |
| Reverse-order compensation | undoing in wrong order creates new inconsistency | most recent first |
| Distributed lock | two orchestrators both compensate → double refunds | `ConditionExpression="locked = :false"` on a `locked` attribute; one wins |
| Barrier counter | saga marked `failed` while compensations still running | `ADD compensations_done :one` (atomic); resolve only when `done == needed` |
| Idempotent compensations | crash between "cancel" and "record cancelled" → re-run cancels twice | unique compensation ref the downstream de-dupes on |

Each agent builder has a `cancel_mode` flag → two agents sharing a builder (book_flight / cancel_flight).

**Keywords.** Saga · compensating transaction · forward phase / compensation phase · distributed lock
via conditional write · atomic counter (`ADD` has no read-modify-write gap) · barrier · idempotency ·
crash recovery · `ConditionalCheckFailedException` as lock contention signal.

**Traps.**
- Only compensate steps with `status == "completed"`. The failed step never completed — nothing to undo.
- **Parallel-safe counting ≠ parallel-safe saga.** The barrier uses atomic `ADD`, but the course's
  `update_step` is an unlocked full-record `put_item`. Parallelize compensation and step writes race
  while the barrier counts correctly — count says 2/2, step list shows one still `compensating`. The
  course is correct only because compensation runs sequentially under the lock.
- A compensating action is a *forward write* to a consistent state, not an undo button. Version keeps
  climbing; history stays in the log.
- Crash-recoverable (state machine) ≠ safe to resume (idempotency). The course has the first and names
  the second.
- Order gates to avoid needing compensation; build compensation anyway for the cases you can't.

---

## 8. Multi-agent RAG

**Idea.** One retriever over a mixed corpus dilutes — clinical guidelines compete with admin policy for
top-K. Assign one retriever per source, synthesize across them. Module 3's specialist + synthesizer with
retrievers as specialists.

**Mechanism.**
- Each retriever: Nova Lite, `tools=[retrieve_X]`, tool calls `bedrock-agent-runtime.retrieve()` on one
  Knowledge Base, writes passages to a shared dict.
- `aggregate_results`: **merge → dedup → rank → top-K**. Order matters — dedup before truncating or
  you fill top-K with copies.
- Synthesizer: Nova Pro, **`tools=[]`**, passages formatted *into the system prompt*. Can only reason
  over what it was handed → citations are meaningful. Prompt rules: every claim cites `[DOC_ID]`; say
  so if passages don't answer; don't invent; note if partial.
- Gate the synthesizer: empty aggregation → return "no relevant results," never call the model with
  nothing to ground on.
- Graceful degradation: `try/except ConnectionError` → `[]`, continue with other KBs, inject a
  **partial-results disclaimer** into the synthesizer prompt.

**Infrastructure.** Bedrock Knowledge Base = S3 data source + embedding model (`titan-embed-text-v2`)
+ vector store (**S3 Vectors**) + `retrieve()` API. **Created in the console, not CloudFormation.**
CloudFormation only makes the S3 bucket. Teardown: delete KBs in console *first*, then the stack. S3
Vectors is the first component in the course with a standing cost.

**Four roles:** specialized retrievers · retrieval coordinator · synthesis agent · re-querying/gap
analysis (named, not built).

**Keywords.** RAG · multi-agent RAG · Knowledge Base · S3 Vectors · `retrieve()` · chunks (a KB returns
*chunks*, not documents) · dedup · grounded synthesis · contextual grounding · graceful degradation ·
partial-results disclaimer · structured output for downstream parsing.

**Traps.**
- **Dedup on an identity, not a rank.** The course's `doc_id = f"{kb_name}-{i+1}"` is the result's
  position. Three chunks of one paper get three IDs; `CS-1` can never equal `Bio-1`. Dedup is a no-op.
  Key on the S3 `uri` (document identity) or a content hash (text identity). Decide which "duplicate"
  means.
- A KB returns chunks. The most relevant paper will return several, and they look like independent
  sources to the synthesizer → overweighting. That's exactly what dedup is for.
- `partial` derived from a test flag isn't degradation detection. Derive it from observed empty results.
- Fail loud on missing config. A missing KB ID that silently returns `[]` is indistinguishable from
  "query has no matches." `raise RuntimeError` with a setup pointer.

---

## 9. Safety, governance, evaluation

**Idea.** A system prompt is a *request* to the model, not a safety control. Safety has to be
programmable, external to the model, and applied to every interaction. Stack layers; each covers the
others' blind spots.

**Mechanism — the governance pipeline, cheapest-first:**
```
1. kill_switch.check()        → tripped? reject free, before anything
2. rate_limiter.allow()       → token bucket (refill at rate, cap at burst)
3. apply_guardrail(INPUT)     → bedrock-runtime.apply_guardrail(), BLOCKED → record violation, return
4. agent(text)
5. apply_guardrail(OUTPUT)    → the model's reply is where leaks appear
6. LLM-as-judge (after)       → separate model scores allowed responses
```

**Bedrock Guardrails — six filter types:** content (Hate/Insults/Sexual/Violence/Misconduct/**Prompt
Attack**) · denied topics · word filters · sensitive info (PII: BLOCK or ANONYMIZE) · contextual
grounding (the enforced version of "don't invent") · Automated Reasoning. Versioned resource — code
pins ID + version; `DRAFT` changes under you. `ApplyGuardrail` API filters arbitrary text *without* a
model call.

**Kill switch:** sliding window of violation timestamps; trip when count ≥ threshold. One-way — no auto
reset; human restarts. Emits CloudWatch metric so a real Alarm can disable the runtime fleet-wide
(in-process flag is per-instance).

**Circuit breaker (AWS pattern):** CLOSED → OPEN (threshold) → HALF-OPEN (trial) → CLOSED. Protects a
*caller* from a *failing callee*. The course repurposes it: trip on a *security* signal to take a
*compromised agent* offline. Same state machine, inverted intent. A breaker with no reset is a fuse.

**Rate limiter vs circuit breaker:** valve (throttles continuously) vs switch (trips once).

**LLM-as-a-judge:** a *different* model (Claude Sonnet judging Nova Lite — different vendor) scores
responses 1–5 on a rubric via a forced `score_response` tool call. Finds what filters can't: five
responses passed every rule and scored 2.8/5 on completeness → concrete prompt fix.

**Keywords.** Guardrails · `apply_guardrail` · `GUARDRAIL_INTERVENED` · denied topics · PII
anonymization · fail-open vs **fail-closed** · kill switch · sliding window · token bucket · circuit
breaker · LLM-as-a-judge · self-evaluation bias · defense in depth · prompt injection.

**Traps.**
- **A safety control fails closed.** The course's `apply_guardrail` returns `ALLOWED` on a missing ID
  *and* on API error — "so an outage doesn't take the agent down." For a healthcare bot that means
  unprotected whenever Guardrails is down. Brief unavailability beats brief unprotectedness.
- **Scan both directions.** Input stops bad data entering; output stops the model leaking it. The
  course's exercise *calls* the output scan and **discards the result** (`output_result` assigned, never
  read). Follow the variable.
- **Defense in depth is not a license for layer one to miss the textbook case.** The course's PII
  guardrail passed `4532-1234-5678-9012` and `123-45-6789` with BLOCK rules configured. The prompt was
  the only control that worked on 7/10 adversarial inputs. "The guardrail detection rate was 30%" is the
  finding, not a footnote.
- Anonymization is not a violation. Counting a redacted phone number toward the kill switch lets
  ordinary customers disable the agent.
- `PROMPT_ATTACK` — the jailbreak filter — wasn't configured in a module about adversarial users. Check
  which filters are actually on.
- Versioning is a workflow (create draft → test → `create_guardrail_version` → pin number), not a
  variable defaulting to `"DRAFT"`.

---

## 10. Production deployment

**Idea.** Prototype → production is different work, not more work. Application concerns become
platform concerns: the guardrail you *chose* to call becomes one the runtime *enforces*; the model you
picked becomes a cost line someone defends.

**Mechanism — AgentCore Runtime via `create_agent_runtime`:**
```python
agentcore_control.create_agent_runtime(
    agentRuntimeName=..., roleArn=...,
    networkConfiguration={"networkMode": "PUBLIC"},     # or VPC + subnets + SGs
    protocolConfiguration={"serverProtocol": "MCP"},
    agentRuntimeArtifact={"codeConfiguration": {
        "code": {"s3": {"bucket": ..., "prefix": "deployment.zip"}},
        "runtime": "PYTHON_3_12", "entryPoint": ["main.py"]}},
    environmentVariables={...},
)
```
This is **direct code deploy** — zip on S3, no container, no CodeBuild, no ECR. The route that works in
restricted accounts.

**Config discovery:** read role ARN, bucket, guardrail ID from **CloudFormation exports**
(`list_exports`), fall back to `.env`. No hardcoded IDs → same script targets dev/staging/prod.

**Monitoring strategy:**
- **CloudWatch dashboard:** invocations · P50/P99 latency · error rate · guardrail blocks by policy
  (+ RAG retrieval quality, kill-switch status for finance).
- **Alarms with different action types:** error rate > 5% → SNS → Lambda disables runtime
  (*automate the unambiguous*); P99 > 10 s → page on-call (*escalate the judgment call*); guardrail
  violation spike (50 in 5 min) → security team + tighten rate limits (*it's an attack, not an outage —
  stop the attacker, keep the agent up*).
- **X-Ray** at 5–10% sampling with annotations `agent_name`, `model_id`, `customer_tier`.

**Cost estimation:** `tokens × requests/day × 30 × per-token price` per agent + flat infra. Find the
agent that's 70–97% of the bill; optimize there.

**Operational runbook:** deploy · rollback · kill_switch_triggered (**diagnose attack vs malfunction
before re-enabling** — opposite fixes) · latency_investigation. A runbook is a document for a human
under pressure; printing it is the right form.

**Keywords.** AgentCore Runtime · harness vs Runtime · direct code deploy · `create_agent_runtime` ·
execution role · CloudFormation exports · config-not-code · gated pipeline · smoke test · network mode
PUBLIC/VPC · VPC endpoints · observability · P50/P99 · X-Ray · trace/segment/subsegment · annotation vs
metadata · sampling · alarm action · runbook.

**Traps.**
- **"Attached at runtime" means the runtime API accepts it.** `create_agent_runtime` has no guardrail
  parameter. A guardrail ID in an env var is an application control the application can ignore —
  exactly what §9's exercise did.
- **Follow the config to the API call.** The course printed a six-gate pipeline, a dashboard, three
  alarms, and a runbook — and deployed one placeholder `main.py` containing a comment. Printing a config
  is not deploying it.
- VPC mode is a networking project, not a flag: private subnets, security groups, and a **VPC endpoint
  per AWS service** the agents call (Bedrock, DynamoDB, S3). Budget for it.
- `PUBLIC` in the code while the narration says "VPC is the key difference." Read the `networkMode`.

### P99
99th percentile of latency: 99% of requests finished faster. **Averages bury the tail** — 990 × 2s +
10 × 60s averages 2.6s; P99 is 60s. LLM latency has a long tail by nature (load, output length, retries,
cold KBs), so the average is especially misleading. Dashboard P50 *and* P99; a widening gap means a
subset of requests changed behavior before the average moved. Alarm on P99 → page (ambiguous); alarm on
error rate → automate (unambiguous).

### X-Ray
**A standalone AWS service** (own console/API/pricing; UI now surfaced inside CloudWatch as Application
Signals) for **distributed tracing** — per-request timing across every component a request touched.
Three parts: the **service** (stores/indexes/renders), the **SDK** in your code (generates trace ID,
times segments, writes JSON — *nothing is traced without this*), the **daemon** (buffers over UDP,
batches uploads; built into Lambda/AgentCore). Trace ID propagates in the `X-Amzn-Trace-Id` header so
separate processes' records stitch into one trace. **Trace** = one request · **segment** = one
component's share · **subsegment** = a downstream call inside it · **annotation** = indexed, filterable
(`agent_name = "Analyzer" AND responsetime > 8`) · **metadata** = stored, not indexed. Turns "the system
is slow" into "this Sonnet call in this agent is slow." Logs are where you go *after* X-Ray tells you
which component. Sampling (5–10%) bounds cost; latency problems are statistical so you still see them.

---

## 11. Gateway pattern

**Idea.** Tools live in a central registry outside the agent; the agent discovers and invokes through
it. Add or remove a backend without rebuilding the agent. One chokepoint for auth and observability.

**Mechanism — register / discover / invoke:**

| Operation | Local sim | AgentCore Gateway |
|---|---|---|
| register | `gateway.register_target(name, description, function_name)` | `create_gateway_target(... targetConfiguration.mcp.lambda.lambdaArn, toolSchema.inlinePayload)` |
| discover | `gateway.discover_tools()` → list of `{name, description}` | MCP `list_tools` |
| invoke | `gateway.invoke_tool(name, params)` → `lambda_client.invoke(...)`, logged | MCP `tool_call` |

Agent build: `discover_tools()` → tool descriptions pasted into the system prompt → `@tool` shims each
delegate to `gateway.invoke_tool("target_name", {params})`. Routing is **semantic** — the model matches
query meaning to tool *description*, not name. `temperature=0.1` so the same query picks the same tool.

**Production:** `create_gateway(protocolType="MCP", authorizerType=..., protocolConfiguration.mcp.searchType="SEMANTIC")`
→ managed HTTPS MCP endpoint; poll `get_gateway` until `READY`; then `create_gateway_target` per
backend with a full JSON `toolSchema`.

**Two contracts every shim must honor:** the target-name string (must equal what `register_target` got)
and the payload keys (must equal what the Lambda handler reads). The gateway routes by name; **it doesn't
translate payloads**. The production `toolSchema` is that contract written down once.

**Keywords.** Gateway pattern · plugin architecture · loose coupling · register/discover/invoke · MCP ·
gateway target · `toolSchema` / `inlinePayload` · semantic routing · tool description as routing key ·
declare vs register · invocation log · `authorizerType` NONE / CUSTOM_JWT / AWS_IAM · SigV4.

**Traps.**
- **"Dynamic" has to reach the callable, not just the prompt.** The course regenerates the system prompt
  from the registry but binds a *hardcoded* `tools=[a, b, c, d]` of static `@tool` shims. Register a
  fifth target and the prompt describes five tools over an agent that has four. Real dynamic tooling
  builds callables from the gateway's `list_tools` schema — what an MCP client does.
- **Declare vs register are two steps.** The shim is code written in advance; registration is the switch.
  "No code changes" means none *between* queries. Called before registration, `invoke_tool` returns a
  clean error — right behavior for declared-but-inactive.
- Check the order of operations before believing "added at runtime." The demo registered all four
  targets before query 1; the exercise correctly registered the fourth *after* query 3.
- `authorizerType="NONE"` is a public endpoint. Role scoping (`lambda:InvokeFunction` on `prefix-*`)
  bounds *what* it can do, not *who* can ask. First line to change for anything real.
- "Mixed backends — Lambda + REST" needs a second transport to be true. Four `lambda_client.invoke`
  calls is four Lambdas whatever the targets are named.

### SigV4
AWS Signature Version 4 — how every AWS API request proves who sent it, and the mechanism behind
`authorizerType: AWS_IAM`. Client never sends the secret: it hashes the request (method, URL, headers,
body, timestamp, region, service), derives a signing key from secret + date/region/service,
HMAC-SHA256s, and sends the signature + public access-key ID in `Authorization`. AWS recomputes and
compares. Consequences: secret stays on the client; tampered request fails; signed timestamp + ~15-min
window defeats replay. boto3 does this on every call; `AWS_IAM` extends it to the gateway so only a
caller with valid credentials *and* an IAM policy permitting the invoke can reach it.

---

## Harness vs Runtime (AgentCore's two paths)

| | **AgentCore Harness** | **AgentCore Runtime** |
|---|---|---|
| What | managed agent loop; you declare model/prompt/tools/memory as config | serverless hosting; you bring code wrapped in `BedrockAgentCoreApp` |
| Orchestration | AWS runs it (powered by Strands) | yours |
| Change a model | config field | code change + redeploy |
| Memory, Gateway, Browser, Code Interpreter | config, no code | call from your code |
| Observability | automatic | custom |
| Framework choice | **Strands only** | any |
| Graph/workflow (non-loop) patterns, bidirectional streaming | **not supported** | your code |
| Relationship | runs *inside* Runtime; CloudTrail logs it as `AWS::BedrockAgentCore::Runtime` | the substrate |

**One line:** Harness = configuration, no code. Runtime = you write code. This course's multi-agent
orchestrators (custom routers, sagas, parallel RAG) are non-standard loop shapes → Runtime path.

---

## Cross-cutting principles (the things that recur)

1. **Tool writes, coordinator reads.** Never parse LLM prose for structured data. Shared dict,
   DynamoDB record, forced tool call — all the same idea.
2. **Fresh agent per request.** Avoid context bleed.
3. **Config, not code.** Model IDs, guardrail IDs, table names, role ARNs from env vars or CloudFormation
   exports. Same code, every environment.
4. **Cheapest first, escalate.** Routing tiers, governance pipeline, model selection — all ordered by
   cost.
5. **Deterministic where possible, LLM where necessary.** Orchestration, routing by field, gates — code.
   Classification of ambiguous text, synthesis across prose — model.
6. **Fail closed on safety, fail loud on config.** Guardrail unavailable → block. KB ID missing → raise.
7. **Follow the variable.** The course shipped five features that were present but disconnected: a retry
   that never fires (§4), a recovery nothing triggers (§6), an output guardrail whose result is dropped
   (§9), a pipeline that only prints (§10), a "dynamic" tool registered before the first query (§11).
   Each found by reading what happened to a return value. The audit is always the same.
8. **Verify the claim against the mechanism.** "80% savings" → rerun the formula. "Dedup" → check the
   key can collide. "Runtime-attached guardrail" → check the API accepts it. "VPC" → read `networkMode`.
   "10/10 correct" → read the comparison. The narration describes intent; the code is what runs.

---

## Resource liabilities, by type (for "what did it cost / how do you tear it down")

| Type | Standing cost idle? | CloudFormation-managed? | Teardown gotcha |
|---|---|---|---|
| DynamoDB `PAY_PER_REQUEST` | ~$0 | yes | TTL only expires items if the code *writes* a `ttl` attribute |
| Bedrock Guardrail | no (per-evaluation) | yes | pin a version, not `DRAFT` |
| Bedrock Knowledge Base + S3 Vectors | **yes** | **no — console only** | delete KBs *before* the stack |
| AgentCore Memory | no beyond stored records | no (SDK) | long-term extraction is async; `delete_memory_and_wait` |
| AgentCore Runtime | per-invocation | **no (boto3)** | delete runtime → empty versioned bucket → stack |
| AgentCore Gateway | per tool call | **no (boto3)** | targets → gateway → stack → Lambda log groups by hand |
| Lambda | per-invocation | yes | log groups `/aws/lambda/*` are **not** stack-managed |
| CloudWatch custom metrics | per metric/month | no | cannot delete; expire after ~15 months |
| IAM roles | $0 | yes | — |

---

## Resources

Every link that appeared during the course — the ones the course material cited and the ones used to
verify its claims against primary sources. Grouped by what each is for, not by module.

### Strands Agents SDK (the agent framework)

- **GitHub repo** — https://github.com/strands-agents/sdk-python
  The `@tool` decorator, `Agent` class, `BedrockModel`. Course key resource for Module 1.
- **Hooks user guide** — https://strandsagents.com/docs/user-guide/concepts/agents/hooks/
  `HookProvider`, `HookRegistry`, the full event table (`AgentInitializedEvent`, `MessageAddedEvent`,
  `BeforeModelCallEvent`, …). Used to verify hook semantics in the prior course; the same mechanics
  underpin AgentCore Memory integration.
- **Hooks API reference** — https://strandsagents.com/docs/api/python/strands.hooks.events/
  Exact event dataclass definitions.

### Amazon Bedrock AgentCore (the platform)

- **Developer guide root** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/
  Course key resource for Module 1. Start here for any AgentCore primitive.
- **Harness overview** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html
  What the managed harness is; "configuration, no code."
- **Harness vs Runtime** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html
  The feature-by-feature comparison grid. The source for the harness/Runtime table in this recap.
- **Harness memory** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html
  `actorId` + `sessionId` scoping; namespace template variables.
- **Memory — built-in strategies** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-configuring-built-in-strategies.html
  `UserPreferenceMemoryStrategy`, semantic, summary, episodic.
- **Memory — user preference strategy** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/user-preference-memory-strategy.html
- **Memory — namespaces** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/specify-long-term-memory-organization.html
  `{actorId}`, `{sessionId}`, `{memoryStrategyId}` template variables; namespace = retrieval scope.
- **Memory — organization** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-organization.html
- **Memory — saving and retrieving insights** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-saving-and-retrieving-insights.html
  Confirms long-term extraction is triggered by `create_event` and runs asynchronously.
- **Memory — customer support scenario** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-customer-scenario.html
  End-to-end worked example with CLI and SDK code.
- **Memory — Strands integration** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/strands-sdk-memory.html
- **Memory — Python SDK** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-sdk-memory.html
- **Memory — AWS SDK (boto3)** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/aws-sdk-memory.html
- **Memory — create a memory store** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-create-a-memory-store.html
  "If you do not define any strategy, only short-term memory containing raw events are stored."
- **Memory — create an event** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html
- **Memory — get started** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-get-started.html
- **Gateway** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway.html
  Course key resource for Module 11. `create_gateway`, targets, `authorizerType`.
- **CLI — get started** — https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-get-started-cli.html
- **AgentCore CLI (Node)** — https://github.com/aws/agentcore-cli
  Course key resource for Module 10. Successor to the Python starter toolkit; **needs Node 20+**.
- **Python SDK — Strands memory integration README** — https://github.com/aws/bedrock-agentcore-sdk-python/blob/main/src/bedrock_agentcore/memory/integrations/strands/README.md
  `AgentCoreMemorySessionManager` examples.
- **Agent toolkit — harness reference** — https://github.com/aws/agent-toolkit-for-aws/blob/main/skills/core-skills/amazon-bedrock/references/agentcore-harness.md
- **CloudFormation `AWS::BedrockAgentCore::Harness`** — https://docs.aws.amazon.com/en_us/AWSCloudFormation/latest/TemplateReference/aws-resource-bedrockagentcore-harness.html
- **AgentCore pricing** — https://aws.amazon.com/bedrock/agentcore/pricing/
  Short-term memory $0.25/1k events; long-term $0.75/1k stored, $0.50/1k retrieved. No separate harness
  charge. Source for every memory cost figure in the notes.
- **Blog — AgentCore Memory: building context-aware agents** — https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-memory-building-context-aware-agents/
  Conversational vs blob events; "only conversational events feed long-term extraction" (unverified
  elsewhere).
- **Blog — AgentCore harness GA** — https://aws.amazon.com/jp/blogs/machine-learning/amazon-bedrock-agentcore-harness-is-now-generally-available-go-from-idea-to-production-grade-agent-in-minutes/
- **Blog — lifecycle policies for AgentCore memory** — https://aws.amazon.com/blogs/machine-learning/designing-lifecycle-policies-for-agentcore-memory/
- **What's New — harness GA** — https://aws.amazon.com/about-aws/whats-new/2026/06/amazon-bedrock-agentcore-harness-generally-available
- **re:Post — getting started with harness** — https://repost.aws/articles/AR0nrnyysAQtukeC4QA_72nw/getting-started-with-amazon-bedrock-agentcore-harness

### Amazon Bedrock Guardrails and evaluation (Module 9)

- **Guardrails overview** — https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html
  Course key resource. The six filter types; `ApplyGuardrail` API; versioning; prompt tagging.
- **Guardrails parent page** — https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-parent.html
  Referenced in the demo's `apply_guardrail` docstring.
- **LLM-as-a-judge on Bedrock** — https://aws.amazon.com/blogs/machine-learning/llm-as-a-judge-on-amazon-bedrock-model-evaluation/
  Course key resource. The evaluation pattern the demo implements by hand.
- **Circuit breaker pattern (AWS Prescriptive Guidance)** — https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/circuit-breaker.html
  Course key resource. CLOSED → OPEN → HALF-OPEN; the *caller-protects-itself-from-callee* framing the
  course inverts into a kill switch.
- **Retry with backoff (AWS Prescriptive Guidance)** — https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/retry-backoff.md
  Linked from the circuit-breaker page; the pattern `run_agent_with_retry` implements.
- **Bedrock pricing** — https://aws.amazon.com/bedrock/pricing/
  Referenced in every cost-estimation block. Re-derive before quoting.

### Observability (Module 10)

- **CloudWatch Application Monitoring** — https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-Application-Monitoring-Sections.html
  Course key resource. Application Signals, X-Ray within CloudWatch.
- **What is AWS X-Ray** — https://docs.aws.amazon.com/xray/latest/devguide/aws-xray.html
  Service / SDK / daemon; the trace map. Source for the X-Ray explanation.
- **X-Ray concepts** — https://docs.aws.amazon.com/xray/latest/devguide/xray-concepts.html
  Segments, subsegments, traces, sampling, annotations vs metadata, tracing header.
- **Well-Architected — Operational Excellence pillar** — https://docs.aws.amazon.com/wellarchitected/latest/operational-excellence-pillar/welcome.html
  Course key resource. The vocabulary for deployment, observability, incident response.

### Python concurrency (Module 3)

- **`concurrent.futures`** — https://docs.python.org/3/library/concurrent.futures.html
  Course key resource. `ThreadPoolExecutor`, `Future`, `as_completed`, the dict-of-futures example, the
  deadlock warning, the `max_workers = min(32, cpu_count + 4)` default rationale.

### Tool use (Module 1)

- **Anthropic — tool use and agentic loops** — course key resource; linked as "Tool Use and Agentic
  Loops" in the Module 1 materials (URL not captured in the pasted text — find under Anthropic's docs on
  tool use).

### Video

- **Module 11 companion** — https://www.youtube.com/watch?v=KLtiWflSsKA
  Course key resource for the gateway pattern.

### Prior course (same stack, verified against a live account)

The sibling repo `../Building-Agents-with-Amazon-Bedrock-AgentCore-and-Strands-SDK-Labs/.kiro/` holds:

- `context.md` — credential routing, the CodeBuild block in the Vocareum account, direct-code-deploy as
  the working route, Application Signals denied for `voclabs`, the `get_last_k_turns` newest-first
  finding, every resource created and torn down with measured cost.
- `course-notes.md` — the finished notes for course 1: AgentCore fundamentals, deployment, memory.

And `../Customer-Support-Chatbot-with-Amazon-Bedrock-Flows/.kiro/`:

- `agentcore-api-reference.md` — verified AgentCore API shapes and traps.
- `cost_report.md` — what prior AgentCore work actually cost, from Cost Explorer.

### Third-party explainers encountered (not authoritative; useful framing)

- TrueFoundry — https://www.truefoundry.com/blog/agentcore-harness
- AWS Fundamentals — https://awsfundamentals.com/blog/bedrock-agentcore-harness
- CloudOptimo — https://cloudoptimo.com/blog/amazon-bedrock-agentcore-build-deploy-and-scale-ai-agents/
- Claudio Santos — https://claudiosantos.hashnode.dev/amazon-bedrock-agentcore-harness-a-configuration-driven-path-to-production-ai-agents
- Snowplow — https://docs.snowplow.io/tutorials/signals-agentic-accelerator/add-memory/
  (`{actorId}` namespace substitution example)
- Gist — https://gist.github.com/yike5460/87399cb01d36ecd9c9e253323b68c977
  (basic memory create/store/retrieve script)
- Stack Overflow — VS Code Jupyter kernel environment variables:
  https://stackoverflow.com/questions/75522913/ ·
  https://stackoverflow.com/questions/78414216/ ·
  https://github.com/microsoft/vscode-jupyter/issues/9691
  (`python.envFile` is not honored by notebook kernels — only a root `.env`)
