# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.19.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.18.0...agent-sdk-v0.19.0) - 2027-01-02

### Added

- *(providers)* thinking blocks record their route; the Anthropic API leaves out another route's ([#577](https://github.com/bipa-app/agent-sdk/pull/577))
- *(providers)* [**breaking**] Claude on Amazon Bedrock's runtime API ([#574](https://github.com/bipa-app/agent-sdk/pull/574))
- *(journal)* a tool child's settle can carry its parent's queued steering ([#568](https://github.com/bipa-app/agent-sdk/pull/568))
- *(grep)* two lines of context per match, and minified files skipped ([#564](https://github.com/bipa-app/agent-sdk/pull/564))
- *(journal)* [**breaking**] a fan-in settle folds its parent's queued steering into the wave's last result ([#554](https://github.com/bipa-app/agent-sdk/pull/554))
- *(server)* [**breaking**] an LLM attempt's close and its UsageProgress event commit together ([#544](https://github.com/bipa-app/agent-sdk/pull/544))
- *(journal)* [**breaking**] a transition extension wakes the root it parks with its queued steering ([#549](https://github.com/bipa-app/agent-sdk/pull/549))
- *(host)* LocalDaemonBuilder::store_options and agent_server.root_turn metrics ([#541](https://github.com/bipa-app/agent-sdk/pull/541))
- *(server)* [**breaking**] a subagent invocation waits on a host prompt; Write::ParkInvocation and Write::WakeInvocation ([#533](https://github.com/bipa-app/agent-sdk/pull/533))
- *(observability)* tool-call phase spans for the effect lookup, claim and settlement ([#547](https://github.com/bipa-app/agent-sdk/pull/547))
- *(server)* a cut-off LLM response is salvaged into the turn that continues ([#534](https://github.com/bipa-app/agent-sdk/pull/534))
- *(host)* [**breaking**] EpochRecovery::PostgresLeader, one host per Postgres store; epoch fencing ([#523](https://github.com/bipa-app/agent-sdk/pull/523))
- *(host)* [**breaking**] the worker writes subagent progress and the root-turn stall notice as lease-guarded events ([#531](https://github.com/bipa-app/agent-sdk/pull/531))
- *(observability)* a host records the waits on a human it found at start ([#527](https://github.com/bipa-app/agent-sdk/pull/527))
- *(server)* [**breaking**] the transition extension hook commits a host's writes in the same transaction ([#508](https://github.com/bipa-app/agent-sdk/pull/508))
- *(observability)* count every RPC a thread's status refuses ([#529](https://github.com/bipa-app/agent-sdk/pull/529))
- *(host)* [**breaking**] the local daemon gives its store handles and awaits a pre-worker gate; a submit wakes a worker ([#525](https://github.com/bipa-app/agent-sdk/pull/525))
- *(observability)* a tool call run again after a crash is counted and traced ([#526](https://github.com/bipa-app/agent-sdk/pull/526))
- *(host)* a stalled subagent child says so, with the same signals as a stalled tool ([#521](https://github.com/bipa-app/agent-sdk/pull/521))
- *(server)* [**breaking**] process epochs; a single host reclaims a dead process's leases at start ([#506](https://github.com/bipa-app/agent-sdk/pull/506))
- *(server)* [**breaking**] Write::EnqueueSteeringResume wakes a parked parent inside a transition ([#509](https://github.com/bipa-app/agent-sdk/pull/509))
- *(server)* [**breaking**] a subagent completion hook runs as the invocation's git-step effect, settled with the result ([#519](https://github.com/bipa-app/agent-sdk/pull/519))
- *(server)* [**breaking**] git-step effects; a subagent invocation retries up to three times ([#518](https://github.com/bipa-app/agent-sdk/pull/518))
- *(observability)* a lock conflict the store gave up on is its own outcome; every idempotent RPC counts its claim ([#522](https://github.com/bipa-app/agent-sdk/pull/522))
- *(host)* [**breaking**] a tool child fails as stalled when its tool shows no progress for its stall budget ([#514](https://github.com/bipa-app/agent-sdk/pull/514))
- *(host)* [**breaking**] durable prompt rows — a host's prompt is answered once and applied by its handler ([#515](https://github.com/bipa-app/agent-sdk/pull/515))
- *(observability)* recovery and host-loop signals the crash matrix found missing ([#517](https://github.com/bipa-app/agent-sdk/pull/517))
- *(server)* [**breaking**] a completed root turn settles the root in the same transaction ([#513](https://github.com/bipa-app/agent-sdk/pull/513))
- *(observability)* wire workers.active, let a host name its service without a warning; record what a live daemon exports ([#512](https://github.com/bipa-app/agent-sdk/pull/512))
- *(server)* [**breaking**] tool calls run as effects; their record is claimed under the lease and finished with the settle ([#507](https://github.com/bipa-app/agent-sdk/pull/507))
- *(server)* [**breaking**] documents, typed JSON a transition writes in its own transaction ([#504](https://github.com/bipa-app/agent-sdk/pull/504))
- *(sdk)* [**breaking**] tools declare replay; recovery never re-runs an undeclared tool ([#488](https://github.com/bipa-app/agent-sdk/pull/488))
- *(server)* [**breaking**] request-only context hook on AgentDefinition ([#464](https://github.com/bipa-app/agent-sdk/pull/464))
- *(providers)* GPT-6 family and Claude Fable 5.1; fix prompt_cache_key length and Anthropic keep-alives ([#455](https://github.com/bipa-app/agent-sdk/pull/455))
- *(providers)* add bounded embedding API ([#440](https://github.com/bipa-app/agent-sdk/pull/440))
- *(server)* durable tool-input preflight + atomic precompleted mixed-spawn (ENG-9548) ([#442](https://github.com/bipa-app/agent-sdk/pull/442))

### Fixed

- *(agent-sdk)* report turn-local usage for Done and Refusal ([#580](https://github.com/bipa-app/agent-sdk/pull/580))
- *(ci)* make main green on Rust 1.100 (clippy, rustdoc table, RUSTSEC-2026-0459) ([#575](https://github.com/bipa-app/agent-sdk/pull/575))
- *(artifacts)* a missing attachment artifact degrades to a note, and forks copy image artifacts ([#570](https://github.com/bipa-app/agent-sdk/pull/570))
- *(attachments)* image content from any tool is checked before it reaches a provider ([#569](https://github.com/bipa-app/agent-sdk/pull/569))
- *(read)* images reach the model as attachments, not spilled text ([#566](https://github.com/bipa-app/agent-sdk/pull/566))
- *(read)* an offset past the end of a file names the file's length ([#567](https://github.com/bipa-app/agent-sdk/pull/567))
- *(tools)* integer parameters accept integer strings ([#565](https://github.com/bipa-app/agent-sdk/pull/565))
- *(tools)* boolean parameters accept "true" and "false" strings ([#562](https://github.com/bipa-app/agent-sdk/pull/562))
- *(read)* reading a large artifact without a window returns its first window ([#563](https://github.com/bipa-app/agent-sdk/pull/563))
- *(host)* prompt-row follow-ups — count the prompt_id claim, pin step=redrive, quieter unclosed warning, crate-private helpers ([#520](https://github.com/bipa-app/agent-sdk/pull/520))
- *(server)* [**breaking**] fence the lease-guarded event writers, the message-head writers and fork against purged threads; validate a spawn before the in-memory sink check ([#503](https://github.com/bipa-app/agent-sdk/pull/503))
- *(pricing)* OpenAI rows at their Standard tier, not the Batch tier ([#487](https://github.com/bipa-app/agent-sdk/pull/487))
- *(gemini)* send type-list tool schemas in a shape the Schema proto parses ([#483](https://github.com/bipa-app/agent-sdk/pull/483))
- *(tools)* accept null for every optional built-in tool input field ([#482](https://github.com/bipa-app/agent-sdk/pull/482))
- *(server,sdk)* [**breaking**] run a batch's mutating tool calls alone and in model order ([#476](https://github.com/bipa-app/agent-sdk/pull/476))
- *(compaction)* [**breaking**] report what crossed which threshold; resolve dated model snapshots ([#478](https://github.com/bipa-app/agent-sdk/pull/478))
- *(server)* [**breaking**] size worker max_tokens to the serving model; correct output ceilings ([#472](https://github.com/bipa-app/agent-sdk/pull/472))
- *(server)* early resume never re-presents a running call as new ([#468](https://github.com/bipa-app/agent-sdk/pull/468))
- *(server,codex)* key daemon requests by thread so Codex prompt caching hits ([#471](https://github.com/bipa-app/agent-sdk/pull/471))
- *(compaction)* [**breaking**] trigger on real per-model context occupancy ([#465](https://github.com/bipa-app/agent-sdk/pull/465))
- *(providers)* [**breaking**] unique tool-call ids, strict-safe schemas, argument-stream liveness; thread-scoped execution cache ([#467](https://github.com/bipa-app/agent-sdk/pull/467))
- *(compaction)* skip a summarization that returns no usable text ([#450](https://github.com/bipa-app/agent-sdk/pull/450))
- *(compaction)* skip no-progress compaction; sanitize thinking blocks from non-final turns ([#447](https://github.com/bipa-app/agent-sdk/pull/447))
- *(mcp)* omit absent client capabilities from the initialize handshake ([#444](https://github.com/bipa-app/agent-sdk/pull/444))

### Other

- *(ci)* repair the rust 1.99 clippy and deprecation breakage on main ([#462](https://github.com/bipa-app/agent-sdk/pull/462))
- *(ci)* repair the rust 1.98 clippy and RustSec gate breakage on main ([#452](https://github.com/bipa-app/agent-sdk/pull/452))
- *(dev)* make local dev runtime-agnostic, drop the compose dependency ([#438](https://github.com/bipa-app/agent-sdk/pull/438))

## [0.18.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.17.0...agent-sdk-v0.18.0) - 2026-08-04

### Added

- *(tls)* let consumers choose the TLS backend ([#436](https://github.com/bipa-app/agent-sdk/pull/436))
- *(compaction)* Snapcompact engine, cutover, and hardening (ENG-9528) ([#433](https://github.com/bipa-app/agent-sdk/pull/433))

### Other

- *(deps)* update every dependency and pin explicit feature sets ([#435](https://github.com/bipa-app/agent-sdk/pull/435))

## [0.17.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.16.0...agent-sdk-v0.17.0) - 2026-08-01

### Added

- *(events)* add account pool transition events ([#429](https://github.com/bipa-app/agent-sdk/pull/429))
- add lossless artifact budget retention ([#428](https://github.com/bipa-app/agent-sdk/pull/428))
- *(compaction)* prune first and use billed triggers (ENG-9527) ([#427](https://github.com/bipa-app/agent-sdk/pull/427))
- *(compaction)* preserve append-only transcript lineage (ENG-9526) ([#425](https://github.com/bipa-app/agent-sdk/pull/425))
- *(tools,sdk)* artifact spill substrate — shared inline output budget with byte-identical overflow storage ([#420](https://github.com/bipa-app/agent-sdk/pull/420))
- *(tools)* read byte budget + MCP tool-output cap (ENG-9519) ([#419](https://github.com/bipa-app/agent-sdk/pull/419))
- *(events)* attribute content events to their emitting task (ENG-9422) ([#414](https://github.com/bipa-app/agent-sdk/pull/414))

## [0.16.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.15.0...agent-sdk-v0.16.0) - 2026-07-28

### Added

- *(providers)* report which speed tier actually served a request ([#409](https://github.com/bipa-app/agent-sdk/pull/409))
- *(providers)* add premium speed tiers (Anthropic fast mode, OpenAI priority) ([#408](https://github.com/bipa-app/agent-sdk/pull/408))

## [0.15.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.14.0...agent-sdk-v0.15.0) - 2026-07-24

### Other

- Attribute attempts to the route that actually served the stream ([#402](https://github.com/bipa-app/agent-sdk/pull/402))

## [0.14.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.13.1...agent-sdk-v0.14.0) - 2026-07-23

### Fixed

- *(compaction)* recover OpenAI Responses threads from context overflow ([#389](https://github.com/bipa-app/agent-sdk/pull/389))

### Other

- Persist terminal reasons and live subagent usage ([#394](https://github.com/bipa-app/agent-sdk/pull/394))

## [0.13.1](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.13.0...agent-sdk-v0.13.1) - 2026-07-14

### Other

- add the missing #380 entry to the 0.13.0 changelogs ([#382](https://github.com/bipa-app/agent-sdk/pull/382))

## [0.13.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.12.0...agent-sdk-v0.13.0) - 2026-07-14

### Added

- *(providers)* [**breaking**] carry Retry-After through streaming errors + parse body-embedded retry hints ([#366](https://github.com/bipa-app/agent-sdk/pull/366))
- *(sdk)* budget consults dynamic model catalog with static fallback ([#356](https://github.com/bipa-app/agent-sdk/pull/356)) ([#368](https://github.com/bipa-app/agent-sdk/pull/368))
- *(foundation,host)* [**breaking**] stamp emitter task identity on lifecycle events; causal follower close gate ([#363](https://github.com/bipa-app/agent-sdk/pull/363)) ([#369](https://github.com/bipa-app/agent-sdk/pull/369))

### Fixed

- *(sdk,providers)* bill reasoning at max-rate; take max of complete candidate estimates ([#380](https://github.com/bipa-app/agent-sdk/pull/380))

## [0.12.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.8...agent-sdk-v0.12.0) - 2026-07-12

### Added

- *(agent-loop)* [**breaking**] usage/cost budgets, parallel-tool cap, guardrail-hook wiring, reminders, run_stream ([#312](https://github.com/bipa-app/agent-sdk/pull/312))
- *(stores)* embedded SQLite session store + wire ObservingEventStore into CLI/examples ([#313](https://github.com/bipa-app/agent-sdk/pull/313))
- *(mcp)* configurable request timeouts for stdio + http transports ([#314](https://github.com/bipa-app/agent-sdk/pull/314))

## [0.11.8](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.7...agent-sdk-v0.11.8) - 2026-07-11

### Other

- update Cargo.toml dependencies

## [0.11.6](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.5...agent-sdk-v0.11.6) - 2026-07-10

### Added

- *(openai)* add GPT-5.6 and Responses parity ([#343](https://github.com/bipa-app/agent-sdk/pull/343))

### Other

- release v0.11.6 ([#341](https://github.com/bipa-app/agent-sdk/pull/341))

## [0.11.3](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.2...agent-sdk-v0.11.3) - 2026-07-01

### Other

- release v0.11.2 ([#328](https://github.com/bipa-app/agent-sdk/pull/328))

## [0.11.2](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.1...agent-sdk-v0.11.2) - 2026-07-01

### Other

- release v0.11.1 ([#325](https://github.com/bipa-app/agent-sdk/pull/325))

## [0.11.1](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.11.0...agent-sdk-v0.11.1) - 2026-06-18

### Fixed

- *(loop)* durably backfill orphaned tool_use instead of 400ing ([#323](https://github.com/bipa-app/agent-sdk/pull/323))

## [0.11.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.10.0...agent-sdk-v0.11.0) - 2026-06-14

### Added

- *(providers)* rate-limit Retry-After, prompt-cache control, failover, streaming-structured output, record/replay provider ([#311](https://github.com/bipa-app/agent-sdk/pull/311))

## [0.10.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.9.2...agent-sdk-v0.10.0) - 2026-06-11

### Added

- [**breaking**] deep-review fix sweep — 272 findings across all crates ([#306](https://github.com/bipa-app/agent-sdk/pull/306))

### Other

- release v0.9.3 ([#307](https://github.com/bipa-app/agent-sdk/pull/307))

## [0.9.2](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.9.1...agent-sdk-v0.9.2) - 2026-06-05

### Other

- release v0.9.2 ([#290](https://github.com/bipa-app/agent-sdk/pull/290))

## [0.9.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-v0.8.0...agent-sdk-v0.9.0) - 2026-06-02

### Added

- *(api)* [**breaking**] mark public wire/streaming enums #[non_exhaustive] + serde(other) StopReason (ENG-8734, Phase 14·A) ([#279](https://github.com/bipa-app/agent-sdk/pull/279))
- *(macros)* macro-based tool ergonomics — #[derive(Tool)] + schema derivation (ENG-8729) ([#274](https://github.com/bipa-app/agent-sdk/pull/274))
- *(obs)* one coherent trace per daemon turn + inbound gRPC trace propagation ([#275](https://github.com/bipa-app/agent-sdk/pull/275))
- *(mcp)* broaden MCP — streamable-HTTP/SSE transport, OAuth, resources/prompts, protocol negotiation (ENG-8727) ([#270](https://github.com/bipa-app/agent-sdk/pull/270))
- *(tools)* typed tool-arg validation via TypedTool + self-correction (ENG-8726) ([#271](https://github.com/bipa-app/agent-sdk/pull/271))
- *(structured-output)* schema-validated structured output (ENG-8725) ([#272](https://github.com/bipa-app/agent-sdk/pull/272))
- *(agent-sdk)* feature-gate providers/tools & replace deprecated serde_yaml (ENG-8714) ([#267](https://github.com/bipa-app/agent-sdk/pull/267))
- *(agent-loop)* cancel + timeout for async/listen tools (ENG-8704) ([#254](https://github.com/bipa-app/agent-sdk/pull/254))
- *(agent-loop)* isolate tool/LLM panics into structured errors (ENG-8705) ([#252](https://github.com/bipa-app/agent-sdk/pull/252))
- *(events)* add UserInput as first-class committed AgentEvent ([#245](https://github.com/bipa-app/agent-sdk/pull/245))
- *(observability)* add local Grafana + Tempo + Prometheus stack (Phase 9 · D2, ENG-8301) ([#242](https://github.com/bipa-app/agent-sdk/pull/242))
- *(observability)* lift local Langfuse stack + ship agent-sdk-cli (Phase 9 · D1, ENG-8300) ([#241](https://github.com/bipa-app/agent-sdk/pull/241))
- *(observability)* default-deny payload capture + acknowledge_pii_redaction (ENG-8298) ([#235](https://github.com/bipa-app/agent-sdk/pull/235))
- *(agent-server)* host-driven auto-compaction (proactive + recovery) ([#236](https://github.com/bipa-app/agent-sdk/pull/236))
- *(observability)* tool/subagent/MCP/compaction metric assertions and skip-on-expansion guard ([#232](https://github.com/bipa-app/agent-sdk/pull/232))
- *(observability)* record streaming TTFC and time-per-output-chunk ([#231](https://github.com/bipa-app/agent-sdk/pull/231))
- *(observability)* span links for replay & subagent-of relations (ENG-8292) ([#229](https://github.com/bipa-app/agent-sdk/pull/229))
- *(observability)* GenAI client metrics + SDK-specific meters (ENG-8293) ([#230](https://github.com/bipa-app/agent-sdk/pull/230))
- *(observability)* span events for streaming, retries, lifecycle (ENG-8291) ([#228](https://github.com/bipa-app/agent-sdk/pull/228))
- *(observability)* RunOptions for per-run Langfuse trace metadata (ENG-8290) ([#226](https://github.com/bipa-app/agent-sdk/pull/226))
- *(observability)* native Langfuse attribute helpers (ENG-8289) ([#225](https://github.com/bipa-app/agent-sdk/pull/225))
- *(observability)* propagate Langfuse baggage onto every SDK span (ENG-8288) ([#224](https://github.com/bipa-app/agent-sdk/pull/224))
- *(otel)* add agent-sdk-otel bootstrap helpers (ENG-8287) ([#222](https://github.com/bipa-app/agent-sdk/pull/222))
- *(events)* emit AutoRetryStart/End during transient LLM retries ([#213](https://github.com/bipa-app/agent-sdk/pull/213))
- *(agent-server)* stream TextDelta/ThinkingDelta events during root turns ([#209](https://github.com/bipa-app/agent-sdk/pull/209))
- PII redaction layer — baseline detectors + observability & journal wiring ([#207](https://github.com/bipa-app/agent-sdk/pull/207))
- *(providers)* add ToolChoice to ChatRequest for forced tool calling ([#204](https://github.com/bipa-app/agent-sdk/pull/204))
- *(otel)* track cached token usage breakdown ([#120](https://github.com/bipa-app/agent-sdk/pull/120))

### Fixed

- *(features)* compile with --no-default-features + add CI feature matrix ([#278](https://github.com/bipa-app/agent-sdk/pull/278))
- *(mcp)* bound pending-request map — remove entry on timeout (ENG-8736, Phase 14·C) ([#277](https://github.com/bipa-app/agent-sdk/pull/277))
- *(obs)* instrument daemon worker LLM + tool boundaries ([#269](https://github.com/bipa-app/agent-sdk/pull/269))
- *(agent-loop)* race tool execution against cancel token at SDK boundary ([#247](https://github.com/bipa-app/agent-sdk/pull/247))
- *(compaction)* chain-aware split selection + recovery from projection ([#237](https://github.com/bipa-app/agent-sdk/pull/237))
- *(agent-server/worker)* fix child retry budget, suspension idempotency, and dropped text blocks ([#141](https://github.com/bipa-app/agent-sdk/pull/141))

### Other

- Phase 13 · D — Distribution: crates.io readiness + release automation + binding spike (ENG-8728) ([#273](https://github.com/bipa-app/agent-sdk/pull/273))
- *(pre-public)* revert migration-comment scrub + neutralize internal Linear link ([#268](https://github.com/bipa-app/agent-sdk/pull/268))
- Phase 12 · D — MIT relicense + governance + Bipa scrub + full-history secret scan (ENG-8716) ([#265](https://github.com/bipa-app/agent-sdk/pull/265))
- Phase 12 · C — CLI can run an agent + quickstart examples (ENG-8715) ([#264](https://github.com/bipa-app/agent-sdk/pull/264))
- Phase 12 · A — API ergonomics + façade curation (ENG-8713) ([#266](https://github.com/bipa-app/agent-sdk/pull/266))
- *(agent-sdk)* cancellation + message-lifecycle edge-case matrix (Phase 11 · C, ENG-8710) ([#259](https://github.com/bipa-app/agent-sdk/pull/259))
- Phase 10 · A — Cancellation completeness: LLM/streaming/compaction + Cancelled event (ENG-8703) ([#256](https://github.com/bipa-app/agent-sdk/pull/256))
- *(observability)* conformance + privacy integration tests (Phase 9 · F1, ENG-8305) ([#246](https://github.com/bipa-app/agent-sdk/pull/246))
- *(privacy)* lift RedactionPolicy into agent-sdk-foundation (ENG-8286) ([#221](https://github.com/bipa-app/agent-sdk/pull/221))
- *(observability)* add Phase 9 inventory & gap report (ENG-8285) ([#220](https://github.com/bipa-app/agent-sdk/pull/220))
- *(loop)* run consecutive Observe-tier tool calls in parallel ([#201](https://github.com/bipa-app/agent-sdk/pull/201))
- bumping old dependencies to free bipa main of duplicated stuff ([#200](https://github.com/bipa-app/agent-sdk/pull/200))
- *(tools)* run built-in SDK tools through the v2 durable runtime ([#194](https://github.com/bipa-app/agent-sdk/pull/194))
- Convert Agent SDK repo to private distribution ([#193](https://github.com/bipa-app/agent-sdk/pull/193))
- summary-only parent subagent visibility ([#181](https://github.com/bipa-app/agent-sdk/pull/181))
- add gRPC local daemon transport ([#169](https://github.com/bipa-app/agent-sdk/pull/169))
- sdk/v2 ([#117](https://github.com/bipa-app/agent-sdk/pull/117))
