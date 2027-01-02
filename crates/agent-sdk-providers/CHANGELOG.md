# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.19.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.18.0...agent-sdk-providers-v0.19.0) - 2027-01-02

### Added

- *(providers)* thinking blocks record their route; the Anthropic API leaves out another route's ([#577](https://github.com/bipa-app/agent-sdk/pull/577))
- *(providers)* [**breaking**] haiku(), sonnet() and opus() move to the 5.5 models ([#576](https://github.com/bipa-app/agent-sdk/pull/576))
- *(providers)* [**breaking**] Claude on Amazon Bedrock's runtime API ([#574](https://github.com/bipa-app/agent-sdk/pull/574))
- *(providers)* Anthropic sends response_format as JSON outputs (output_config.format) ([#573](https://github.com/bipa-app/agent-sdk/pull/573))
- *(providers)* [**breaking**] the Responses API runs stateless on any host, with per-host fields and a zero-retention mode ([#571](https://github.com/bipa-app/agent-sdk/pull/571))
- *(providers)* an OAuth request carries Claude Code's agent beta profile, as omp does ([#553](https://github.com/bipa-app/agent-sdk/pull/553))
- *(providers)* an OAuth request carries accept: application/json, as Claude Code, pi and omp do ([#552](https://github.com/bipa-app/agent-sdk/pull/552))
- *(providers)* an OAuth request forges Claude Code's SDK fingerprint as omp does ([#551](https://github.com/bipa-app/agent-sdk/pull/551))
- *(providers)* AnthropicProvider::claude_code_gateway shapes a gateway bearer's requests as Claude Code ([#545](https://github.com/bipa-app/agent-sdk/pull/545))
- *(sdk)* [**breaking**] tools declare replay; recovery never re-runs an undeclared tool ([#488](https://github.com/bipa-app/agent-sdk/pull/488))
- *(providers)* add Gemini 4 Argon, refresh the Gemini lineup, and fix GPT-5.6 prices ([#481](https://github.com/bipa-app/agent-sdk/pull/481))
- *(server)* [**breaking**] request-only context hook on AgentDefinition ([#464](https://github.com/bipa-app/agent-sdk/pull/464))
- *(providers)* add GPT-6.1 Sol capabilities ([#460](https://github.com/bipa-app/agent-sdk/pull/460))
- *(providers)* add Claude Sonnet 5.5 capabilities ([#456](https://github.com/bipa-app/agent-sdk/pull/456))
- *(providers)* GPT-6 family and Claude Fable 5.1; fix prompt_cache_key length and Anthropic keep-alives ([#455](https://github.com/bipa-app/agent-sdk/pull/455))
- *(providers)* add Claude Opus 5.5 capabilities ([#454](https://github.com/bipa-app/agent-sdk/pull/454))
- *(providers)* add bounded embedding API ([#440](https://github.com/bipa-app/agent-sdk/pull/440))

### Fixed

- *(ci)* make main green on Rust 1.101 (clippy, rustdoc links, RustSec) ([#583](https://github.com/bipa-app/agent-sdk/pull/583))
- *(attachments)* image content from any tool is checked before it reaches a provider ([#569](https://github.com/bipa-app/agent-sdk/pull/569))
- *(read)* images reach the model as attachments, not spilled text ([#566](https://github.com/bipa-app/agent-sdk/pull/566))
- *(providers)* native-tls merges the fallback roots, and its fallback is tested ([#560](https://github.com/bipa-app/agent-sdk/pull/560))
- *(providers)* trust bundled roots when the system CA store is empty ([#559](https://github.com/bipa-app/agent-sdk/pull/559))
- *(providers)* gate tests that reach into a provider behind its feature; check provider test targets in the feature matrix ([#501](https://github.com/bipa-app/agent-sdk/pull/501))
- *(pricing)* OpenAI rows at their Standard tier, not the Batch tier ([#487](https://github.com/bipa-app/agent-sdk/pull/487))
- *(pricing)* Claude Sonnet 5 at its standard $2/$10 ([#485](https://github.com/bipa-app/agent-sdk/pull/485))
- *(gemini)* count thinking tokens as output ([#484](https://github.com/bipa-app/agent-sdk/pull/484))
- *(gemini)* send type-list tool schemas in a shape the Schema proto parses ([#483](https://github.com/bipa-app/agent-sdk/pull/483))
- *(tools)* accept null for every optional built-in tool input field ([#482](https://github.com/bipa-app/agent-sdk/pull/482))
- *(server,sdk)* [**breaking**] run a batch's mutating tool calls alone and in model order ([#476](https://github.com/bipa-app/agent-sdk/pull/476))
- *(compaction)* [**breaking**] report what crossed which threshold; resolve dated model snapshots ([#478](https://github.com/bipa-app/agent-sdk/pull/478))
- *(server)* [**breaking**] size worker max_tokens to the serving model; correct output ceilings ([#472](https://github.com/bipa-app/agent-sdk/pull/472))
- *(server,codex)* key daemon requests by thread so Codex prompt caching hits ([#471](https://github.com/bipa-app/agent-sdk/pull/471))
- *(compaction)* [**breaking**] trigger on real per-model context occupancy ([#465](https://github.com/bipa-app/agent-sdk/pull/465))
- *(providers)* [**breaking**] unique tool-call ids, strict-safe schemas, argument-stream liveness; thread-scoped execution cache ([#467](https://github.com/bipa-app/agent-sdk/pull/467))
- *(anthropic)* Claude Code 2.1.296 OAuth parity and Claude Haiku 5.5 ([#463](https://github.com/bipa-app/agent-sdk/pull/463))
- *(providers)* serialize image attachments as Chat Completions image_url parts ([#451](https://github.com/bipa-app/agent-sdk/pull/451))
- *(providers)* fold openai-codex into the OpenAI attachment policy ([#448](https://github.com/bipa-app/agent-sdk/pull/448))

### Other

- *(providers)* the way-back live test replays Bedrock's blocks unrouted ([#578](https://github.com/bipa-app/agent-sdk/pull/578))
- *(ci)* repair the rust 1.99 clippy and deprecation breakage on main ([#462](https://github.com/bipa-app/agent-sdk/pull/462))

## [0.18.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.17.0...agent-sdk-providers-v0.18.0) - 2026-08-04

### Added

- *(tls)* let consumers choose the TLS backend ([#436](https://github.com/bipa-app/agent-sdk/pull/436))
- *(compaction)* Snapcompact engine, cutover, and hardening (ENG-9528) ([#433](https://github.com/bipa-app/agent-sdk/pull/433))

### Other

- *(deps)* update every dependency and pin explicit feature sets ([#435](https://github.com/bipa-app/agent-sdk/pull/435))

## [0.17.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.16.0...agent-sdk-providers-v0.17.0) - 2026-08-01

### Added

- *(providers)* expose rejects_budget_thinking on ModelCapabilities ([#417](https://github.com/bipa-app/agent-sdk/pull/417))
- *(providers,server)* honor ThinkingDisplay across providers and expose it on AgentDefinition ([#416](https://github.com/bipa-app/agent-sdk/pull/416))

### Fixed

- *(openai)* separate reasoning-summary sections with a blank line ([#422](https://github.com/bipa-app/agent-sdk/pull/422))

## [0.16.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.15.0...agent-sdk-providers-v0.16.0) - 2026-07-28

### Added

- *(providers)* report which speed tier actually served a request ([#409](https://github.com/bipa-app/agent-sdk/pull/409))
- *(providers)* add premium speed tiers (Anthropic fast mode, OpenAI priority) ([#408](https://github.com/bipa-app/agent-sdk/pull/408))
- *(providers)* register Claude Opus 5 and point the opus alias at it ([#406](https://github.com/bipa-app/agent-sdk/pull/406))

## [0.15.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.14.0...agent-sdk-providers-v0.15.0) - 2026-07-24

### Other

- Attribute attempts to the route that actually served the stream ([#402](https://github.com/bipa-app/agent-sdk/pull/402))

## [0.14.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.13.1...agent-sdk-providers-v0.14.0) - 2026-07-23

### Fixed

- *(codex)* stream collected chat responses ([#393](https://github.com/bipa-app/agent-sdk/pull/393))
- *(compaction)* recover OpenAI Responses threads from context overflow ([#389](https://github.com/bipa-app/agent-sdk/pull/389))

### Other

- Persist terminal reasons and live subagent usage ([#394](https://github.com/bipa-app/agent-sdk/pull/394))
- persist turn attempt evidence ([#392](https://github.com/bipa-app/agent-sdk/pull/392))

## [0.13.1](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.13.0...agent-sdk-providers-v0.13.1) - 2026-07-14

### Other

- add the missing #380 entry to the 0.13.0 changelogs ([#382](https://github.com/bipa-app/agent-sdk/pull/382))

## [0.13.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.12.0...agent-sdk-providers-v0.13.0) - 2026-07-14

### Added

- *(providers)* [**breaking**] carry Retry-After through streaming errors + parse body-embedded retry hints ([#366](https://github.com/bipa-app/agent-sdk/pull/366))
- *(sdk)* budget consults dynamic model catalog with static fallback ([#356](https://github.com/bipa-app/agent-sdk/pull/356)) ([#368](https://github.com/bipa-app/agent-sdk/pull/368))

### Fixed

- *(sdk,providers)* bill reasoning at max-rate; take max of complete candidate estimates ([#380](https://github.com/bipa-app/agent-sdk/pull/380))

## [0.12.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.8...agent-sdk-providers-v0.12.0) - 2026-07-12

### Fixed

- *(anthropic,server)* bound silent streams so stalled connections retry instead of hanging ([#357](https://github.com/bipa-app/agent-sdk/pull/357))
- *(openai-codex)* preserve atomic streamed tool calls ([#353](https://github.com/bipa-app/agent-sdk/pull/353))

## [0.11.8](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.7...agent-sdk-providers-v0.11.8) - 2026-07-11

### Other

- update Cargo.toml dependencies

## [0.11.7](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.6...agent-sdk-providers-v0.11.7) - 2026-07-11

### Fixed

- *(openai-codex)* parse non-terminal response statuses in stream events ([#347](https://github.com/bipa-app/agent-sdk/pull/347))

### Added

- *(openai)* add GPT-5.6 Sol, Terra, and Luna factories; exact reasoning, API-surface, tool, storage, and prompt-cache controls; and surface-scoped capability metadata

### Fixed

- *(openai)* preserve encrypted Responses reasoning items across tool turns, surface refusals and incomplete responses accurately, normalize strict schemas, retain output-item ordering, and reject truncated streams instead of committing partial success
- *(openai)* serialize Chat Completions `reasoning_effort` as a scalar, remove the implicit 4K output cap for known models, map cache-write usage, and honor explicit GPT-5.6 cache breakpoints

## [0.11.6](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.5...agent-sdk-providers-v0.11.6) - 2026-07-09

### Fixed

- *(gemini)* preserve nested schema property names in tool/response conversion ([#340](https://github.com/bipa-app/agent-sdk/pull/340))

## [0.11.5](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.4...agent-sdk-providers-v0.11.5) - 2026-07-09

### Added

- wire task wakeup + interleaved-thinking beta on API-key auth (Fixes 1, 3, 8) ([#338](https://github.com/bipa-app/agent-sdk/pull/338))

## [0.11.4](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.3...agent-sdk-providers-v0.11.4) - 2026-07-08

### Fixed

- *(anthropic)* surface mid-stream SSE `error` events instead of dropping them ([#334](https://github.com/bipa-app/agent-sdk/pull/334))

## [0.11.3](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.2...agent-sdk-providers-v0.11.3) - 2026-07-07

### Other

- release v0.11.3 ([#329](https://github.com/bipa-app/agent-sdk/pull/329))

## [0.11.2](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.11.1...agent-sdk-providers-v0.11.2) - 2026-07-01

### Added

- *(model-capabilities)* add claude-sonnet-5 ([#326](https://github.com/bipa-app/agent-sdk/pull/326))

## [0.11.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.10.0...agent-sdk-providers-v0.11.0) - 2026-06-14

### Added

- *(providers)* dynamic model discovery + third-party capability/pricing feed ([#317](https://github.com/bipa-app/agent-sdk/pull/317))
- *(providers)* rate-limit Retry-After, prompt-cache control, failover, streaming-structured output, record/replay provider ([#311](https://github.com/bipa-app/agent-sdk/pull/311))

### Fixed

- *(providers)* stop Codex WebSocket stalls in WS-hostile networks ([#318](https://github.com/bipa-app/agent-sdk/pull/318))

## [0.10.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.9.2...agent-sdk-providers-v0.10.0) - 2026-06-11

### Added

- [**breaking**] deep-review fix sweep — 272 findings across all crates ([#306](https://github.com/bipa-app/agent-sdk/pull/306))

### Fixed

- *(providers)* preserve streamed openai usage ([#305](https://github.com/bipa-app/agent-sdk/pull/305))

### Other

- release v0.9.3 ([#307](https://github.com/bipa-app/agent-sdk/pull/307))

## [0.9.2](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.9.1...agent-sdk-providers-v0.9.2) - 2026-06-09

### Added

- *(providers)* add Claude Fable 5 model support ([#297](https://github.com/bipa-app/agent-sdk/pull/297))

### Fixed

- *(providers)* streaming reasoning fallback + multi-turn reasoning echo-back + MiniMax cache price ([#291](https://github.com/bipa-app/agent-sdk/pull/291))

## [0.9.1](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.9.0...agent-sdk-providers-v0.9.1) - 2026-06-04

### Added

- *(providers)* register open-model capabilities + reasoning-response fallback ([#288](https://github.com/bipa-app/agent-sdk/pull/288))

## [0.9.0](https://github.com/bipa-app/agent-sdk/compare/agent-sdk-providers-v0.8.0...agent-sdk-providers-v0.9.0) - 2026-06-02

### Added

- *(api)* [**breaking**] mark public wire/streaming enums #[non_exhaustive] + serde(other) StopReason (ENG-8734, Phase 14·A) ([#279](https://github.com/bipa-app/agent-sdk/pull/279))
- *(structured-output)* schema-validated structured output (ENG-8725) ([#272](https://github.com/bipa-app/agent-sdk/pull/272))
- *(agent-sdk)* feature-gate providers/tools & replace deprecated serde_yaml (ENG-8714) ([#267](https://github.com/bipa-app/agent-sdk/pull/267))
- *(providers)* register Claude Opus 4.8; correct Opus 4.7/4.8 pricing ([#250](https://github.com/bipa-app/agent-sdk/pull/250))
- *(agent-server)* stream TextDelta/ThinkingDelta events during root turns ([#209](https://github.com/bipa-app/agent-sdk/pull/209))
- *(providers)* add ToolChoice to ChatRequest for forced tool calling ([#204](https://github.com/bipa-app/agent-sdk/pull/204))
- *(providers)* RefreshingProvider wrapper with 401 retry ([#192](https://github.com/bipa-app/agent-sdk/pull/192))
- *(otel)* track cached token usage breakdown ([#120](https://github.com/bipa-app/agent-sdk/pull/120))
- *(agent-server/worker)* Phase 4.4 tool-boundary suspension and child task dispatch ([#139](https://github.com/bipa-app/agent-sdk/pull/139))

### Fixed

- *(features)* compile with --no-default-features + add CI feature matrix ([#278](https://github.com/bipa-app/agent-sdk/pull/278))
- *(providers)* register Claude Opus 4.7 with adaptive-thinking requirement ([#202](https://github.com/bipa-app/agent-sdk/pull/202))

### Other

- Phase 13 · D — Distribution: crates.io readiness + release automation + binding spike (ENG-8728) ([#273](https://github.com/bipa-app/agent-sdk/pull/273))
- Phase 12 · D — MIT relicense + governance + Bipa scrub + full-history secret scan (ENG-8716) ([#265](https://github.com/bipa-app/agent-sdk/pull/265))
- Phase 12 · A — API ergonomics + façade curation (ENG-8713) ([#266](https://github.com/bipa-app/agent-sdk/pull/266))
- Phase 11 · E — Provider determinism & CI tiering; re-enable streaming tests (ENG-8712) ([#262](https://github.com/bipa-app/agent-sdk/pull/262))
- bumping old dependencies to free bipa main of duplicated stuff ([#200](https://github.com/bipa-app/agent-sdk/pull/200))
- Convert Agent SDK repo to private distribution ([#193](https://github.com/bipa-app/agent-sdk/pull/193))
- sdk/v2 ([#117](https://github.com/bipa-app/agent-sdk/pull/117))
