use super::helpers::{pending_tool_index, send_event, turns_to_u32};
use super::tool_execution::{append_tool_results, execute_confirmed_tool, execute_tool_call};
use super::turn::execute_turn;
use super::types::{
    ConvertTurnResultParams, ExecuteTurnParameters, InitializedState, InternalTurnResult,
    PersistentDoneParams, PreEvaluatedRequest, ResumeData, ResumeProcessingParameters,
    ResumeProcessingResult, ResumeSummaryMetrics, RunLoopParameters, RunLoopTurnResultParams,
    RunLoopTurnsParams, SingleTurnResumeParams, ToolCallExecutionContext, ToolExecutionOutcome,
    TurnContext, TurnParameters,
};

use crate::types::TurnOptions;

use super::budget;
use crate::authority::EventAuthority;
use crate::context::{CompactionConfig, ContextCompactor};
use crate::events::AgentEvent;
use crate::hooks::AgentHooks;
use crate::llm::{LlmProvider, Message, StopReason};
use crate::pricing::CostEstimator;
use crate::stores::{EventStore, MessageStore, StateStore, ToolExecutionStore};
use crate::tools::{ToolContext, ToolRegistry};
use crate::types::{
    AgentConfig, AgentContinuation, AgentError, AgentInput, AgentRunState, AgentState,
    BudgetLimitKind, ContinuationEnvelope, ThreadId, TokenUsage, ToolResult, TurnOutcome,
    TurnSummary, UsageLimits,
};
use agent_sdk_foundation::audit::AuditProvenance;
use log::warn;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

enum RunLoopTurnAction {
    Continue {
        /// Ingestion-time `pre_llm_request` decision for the next turn's
        /// first LLM call — `Some` only when the persistent-mode park just
        /// ingested a fresh injected message (whose guard already ran).
        first_request_decision: Option<PreEvaluatedRequest>,
    },
    FinishRun,
    Return(AgentRunState),
}

/// Stamp the run's SDK-boundary controls onto the tool context.
///
/// Injects the run's cancel token and the configured per-tool timeout
/// (`AgentConfig::tool_timeout_ms`) so the tool-execution boundary can
/// race every tool's `execute()` against both. Mirrors the historical
/// `with_cancel_token` injection and is the single place the timeout
/// crosses from config into the tool context.
fn apply_tool_boundary_controls<Ctx>(
    tool_context: ToolContext<Ctx>,
    cancel_token: &tokio_util::sync::CancellationToken,
    tool_timeout_ms: Option<u64>,
) -> ToolContext<Ctx> {
    let tool_context = tool_context.with_cancel_token(cancel_token.clone());
    match tool_timeout_ms {
        Some(ms) => tool_context.with_tool_timeout(std::time::Duration::from_millis(ms)),
        None => tool_context,
    }
}

/// Initialize agent state from the given input.
///
/// Handles the three input variants:
/// - `Text`/`Message`: Creates/loads state, appends user message
/// - `Resume`: Restores from continuation state
/// - `Continue`: Loads existing state to continue execution
pub(super) async fn initialize_from_input<M, S>(
    input: AgentInput,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    state_store: &Arc<S>,
    execution_store: Option<&Arc<dyn ToolExecutionStore>>,
    audit_sink: &Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &agent_sdk_foundation::audit::AuditProvenance,
) -> Result<InitializedState, AgentError>
where
    M: MessageStore,
    S: StateStore,
{
    match input {
        AgentInput::Text(user_message) => {
            recover_orphaned_tool_use(thread_id, message_store).await?;
            let msg = Message::user(&user_message);
            initialize_from_message(msg, thread_id, message_store, state_store).await
        }
        AgentInput::Message(blocks) => {
            recover_orphaned_tool_use(thread_id, message_store).await?;
            let msg = Message::user_with_content(blocks);
            initialize_from_message(msg, thread_id, message_store, state_store).await
        }
        AgentInput::Resume {
            continuation: envelope,
            tool_call_id,
            confirmed,
            rejection_reason,
        } => {
            // Validate continuation version
            let continuation = Box::new(
                envelope
                    .unwrap_validated()
                    .map_err(|msg| AgentError::new(msg, false))?,
            );

            // Validate thread_id matches
            if continuation.thread_id != *thread_id {
                return Err(AgentError::new(
                    format!(
                        "Thread ID mismatch: continuation is for {}, but resuming on {}",
                        continuation.thread_id, thread_id
                    ),
                    false,
                ));
            }

            Ok(InitializedState {
                turn: continuation.turn,
                total_usage: continuation.total_usage.clone(),
                state: continuation.state.clone(),
                resume_data: Some(ResumeData {
                    continuation,
                    tool_call_id,
                    confirmed,
                    rejection_reason,
                }),
                first_request_decision: None,
            })
        }
        AgentInput::SubmitToolResults {
            continuation: envelope,
            results,
        } => {
            let continuation = Box::new(
                envelope
                    .unwrap_validated()
                    .map_err(|msg| AgentError::new(msg, false))?,
            );
            initialize_from_tool_results(
                continuation,
                results,
                thread_id,
                message_store,
                execution_store,
                audit_sink,
                provenance,
            )
            .await
        }
        AgentInput::Continue => {
            let state = match state_store.load(thread_id).await {
                Ok(Some(s)) => s,
                Ok(None) => {
                    return Err(AgentError::new(
                        "Cannot continue: no state found for thread",
                        false,
                    ));
                }
                Err(e) => {
                    return Err(AgentError::new(format!("Failed to load state: {e}"), false));
                }
            };

            recover_orphaned_tool_use(thread_id, message_store).await?;

            Ok(InitializedState {
                turn: state.turn_count,
                total_usage: state.total_usage.clone(),
                state,
                resume_data: None,
                first_request_decision: None,
            })
        }
    }
}

/// Shared initialization for `Text` and `Message` inputs: load or create state,
/// append the user message, and return an `InitializedState` keyed off the
/// loaded state's `turn_count`.
///
/// The turn counter is seeded from `state.turn_count` (exactly like the
/// `Continue` arm), not hardcoded to 0: a second `Text`/`Message` run on a
/// thread whose earlier turns were already closed via `finish_turn` must key
/// its new events under the next turn, or the event store rejects the append
/// to an already-finished turn. The accumulated usage is likewise carried
/// forward so `state.total_usage` stays monotonic across runs on the thread.
async fn initialize_from_message<M, S>(
    user_msg: Message,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    state_store: &Arc<S>,
) -> Result<InitializedState, AgentError>
where
    M: MessageStore,
    S: StateStore,
{
    let state = match state_store.load(thread_id).await {
        Ok(Some(s)) => s,
        Ok(None) => AgentState::new(thread_id.clone()),
        Err(e) => {
            return Err(AgentError::new(format!("Failed to load state: {e}"), false));
        }
    };

    if let Err(e) = message_store.append(thread_id, user_msg).await {
        return Err(AgentError::new(
            format!("Failed to append message: {e}"),
            false,
        ));
    }

    Ok(InitializedState {
        turn: state.turn_count,
        total_usage: state.total_usage.clone(),
        state,
        resume_data: None,
        first_request_decision: None,
    })
}

/// Handle `AgentInput::SubmitToolResults`: validate, detect replay, append
/// results, return state.
///
/// This is the **external tool runtime** audit point. For each submitted
/// [`ExternalToolResult`] the SDK emits one of:
///
/// - [`ToolAuditOutcome::Replayed`] — the execution store already has a
///   completed record for this `tool_call_id`, so the SDK served the
///   previously recorded result instead of re-appending.
/// - [`ToolAuditOutcome::Completed`] — the first-time submission; the
///   SDK records the execution and appends the result.
/// - [`ToolAuditOutcome::PersistenceFailed`] — the durable append failed
///   after the `Completed` record was already emitted.
///
/// Replay detection uses the same execution store the inline path uses
/// for idempotency. When no execution store is wired the SDK always
/// treats submissions as first-time `Completed`.
///
/// ## Durability ordering
///
/// The SDK writes to the message store **first** and only then marks the
/// execution store, so that if `append_tool_results` fails the caller can
/// safely retry with the same continuation and have every submission
/// re-evaluated as fresh (rather than short-circuited as a replay).
/// Otherwise a transient append failure would permanently break the
/// conversation: every subsequent retry would see a "completed"
/// execution entry, skip the append, and leave the assistant message
/// with dangling `ToolUse` blocks.
async fn initialize_from_tool_results<M: MessageStore>(
    continuation: Box<AgentContinuation>,
    results: Vec<crate::types::ExternalToolResult>,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    execution_store: Option<&Arc<dyn ToolExecutionStore>>,
    audit_sink: &Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &agent_sdk_foundation::audit::AuditProvenance,
) -> Result<InitializedState, AgentError> {
    use agent_sdk_foundation::audit::ToolAuditOutcome;

    if continuation.thread_id != *thread_id {
        return Err(AgentError::new(
            format!(
                "Thread ID mismatch: continuation is for {}, but resuming on {}",
                continuation.thread_id, thread_id
            ),
            false,
        ));
    }

    validate_external_tool_results(&continuation, &results)?;

    let tool_results: Vec<(String, crate::types::ToolResult)> = results
        .into_iter()
        .map(|r| (r.tool_call_id, r.result))
        .collect();

    // Partition submissions into first-time and replays. A replay is a
    // submission whose tool_call_id already has a completed entry in the
    // execution store. Replays are audited as `Replayed` and do NOT get
    // re-appended to the message store; first-time submissions are
    // audited as `Completed` and persisted normally.
    //
    // NOTE: we do NOT write to the execution store here. The execution
    // store is only updated AFTER `append_tool_results` succeeds, so
    // that a transient message-store failure can be safely retried
    // without leaving orphaned "completed" execution rows that would
    // short-circuit the retry as a replay. See the durability ordering
    // note on the function doc above.
    let mut fresh_results: Vec<(String, crate::types::ToolResult)> =
        Vec::with_capacity(tool_results.len());
    for (tool_call_id, result) in tool_results {
        let already_completed = match execution_store {
            Some(store) => store
                .get_execution(thread_id, &tool_call_id)
                .await
                .ok()
                .flatten()
                .is_some_and(|execution| execution.is_completed()),
            None => false,
        };
        if already_completed {
            emit_external_tool_audit(
                audit_sink,
                provenance,
                &continuation,
                &tool_call_id,
                ToolAuditOutcome::Replayed {
                    result: result.clone(),
                },
            )
            .await;
        } else {
            // Audit `Completed` *before* the append. Sink consumers see
            // the provider-reported outcome first; if the append then
            // fails a follow-up `PersistenceFailed` record is emitted
            // below so consumers can reconcile the durability gap.
            emit_external_tool_audit(
                audit_sink,
                provenance,
                &continuation,
                &tool_call_id,
                ToolAuditOutcome::Completed {
                    result: result.clone(),
                },
            )
            .await;
            fresh_results.push((tool_call_id, result));
        }
    }

    if fresh_results.is_empty() {
        // All submissions were replays — nothing new to persist. The
        // audit records already captured the outcome.
        return Ok(InitializedState {
            turn: continuation.turn,
            total_usage: continuation.total_usage.clone(),
            state: continuation.state.clone(),
            resume_data: None,
            first_request_decision: None,
        });
    }

    if let Err(error) = append_tool_results(&fresh_results, thread_id, message_store).await {
        // Persistence of the fresh external tool batch failed — emit one
        // PersistenceFailed record per fresh result so consumers see
        // both the intended outcome and the durability gap. The
        // execution store has *not* been written yet, so the caller can
        // safely retry the same continuation and every submission will
        // be re-evaluated as fresh.
        for (tool_call_id, result) in &fresh_results {
            emit_external_tool_audit(
                audit_sink,
                provenance,
                &continuation,
                tool_call_id,
                ToolAuditOutcome::PersistenceFailed {
                    result: Some(result.clone()),
                    error: error.message.clone(),
                },
            )
            .await;
        }
        return Err(error);
    }

    // Message-store append succeeded — now it's safe to mark the
    // execution store so the next submission of the same tool_call_id
    // is detected as a replay.
    for (tool_call_id, result) in &fresh_results {
        record_external_tool_execution(
            execution_store,
            &continuation,
            thread_id,
            tool_call_id,
            result,
        )
        .await;
    }

    Ok(InitializedState {
        turn: continuation.turn,
        total_usage: continuation.total_usage.clone(),
        state: continuation.state.clone(),
        resume_data: None,
        first_request_decision: None,
    })
}

/// Record a completed external-tool execution in the execution store.
///
/// This is the external-runtime analogue of the inline
/// [`execute_with_idempotency`](super::idempotency::execute_with_idempotency)
/// path: it writes the same `ToolExecution` row, only with `started_at`
/// and `completed_at` both set to "now" because the SDK never observed
/// the tool running. A subsequent submission of the same `tool_call_id`
/// will be detected as a replay.
async fn record_external_tool_execution(
    execution_store: Option<&Arc<dyn ToolExecutionStore>>,
    continuation: &AgentContinuation,
    thread_id: &ThreadId,
    tool_call_id: &str,
    result: &crate::types::ToolResult,
) {
    let Some(store) = execution_store else {
        return;
    };
    let pending = continuation
        .pending_tool_calls
        .iter()
        .find(|p| p.id == tool_call_id);
    let (tool_name, display_name, input) = pending.map_or_else(
        || (String::new(), String::new(), serde_json::Value::Null),
        |p| (p.name.clone(), p.display_name.clone(), p.input.clone()),
    );
    let started_at = time::OffsetDateTime::now_utc();
    let mut execution = crate::types::ToolExecution::new_in_flight(
        tool_call_id,
        thread_id.clone(),
        tool_name,
        display_name,
        input,
        started_at,
    );
    execution.complete(result.clone());
    if let Err(e) = store.record_execution(execution).await {
        warn!("Failed to record external tool execution (tool_call_id={tool_call_id}, error={e})");
    }
}

/// Emit one audit record for a submitted external tool result.
///
/// Looks the tool metadata up on the continuation's pending list so the
/// record carries the correct tier, name, and input — the values the
/// continuation already persisted at the moment the LLM requested the
/// tool call, not a wildcard guess.
///
/// `validate_external_tool_results` rejects submissions whose
/// `tool_call_id` is not in the pending list before this function runs,
/// so the fallback identity arm exists only as a defensive
/// belt-and-braces guard and should be unreachable in practice.
async fn emit_external_tool_audit(
    audit_sink: &Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &agent_sdk_foundation::audit::AuditProvenance,
    continuation: &AgentContinuation,
    tool_call_id: &str,
    outcome: agent_sdk_foundation::audit::ToolAuditOutcome,
) {
    use crate::types::ToolTier;
    use agent_sdk_foundation::audit::{ToolAuditRecord, ToolAuditRecordParams};

    let pending = continuation
        .pending_tool_calls
        .iter()
        .find(|p| p.id == tool_call_id);
    let (tool_name, display_name, tier, requested_input, effective_input) = pending.map_or_else(
        || {
            (
                String::new(),
                String::new(),
                ToolTier::Confirm,
                serde_json::Value::Null,
                serde_json::Value::Null,
            )
        },
        |p| {
            (
                p.name.clone(),
                p.display_name.clone(),
                p.tier,
                p.input.clone(),
                p.effective_input.clone(),
            )
        },
    );
    let record = ToolAuditRecord::new(ToolAuditRecordParams {
        tool_call_id: tool_call_id.to_string(),
        tool_name,
        display_name,
        tier,
        requested_input,
        effective_input,
        turn: continuation.turn,
        provenance: provenance.clone(),
        outcome,
    });
    audit_sink.record(record).await;
}

fn validate_resume_continuation(
    cont: &AgentContinuation,
    tool_call_id: &str,
) -> Result<(), AgentError> {
    if cont.awaiting_index >= cont.pending_tool_calls.len() {
        return Err(AgentError::new(
            format!(
                "Invalid continuation: awaiting_index {} out of bounds ({})",
                cont.awaiting_index,
                cont.pending_tool_calls.len()
            ),
            false,
        ));
    }
    let awaiting_tool = &cont.pending_tool_calls[cont.awaiting_index];
    if awaiting_tool.id != tool_call_id {
        return Err(AgentError::new(
            format!(
                "Tool call ID mismatch: expected {}, got {}",
                awaiting_tool.id, tool_call_id
            ),
            false,
        ));
    }
    Ok(())
}

/// Validate that the caller provided exactly one result per pending tool call.
fn validate_external_tool_results(
    cont: &AgentContinuation,
    results: &[crate::types::ExternalToolResult],
) -> Result<(), AgentError> {
    if cont.pending_tool_calls.is_empty() {
        return Err(AgentError::new(
            "Invalid continuation: no pending tool calls to resolve",
            false,
        ));
    }

    // Check for missing results.
    for pending in &cont.pending_tool_calls {
        if !results.iter().any(|r| r.tool_call_id == pending.id) {
            return Err(AgentError::new(
                format!(
                    "Missing result for tool call '{}' (tool '{}')",
                    pending.id, pending.name,
                ),
                false,
            ));
        }
    }

    // Check for unknown or duplicate tool call IDs.
    let mut seen = HashSet::with_capacity(results.len());
    for result in results {
        if !cont
            .pending_tool_calls
            .iter()
            .any(|p| p.id == result.tool_call_id)
        {
            return Err(AgentError::new(
                format!(
                    "Unknown tool call ID '{}' — not in the pending tool calls",
                    result.tool_call_id,
                ),
                false,
            ));
        }
        if !seen.insert(&result.tool_call_id) {
            return Err(AgentError::new(
                format!(
                    "Duplicate result for tool call ID '{}'",
                    result.tool_call_id,
                ),
                false,
            ));
        }
    }

    Ok(())
}

pub(super) async fn process_resume<Ctx, H, M>(
    ResumeProcessingParameters {
        resume_data,
        turn,
        total_usage,
        state,
        thread_id,
        tool_context,
        tools,
        hooks,
        event_store,
        authority,
        message_store,
        execution_store,
        audit_sink,
        provenance,
    }: ResumeProcessingParameters<'_, Ctx, H, M>,
) -> Result<ResumeProcessingResult, AgentError>
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
{
    let ResumeData {
        continuation: cont,
        tool_call_id,
        confirmed,
        rejection_reason,
    } = resume_data;
    validate_resume_continuation(&cont, &tool_call_id)?;
    // Snapshot the turn-closing LLM metadata before we mutate `cont`.
    // These describe the pre-pause LLM call (the one that produced
    // `pending_tool_calls`) and must survive any nested
    // `AwaitingConfirmation` hand-off so every resume branch reports
    // the same values as the pre-pause summary for this turn.
    let carried_metadata = CarriedTurnMetadata {
        response_id: cont.response_id.clone(),
        stop_reason: cont.stop_reason,
        tool_call_count: cont.pending_tool_calls.len(),
    };

    let awaiting_tool = &cont.pending_tool_calls[cont.awaiting_index];

    let mut tool_results = cont.completed_results.clone();
    let rejection =
        (!confirmed).then(|| rejection_reason.unwrap_or_else(|| "User rejected".to_string()));
    let confirmed_ctx = ToolCallExecutionContext {
        tool_context,
        thread_id,
        tools,
        hooks,
        event_store,
        turn,
        authority,
        execution_store,
        audit_sink,
        provenance,
    };
    let result = execute_confirmed_tool(awaiting_tool, rejection, &confirmed_ctx).await?;
    tool_results.push((awaiting_tool.id.clone(), result));

    if let Some(result) = execute_remaining_pending_tools(ExecuteRemainingParams {
        cont: &cont,
        tool_results: &mut tool_results,
        tool_context,
        thread_id,
        tools,
        hooks,
        event_store,
        turn,
        authority,
        execution_store,
        audit_sink,
        provenance,
        total_usage,
        state,
        carried: &carried_metadata,
    })
    .await?
    {
        return Ok(result);
    }

    append_tool_results(&tool_results, thread_id, message_store).await?;
    send_event(
        event_store,
        thread_id,
        turn,
        hooks,
        authority,
        AgentEvent::turn_complete(turn, cont.turn_usage.clone()),
    )
    .await?;

    Ok(ResumeProcessingResult::Completed {
        turn_usage: cont.turn_usage.clone(),
        metrics: ResumeSummaryMetrics {
            response_id: carried_metadata.response_id,
            stop_reason: carried_metadata.stop_reason,
            tool_call_count: carried_metadata.tool_call_count,
        },
    })
}

/// Turn-closing LLM metadata threaded through [`process_resume`].
///
/// The resume path never calls the LLM, so every `TurnSummary` it
/// emits has to re-use the values captured into the continuation at
/// pause time. Keeping them in a small struct makes the plumbing
/// self-documenting and stops any future resume branch from silently
/// dropping them on the floor.
struct CarriedTurnMetadata {
    response_id: Option<String>,
    stop_reason: Option<StopReason>,
    tool_call_count: usize,
}

struct ExecuteRemainingParams<'a, Ctx, H> {
    cont: &'a AgentContinuation,
    tool_results: &'a mut Vec<(String, ToolResult)>,
    tool_context: &'a ToolContext<Ctx>,
    thread_id: &'a ThreadId,
    tools: &'a Arc<ToolRegistry<Ctx>>,
    hooks: &'a Arc<H>,
    event_store: &'a Arc<dyn EventStore>,
    turn: usize,
    authority: &'a Arc<dyn EventAuthority>,
    execution_store: Option<&'a Arc<dyn ToolExecutionStore>>,
    audit_sink: &'a Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &'a AuditProvenance,
    total_usage: &'a TokenUsage,
    state: &'a AgentState,
    carried: &'a CarriedTurnMetadata,
}

/// Execute every pending tool after the one that was just confirmed.
///
/// Returns `Ok(Some(AwaitingConfirmation))` if another tool needs
/// user confirmation, `Ok(None)` if the whole batch completed, or an
/// `Err` if any tool's event plumbing failed.
///
/// The nested continuation carries the same `response_id` /
/// `stop_reason` that was threaded into this call, so the next resume
/// still reports the original turn-closing LLM metadata.
async fn execute_remaining_pending_tools<Ctx, H>(
    ExecuteRemainingParams {
        cont,
        tool_results,
        tool_context,
        thread_id,
        tools,
        hooks,
        event_store,
        turn,
        authority,
        execution_store,
        audit_sink,
        provenance,
        total_usage,
        state,
        carried,
    }: ExecuteRemainingParams<'_, Ctx, H>,
) -> Result<Option<ResumeProcessingResult>, AgentError>
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
{
    let execution_ctx = ToolCallExecutionContext {
        tool_context,
        thread_id,
        tools,
        hooks,
        event_store,
        turn,
        authority,
        execution_store,
        audit_sink,
        provenance,
    };
    for pending in cont.pending_tool_calls.iter().skip(cont.awaiting_index + 1) {
        // A shared wave may have already executed this tool before
        // pausing for confirmation on an earlier sibling; its result was
        // carried forward in the continuation's `completed_results` (and is
        // therefore already in `tool_results`). Skip re-execution to avoid
        // duplicate side effects, tool_call events, and audit records.
        if tool_results.iter().any(|(id, _)| id == &pending.id) {
            continue;
        }
        match execute_tool_call(pending, &execution_ctx).await {
            ToolExecutionOutcome::Completed { tool_id, result } => {
                tool_results.push((tool_id, result));
            }
            ToolExecutionOutcome::RequiresConfirmation {
                tool_id,
                tool_name,
                display_name,
                input,
                description,
                listen_context,
            } => {
                let pending_idx = pending_tool_index(&cont.pending_tool_calls, &tool_id)?;
                let mut pending_tool_calls = cont.pending_tool_calls.clone();
                if let Some(context) = listen_context {
                    pending_tool_calls[pending_idx].listen_context = Some(context);
                }

                return Ok(Some(ResumeProcessingResult::AwaitingConfirmation {
                    tool_call_id: tool_id,
                    tool_name,
                    display_name,
                    input,
                    description,
                    continuation: Box::new(AgentContinuation {
                        thread_id: thread_id.clone(),
                        turn,
                        total_usage: total_usage.clone(),
                        turn_usage: cont.turn_usage.clone(),
                        pending_tool_calls,
                        awaiting_index: pending_idx,
                        completed_results: std::mem::take(tool_results),
                        state: state.clone(),
                        response_id: carried.response_id.clone(),
                        stop_reason: carried.stop_reason,
                        response_content: Vec::new(),
                    }),
                }));
            }
            ToolExecutionOutcome::Error(error) => return Err(error),
        }
    }
    Ok(None)
}

async fn finish_turn_or_error(
    event_store: &Arc<dyn EventStore>,
    thread_id: &ThreadId,
    turn: usize,
) -> Result<(), AgentError> {
    event_store
        .finish_turn(thread_id, turn)
        .await
        .map_err(|error| {
            AgentError::new(format!("Failed to finish turn event store: {error}"), false)
        })
}

// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn initialize_run_loop_state<M, S>(
    input: AgentInput,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    state_store: &Arc<S>,
    execution_store: Option<&Arc<dyn ToolExecutionStore>>,
    audit_sink: &Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &agent_sdk_foundation::audit::AuditProvenance,
) -> Result<InitializedState, AgentRunState>
where
    M: MessageStore,
    S: StateStore,
{
    initialize_from_input(
        input,
        thread_id,
        message_store,
        state_store,
        execution_store,
        audit_sink,
        provenance,
    )
    .await
    .map_err(AgentRunState::Error)
}

async fn handle_run_loop_resume_state<Ctx, H, M>(
    params: ResumeProcessingParameters<'_, Ctx, H, M>,
) -> Option<AgentRunState>
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
{
    let turn = params.turn;
    let thread_id = params.thread_id;
    let event_store = params.event_store;
    let hooks = params.hooks;
    let authority = params.authority;

    match process_resume(params).await {
        Ok(ResumeProcessingResult::AwaitingConfirmation {
            tool_call_id,
            tool_name,
            display_name,
            input,
            description,
            continuation,
        }) => Some(AgentRunState::AwaitingConfirmation {
            tool_call_id,
            tool_name,
            display_name,
            input,
            description,
            continuation: Box::new(ContinuationEnvelope::wrap(*continuation)),
        }),
        Ok(ResumeProcessingResult::Completed { .. }) => {
            if let Err(store_error) = finish_turn_or_error(event_store, thread_id, turn).await {
                return Some(AgentRunState::Error(store_error));
            }
            None
        }
        Err(error) => {
            if let Err(store_error) = send_event(
                event_store,
                thread_id,
                turn,
                hooks,
                authority,
                AgentEvent::error(&error.message, error.recoverable),
            )
            .await
            {
                return Some(AgentRunState::Error(store_error));
            }
            if let Err(store_error) = finish_turn_or_error(event_store, thread_id, turn).await {
                return Some(AgentRunState::Error(store_error));
            }
            Some(AgentRunState::Error(error))
        }
    }
}

// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn initialize_single_turn_state<M, S>(
    input: AgentInput,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    state_store: &Arc<S>,
    execution_store: Option<&Arc<dyn ToolExecutionStore>>,
    audit_sink: &Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &agent_sdk_foundation::audit::AuditProvenance,
) -> Result<InitializedState, TurnOutcome>
where
    M: MessageStore,
    S: StateStore,
{
    match initialize_from_input(
        input,
        thread_id,
        message_store,
        state_store,
        execution_store,
        audit_sink,
        provenance,
    )
    .await
    {
        Ok(state) => Ok(state),
        Err(error) => Err(TurnOutcome::Error(error)),
    }
}

async fn handle_single_turn_resume_state<Ctx, H, M, S>(
    params: SingleTurnResumeParams<Ctx, H, M, S>,
) -> TurnOutcome
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    let turn = params.turn;
    let thread_id = params.thread_id.clone();
    let event_store = Arc::clone(&params.event_store);
    let outcome = handle_single_turn_resume(params).await;
    if !turn_outcome_keeps_turn_open(&outcome)
        && let Err(store_error) = finish_turn_or_error(&event_store, &thread_id, turn).await
    {
        return TurnOutcome::Error(store_error);
    }
    outcome
}

/// The looping run's first [`TurnContext`], consuming the initialized
/// state and carrying its ingestion-time `pre_llm_request` decision so
/// the hook fires exactly once for the first LLM call.
fn first_turn_context(
    mut init: InitializedState,
    thread_id: &ThreadId,
    start_time: Instant,
    cost_estimator: Option<Arc<dyn CostEstimator>>,
    #[cfg(feature = "otel")] input_kind: &'static str,
) -> TurnContext {
    let first_request_decision = init.first_request_decision.take();
    let mut ctx = build_turn_context(
        thread_id,
        init.turn,
        init.total_usage,
        init.state,
        start_time,
        cost_estimator,
        #[cfg(feature = "otel")]
        input_kind,
    );
    ctx.pending_first_request = first_request_decision;
    ctx
}

fn build_turn_context(
    thread_id: &ThreadId,
    turn: usize,
    total_usage: TokenUsage,
    state: AgentState,
    start_time: Instant,
    cost_estimator: Option<Arc<dyn CostEstimator>>,
    #[cfg(feature = "otel")] input_kind: &'static str,
) -> TurnContext {
    TurnContext {
        thread_id: thread_id.clone(),
        turn,
        total_usage,
        state,
        start_time,
        cost_estimator,
        compaction_retries: 0,
        pending_reminder: None,
        pending_first_request: None,
        response_id: None,
        stop_reason: None,
        tool_call_count: 0,
        #[cfg(feature = "otel")]
        input_kind,
    }
}

/// Build a structured [`TurnSummary`] from a [`TurnContext`] and the
/// active turn options / provenance.
///
/// Used by every `TurnOutcome` variant that carries a summary on the
/// regular turn path. Duration is measured from `ctx.start_time` so
/// every variant reports the same wall-clock interval from the start
/// of `run_turn` to the outcome construction site.
///
/// The resume path uses [`build_turn_summary_from_parts`] instead —
/// it cannot synthesise a faithful [`TurnContext`] because it never
/// called the LLM for this turn.
fn build_turn_summary(
    ctx: &TurnContext,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
    turn_usage: TokenUsage,
) -> TurnSummary {
    build_turn_summary_from_parts(TurnSummaryParts {
        thread_id: &ctx.thread_id,
        turn: ctx.turn,
        turn_usage,
        total_usage: &ctx.total_usage,
        provenance,
        response_id: ctx.response_id.as_deref(),
        stop_reason: ctx.stop_reason,
        tool_call_count: ctx.tool_call_count,
        start_time: ctx.start_time,
        turn_options,
    })
}

/// Flat inputs to [`build_turn_summary_from_parts`].
///
/// Used instead of [`TurnContext`] by call sites that do not own a
/// full turn context — currently the resume handler, which relies on
/// [`ResumeSummaryMetrics`] rehydrated from the continuation rather
/// than from a live LLM call.
struct TurnSummaryParts<'a> {
    thread_id: &'a ThreadId,
    turn: usize,
    turn_usage: TokenUsage,
    total_usage: &'a TokenUsage,
    provenance: &'a AuditProvenance,
    response_id: Option<&'a str>,
    stop_reason: Option<agent_sdk_foundation::llm::StopReason>,
    tool_call_count: usize,
    start_time: Instant,
    turn_options: &'a TurnOptions,
}

fn build_turn_summary_from_parts(parts: TurnSummaryParts<'_>) -> TurnSummary {
    TurnSummary {
        thread_id: parts.thread_id.clone(),
        turn: parts.turn,
        total_turns: turns_to_u32(parts.turn),
        turn_usage: parts.turn_usage,
        total_usage: parts.total_usage.clone(),
        provenance: parts.provenance.clone(),
        response_id: parts.response_id.map(str::to_string),
        stop_reason: parts.stop_reason,
        tool_call_count: parts.tool_call_count,
        duration_ms: duration_ms_saturating(parts.start_time.elapsed()),
        tool_runtime: parts.turn_options.tool_runtime.clone(),
        strict_durability: parts.turn_options.strict_durability,
    }
}

/// Saturating conversion from [`Duration`] to milliseconds, clamped to
/// [`u64::MAX`] on the unlikely overflow so the summary never panics on
/// a pathological clock.
fn duration_ms_saturating(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// Build a synthetic summary for outcome paths that do not go through
/// `TurnContext` — currently only the "cancelled before the first LLM
/// call" path from [`cancelled_turn_outcome`]. All LLM-level fields
/// (`response_id`, `stop_reason`, `tool_call_count`) are `None` / zero
/// because the turn never reached the LLM.
fn empty_turn_summary(
    thread_id: &ThreadId,
    turn: usize,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
) -> TurnSummary {
    TurnSummary {
        thread_id: thread_id.clone(),
        turn,
        total_turns: 0,
        turn_usage: TokenUsage::default(),
        total_usage: TokenUsage::default(),
        provenance: provenance.clone(),
        response_id: None,
        stop_reason: None,
        tool_call_count: 0,
        duration_ms: 0,
        tool_runtime: turn_options.tool_runtime.clone(),
        strict_durability: turn_options.strict_durability,
    }
}

fn cancelled_turn_outcome(
    thread_id: &ThreadId,
    turn: usize,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
) -> TurnOutcome {
    TurnOutcome::Cancelled {
        total_turns: 0,
        total_usage: TokenUsage::default(),
        summary: empty_turn_summary(thread_id, turn, provenance, turn_options),
    }
}

/// Handle a looping run cancelled before any work started: emit the
/// terminal `Cancelled` event (best-effort) so streaming consumers see a
/// closing marker, and return the cancelled run state. Nothing was
/// ingested and no hook ran — cancellation outranks the entry guards.
async fn precheck_run_loop_cancelled<H>(
    event_store: &Arc<dyn EventStore>,
    thread_id: &ThreadId,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
) -> AgentRunState
where
    H: AgentHooks,
{
    log::info!("Agent run cancelled before execution started");
    let _ = send_event(
        event_store,
        thread_id,
        0,
        hooks,
        authority,
        AgentEvent::cancelled(0, TokenUsage::default()),
    )
    .await;
    AgentRunState::Cancelled {
        total_turns: 0,
        total_usage: TokenUsage::default(),
    }
}

/// Handle a single-turn run cancelled before any work started: record
/// the root event, emit the terminal `Cancelled` event so streaming
/// consumers see a closing marker, and return the cancelled outcome.
async fn precheck_single_turn_cancelled<H>(
    event_store: &Arc<dyn EventStore>,
    thread_id: &ThreadId,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
) -> TurnOutcome
where
    H: AgentHooks,
{
    log::info!("Agent turn cancelled before execution started");
    #[cfg(feature = "otel")]
    crate::observability::instrument::record_root_event(
        "agent.cancelled",
        vec![crate::observability::attrs::kv(
            crate::observability::attrs::SDK_CANCEL_REASON,
            "cancel_token",
        )],
    );
    let _ = send_event(
        event_store,
        thread_id,
        0,
        hooks,
        authority,
        AgentEvent::cancelled(0, TokenUsage::default()),
    )
    .await;
    cancelled_turn_outcome(thread_id, 0, provenance, turn_options)
}

const fn turn_outcome_keeps_turn_open(outcome: &TurnOutcome) -> bool {
    matches!(outcome, TurnOutcome::AwaitingConfirmation { .. })
}

fn done_run_state(ctx: &TurnContext, provenance: &AuditProvenance) -> AgentRunState {
    AgentRunState::Done {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        estimated_cost_usd: budget::run_cost_usd(
            ctx.state.accumulated_cost_usd,
            ctx.cost_estimator.as_deref(),
            provenance,
            &ctx.total_usage,
        ),
    }
}

/// Evaluate the persisted usage BEFORE a fresh `Text` / `Message` prompt is
/// ingested into the thread.
///
/// Returns the loaded state plus the tripped limit when the thread is
/// already over budget, so the caller can terminate without recording the
/// prompt. Recording it would leave an unanswered user message in the
/// durable history and — worse — duplicate the prompt when the caller
/// raises the budget and resubmits. Other input kinds pass through: they
/// either append no fresh prompt (`Continue`) or answer an already-open
/// turn (`Resume` / `SubmitToolResults`, whose results must be recorded to
/// keep the history balanced) and are covered by the pre-dispatch checks.
async fn over_budget_entry_state<S>(
    params: &EntryBudgetParams<'_, impl AgentHooks, S>,
) -> Option<(AgentState, BudgetLimitKind, Option<f64>)>
where
    S: StateStore,
{
    if !matches!(params.input, AgentInput::Text(_) | AgentInput::Message(_)) {
        return None;
    }
    // A load failure is deliberately not surfaced here: initialization
    // performs its own load and reports the error through the normal path.
    let state = params
        .state_store
        .load(params.thread_id)
        .await
        .ok()
        .flatten()?;
    let (limit, cost) = budget::status(
        params.usage_limits,
        params.cost_estimator.map(Arc::as_ref),
        params.provenance,
        &state.total_usage,
        state.accumulated_cost_usd,
    )?;
    Some((state, limit, cost))
}

/// Shared inputs for the pre-ingestion budget rejection helpers
/// ([`reject_over_budget_run_entry`] / [`reject_over_budget_turn_entry`]).
struct EntryBudgetParams<'a, H, S> {
    input: &'a AgentInput,
    thread_id: &'a ThreadId,
    event_store: &'a Arc<dyn EventStore>,
    state_store: &'a Arc<S>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    provenance: &'a AuditProvenance,
    usage_limits: Option<&'a UsageLimits>,
    cost_estimator: Option<&'a Arc<dyn CostEstimator>>,
    start_time: Instant,
    #[cfg(feature = "otel")]
    input_kind: &'static str,
}

/// Looping-mode entry guard: terminate a run whose fresh prompt arrived on
/// an over-budget thread, WITHOUT ingesting the prompt. Returns `None` when
/// the input is not a fresh prompt or the thread is within budget.
async fn reject_over_budget_run_entry<H, S>(
    params: EntryBudgetParams<'_, H, S>,
) -> Option<AgentRunState>
where
    H: AgentHooks,
    S: StateStore,
{
    let (state, limit, cost) = over_budget_entry_state(&params).await?;
    let ctx = build_turn_context(
        params.thread_id,
        state.turn_count,
        state.total_usage.clone(),
        state,
        params.start_time,
        params.cost_estimator.cloned(),
        #[cfg(feature = "otel")]
        params.input_kind,
    );
    Some(
        budget_exceeded_run_state(
            &ctx,
            params.event_store,
            params.state_store,
            params.hooks,
            params.authority,
            limit,
            cost,
        )
        .await,
    )
}

/// Single-turn-mode entry guard; see [`reject_over_budget_run_entry`].
async fn reject_over_budget_turn_entry<H, S>(
    params: EntryBudgetParams<'_, H, S>,
    turn_options: &TurnOptions,
) -> Option<TurnOutcome>
where
    H: AgentHooks,
    S: StateStore,
{
    let (state, limit, estimated_cost_usd) = over_budget_entry_state(&params).await?;
    let ctx = build_turn_context(
        params.thread_id,
        state.turn_count,
        state.total_usage.clone(),
        state,
        params.start_time,
        params.cost_estimator.cloned(),
        #[cfg(feature = "otel")]
        params.input_kind,
    );
    let event_turn = ctx.turn.saturating_add(1);
    Some(
        budget_exceeded_before_single_turn(BudgetBeforeSingleTurnParams {
            ctx: &ctx,
            event_store: params.event_store,
            state_store: params.state_store,
            hooks: params.hooks,
            authority: params.authority,
            event_turn,
            provenance: params.provenance,
            turn_options,
            limit,
            estimated_cost_usd,
        })
        .await,
    )
}

/// Inputs for the guarded initialization helpers
/// ([`init_run_loop_with_entry_guard`] / [`init_single_turn_with_entry_guard`]):
/// the pre-ingestion budget guard plus the mode's input initialization.
struct GuardedInitParams<'a, Ctx, P, H, M, S> {
    input: AgentInput,
    thread_id: &'a ThreadId,
    message_store: &'a Arc<M>,
    state_store: &'a Arc<S>,
    execution_store: Option<&'a Arc<dyn ToolExecutionStore>>,
    audit_sink: &'a Arc<dyn crate::hooks::ToolAuditSink>,
    event_store: &'a Arc<dyn EventStore>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    provenance: &'a AuditProvenance,
    /// Provider / tools / config for the fresh-input `pre_llm_request`
    /// guard, which builds the request the first turn would send.
    provider: &'a Arc<P>,
    tools: &'a Arc<ToolRegistry<Ctx>>,
    config: &'a AgentConfig,
    cost_estimator: Option<&'a Arc<dyn CostEstimator>>,
    start_time: Instant,
    #[cfg(feature = "otel")]
    input_kind: &'static str,
}

impl<Ctx, P, H, M, S> GuardedInitParams<'_, Ctx, P, H, M, S> {
    /// Borrow the subset the budget entry guard needs.
    fn entry_guard(&self) -> EntryBudgetParams<'_, H, S> {
        EntryBudgetParams {
            input: &self.input,
            thread_id: self.thread_id,
            event_store: self.event_store,
            state_store: self.state_store,
            hooks: self.hooks,
            authority: self.authority,
            provenance: self.provenance,
            usage_limits: self.config.usage_limits.as_ref(),
            cost_estimator: self.cost_estimator,
            start_time: self.start_time,
            #[cfg(feature = "otel")]
            input_kind: self.input_kind,
        }
    }
}

/// The candidate user message a fresh `Text` / `Message` input would
/// append, or `None` for every other input kind.
fn fresh_input_candidate(input: &AgentInput) -> Option<Message> {
    match input {
        AgentInput::Text(text) => Some(Message::user(text)),
        AgentInput::Message(blocks) => Some(Message::user_with_content(blocks.clone())),
        _ => None,
    }
}

/// Evaluate `pre_llm_request` against the request the next turn would send
/// (current durable history + the candidate user message) BEFORE the
/// candidate is appended.
///
/// This is the fresh-input mirror of the entry-budget guard: a `Block`
/// decision must leave NOTHING ingested — otherwise a same-thread
/// rephrase-and-retry would rebuild its request WITH the blocked content in
/// history, and the PII/policy material the hook rejected would still reach
/// the provider. The returned [`PreEvaluatedRequest`] is carried into the
/// first LLM call so the hook fires exactly once per call (see the enum's
/// docs for the `Proceed` / `Modify` semantics).
async fn guard_fresh_user_message<Ctx, P, H, M>(
    candidate: &Message,
    thread_id: &ThreadId,
    message_store: &Arc<M>,
    provider: &Arc<P>,
    tools: &Arc<ToolRegistry<Ctx>>,
    config: &AgentConfig,
    hooks: &Arc<H>,
) -> Result<PreEvaluatedRequest, AgentError>
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
{
    let mut messages = message_store.get_history(thread_id).await.map_err(|e| {
        AgentError::new(
            format!("Failed to get history for the input guardrail: {e}"),
            false,
        )
    })?;
    messages.push(candidate.clone());
    let request = super::turn::build_turn_request(config, provider, thread_id, messages, tools)?;
    match hooks.pre_llm_request(&request).await {
        crate::hooks::RequestDecision::Modify(modified) => {
            Ok(PreEvaluatedRequest::Modified(modified))
        }
        crate::hooks::RequestDecision::Block(reason) => Err(AgentError::new(
            format!("LLM request blocked by guardrail: {reason}"),
            false,
        )),
        // `Proceed`, plus any future `#[non_exhaustive]` variant, proceeds
        // unchanged (mirrors `apply_pre_llm_request`).
        _ => Ok(PreEvaluatedRequest::Proceed),
    }
}

/// Run the fresh-input `pre_llm_request` guard for `Text` / `Message`
/// input; other input kinds pass through with `None` (their first call
/// evaluates the hook at turn time as usual).
///
/// Orphaned `tool_use` history is repaired first so the speculative request
/// matches what initialization will leave in place (initialization repeats
/// the recovery; it is an idempotent read + conditional rewrite).
async fn guard_fresh_input<Ctx, P, H, M, S>(
    params: &GuardedInitParams<'_, Ctx, P, H, M, S>,
) -> Result<Option<PreEvaluatedRequest>, AgentError>
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    let Some(candidate) = fresh_input_candidate(&params.input) else {
        return Ok(None);
    };
    recover_orphaned_tool_use(params.thread_id, params.message_store).await?;
    match guard_fresh_user_message(
        &candidate,
        params.thread_id,
        params.message_store,
        params.provider,
        params.tools,
        params.config,
        params.hooks,
    )
    .await
    {
        Ok(decision) => Ok(Some(decision)),
        Err(error) => {
            // Preserve the block-error event streaming consumers rely on:
            // keyed under the next, never-executed turn (left unfinished —
            // the same synthetic-marker mechanics as the entry-budget
            // rejection), or turn 1 on a fresh thread. Best-effort: the
            // block error itself must surface regardless.
            let event_turn = params
                .state_store
                .load(params.thread_id)
                .await
                .ok()
                .flatten()
                .map_or(1, |state| state.turn_count.saturating_add(1));
            if let Err(send_error) = send_event(
                params.event_store,
                params.thread_id,
                event_turn,
                params.hooks,
                params.authority,
                AgentEvent::error(error.message.clone(), error.recoverable),
            )
            .await
            {
                warn!(
                    "Failed to emit pre-ingestion guardrail event: {}",
                    send_error.message
                );
            }
            Err(error)
        }
    }
}

/// Looping-mode initialization behind the pre-ingestion guards: a fresh
/// prompt sent to an over-budget thread — or one whose speculative request
/// the `pre_llm_request` hook Blocks — terminates the run (`Err`) BEFORE
/// `initialize_from_input` can append it, leaving the history untouched so
/// the caller can raise the budget / rephrase and resubmit without the
/// rejected prompt poisoning future context.
// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn init_run_loop_with_entry_guard<Ctx, P, H, M, S>(
    params: GuardedInitParams<'_, Ctx, P, H, M, S>,
) -> Result<InitializedState, AgentRunState>
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    if let Some(rejected) = reject_over_budget_run_entry(params.entry_guard()).await {
        return Err(rejected);
    }
    let first_request_decision = match guard_fresh_input(&params).await {
        Ok(decision) => decision,
        Err(error) => return Err(AgentRunState::Error(error)),
    };
    let mut init = initialize_run_loop_state(
        params.input,
        params.thread_id,
        params.message_store,
        params.state_store,
        params.execution_store,
        params.audit_sink,
        params.provenance,
    )
    .await?;
    init.first_request_decision = first_request_decision;
    Ok(init)
}

/// Single-turn-mode counterpart of [`init_run_loop_with_entry_guard`].
// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn init_single_turn_with_entry_guard<Ctx, P, H, M, S>(
    params: GuardedInitParams<'_, Ctx, P, H, M, S>,
    turn_options: &TurnOptions,
) -> Result<InitializedState, TurnOutcome>
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    if let Some(rejected) = reject_over_budget_turn_entry(params.entry_guard(), turn_options).await
    {
        return Err(rejected);
    }
    let first_request_decision = match guard_fresh_input(&params).await {
        Ok(decision) => decision,
        Err(error) => return Err(TurnOutcome::Error(error)),
    };
    let mut init = initialize_single_turn_state(
        params.input,
        params.thread_id,
        params.message_store,
        params.state_store,
        params.execution_store,
        params.audit_sink,
        params.provenance,
    )
    .await?;
    init.first_request_decision = first_request_decision;
    Ok(init)
}

// ── Synthetic terminal markers ─────────────────────────────────────────
//
// Terminal events emitted *between* turns (budget stop, between-turns
// cancel, over-budget entry rejection) cannot append to the previous turn —
// it was already closed via `finish_turn` — so they are keyed under the
// next, never-executed turn. That synthetic turn is deliberately left
// **unfinished** and `turn_count` is NOT advanced past it:
//
// - Appends to unfinished turns are allowed, so the next run on the thread
//   simply re-enters the synthetic turn (`begin_turn` appends its `Start`
//   after the marker) — no "cannot append to finished turn" brick, and no
//   crash window between a state save and a turn finish can recreate one.
// - The marker never consumes an executed turn: a budget breach at turn 1
//   under `max_turns = 2` leaves `turn_count = 1`, so a rerun after raising
//   the budget still gets to execute turn 2.
// - Streaming/replay consumers do not depend on the turn being finished:
//   the terminal event itself is the closing marker (`run_stream` forwards
//   it; the host's follow streams close on `is_done_event`, which matches
//   the event, not the turn-finish barrier).

/// Best-effort persist of the run state when a turn (real or synthetic)
/// ends the run terminally (refusal, mid-turn cancel, budget stop).
///
/// `begin_turn` already advanced `ctx.state.turn_count` to the last
/// executed turn, but nothing else on these paths writes it back to the
/// store — and the terminal seams are the last chance to persist the run's
/// final usage/cost accounting. Without this save the next run on the
/// thread seeds a stale turn counter, `begin_turn` re-enters the finished
/// turn, and the event store rejects the append ("cannot append to finished
/// turn"). The save is best-effort so a state-store failure never masks the
/// terminal outcome; the synthetic marker turn is never finished, so a
/// failed save here cannot brick the thread either (see the module note
/// above).
/// Returns whether the save succeeded. Callers that `finish_turn` a REAL
/// turn afterwards must do so only on `true`: finishing a turn whose
/// advanced counter never persisted leaves the stored `turn_count` pointing
/// at a finished turn — the rerun brick — whereas leaving the turn
/// unfinished fails benign (appends to unfinished turns are allowed; see
/// the synthetic terminal markers note). Use
/// [`finish_terminal_turn_if_saved`] for that pattern.
async fn persist_terminal_turn_state<S>(ctx: &TurnContext, state_store: &Arc<S>) -> bool
where
    S: StateStore,
{
    match state_store.save(&ctx.state).await {
        Ok(()) => true,
        Err(error) => {
            warn!(
                "Failed to save state after terminal turn {}: {error}",
                ctx.turn
            );
            false
        }
    }
}

/// Finish a real terminal turn only when its state save succeeded.
///
/// On a failed save the turn is deliberately left unfinished: the stored
/// `turn_count` still points at (or before) this turn, so a rerun re-enters
/// it via the unfinished-turn append path instead of bricking on "cannot
/// append to finished turn". A failed `finish_turn` after a successful save
/// is logged and swallowed so it never masks the terminal outcome.
async fn finish_terminal_turn_if_saved(
    saved: bool,
    event_store: &Arc<dyn EventStore>,
    thread_id: &ThreadId,
    current_turn: usize,
    outcome_label: &str,
) {
    if !saved {
        warn!(
            "Leaving turn {current_turn} unfinished after {outcome_label}: the state save \
             failed, and finishing would leave the stored turn counter pointing at a \
             finished turn (rerun brick)"
        );
        return;
    }
    if let Err(store_error) = finish_turn_or_error(event_store, thread_id, current_turn).await {
        warn!(
            "Failed to finish turn {current_turn} after {outcome_label} (preserving terminal state): {}",
            store_error.message
        );
    }
}

/// Emit the terminal [`AgentEvent::BudgetExceeded`] (under the next,
/// not-yet-started turn) and build the matching [`AgentRunState`].
///
/// Mirrors [`emit_cancelled_event`]: the previous turn was already closed
/// by the in-loop result handler, so the terminal event is keyed under
/// `ctx.turn + 1` to avoid appending to a finished turn. The synthetic turn
/// is left unfinished and `turn_count` is not advanced (see the synthetic
/// terminal markers note above), so a rerun re-enters it without bricking
/// or consuming an executed turn.
async fn budget_exceeded_run_state<H, S>(
    ctx: &TurnContext,
    event_store: &Arc<dyn EventStore>,
    state_store: &Arc<S>,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
    limit: BudgetLimitKind,
    estimated_cost_usd: Option<f64>,
) -> AgentRunState
where
    H: AgentHooks,
    S: StateStore,
{
    warn!(
        "Run-level usage budget exceeded (turn={}, limit={limit:?})",
        ctx.turn
    );
    let event_turn = ctx.turn.saturating_add(1);
    if let Err(error) = send_event(
        event_store,
        &ctx.thread_id,
        event_turn,
        hooks,
        authority,
        AgentEvent::budget_exceeded(
            ctx.thread_id.clone(),
            ctx.turn,
            ctx.total_usage.clone(),
            ctx.start_time.elapsed(),
            estimated_cost_usd,
            limit,
        ),
    )
    .await
    {
        return AgentRunState::Error(error);
    }
    persist_terminal_turn_state(ctx, state_store).await;
    AgentRunState::BudgetExceeded {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        estimated_cost_usd,
        limit,
    }
}

fn cancelled_run_state(ctx: &TurnContext) -> AgentRunState {
    AgentRunState::Cancelled {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
    }
}

/// Emit the terminal [`AgentEvent::Cancelled`] so a streaming consumer
/// receives a closing marker and does not hang waiting for `Done`.
/// Mirrors the `Done` / `Refusal` emission shape.
///
/// `event_turn` is the **storage** turn the event is keyed under — it
/// must not be a turn that was already closed via `finish_turn`, or the
/// append is rejected. The `Cancelled` payload itself always reports
/// `ctx.turn` (the last turn the run actually reached).
async fn emit_cancelled_event<H>(
    ctx: &TurnContext,
    event_store: &Arc<dyn EventStore>,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
    event_turn: usize,
) -> Result<(), AgentError>
where
    H: AgentHooks,
{
    send_event(
        event_store,
        &ctx.thread_id,
        event_turn,
        hooks,
        authority,
        AgentEvent::cancelled(ctx.turn, ctx.total_usage.clone()),
    )
    .await
}

fn refusal_run_state(ctx: &TurnContext) -> AgentRunState {
    AgentRunState::Refusal {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
    }
}

// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn emit_persistent_turn_complete<H>(
    ctx: &TurnContext,
    event_store: &Arc<dyn EventStore>,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
    current_turn: usize,
) -> Result<(), AgentRunState>
where
    H: AgentHooks,
{
    if let Err(error) = send_event(
        event_store,
        &ctx.thread_id,
        current_turn,
        hooks,
        authority,
        AgentEvent::turn_complete(ctx.turn, ctx.total_usage.clone()),
    )
    .await
    {
        return Err(AgentRunState::Error(error));
    }
    if let Err(error) = finish_turn_or_error(event_store, &ctx.thread_id, current_turn).await {
        return Err(AgentRunState::Error(error));
    }
    Ok(())
}

/// Outcome of parking a persistent run between turns.
enum PersistentParkOutcome {
    /// A fresh injected message was ingested; its ingestion-time
    /// `pre_llm_request` decision rides into the next turn's first call.
    Resume(PreEvaluatedRequest),
    /// The run ended with this terminal state.
    End(AgentRunState),
}

/// Guard + append one injected user message.
///
/// The same before-append contract as fresh-input initialization
/// ([`guard_fresh_user_message`]): the hook evaluates the request the next
/// turn would send BEFORE the injected message is durably appended, so a
/// `Block` ends the run with the block error and NOTHING ingested — the
/// rejected content can never poison a later turn's context.
/// Borrowed plumbing for [`ingest_injected_message`], grouped so the
/// ingestion seam stays under the argument ceiling.
struct InjectedIngestParams<'a, Ctx, P, H, M> {
    ctx: &'a TurnContext,
    message_store: &'a Arc<M>,
    provider: &'a Arc<P>,
    tools: &'a Arc<ToolRegistry<Ctx>>,
    config: &'a AgentConfig,
    hooks: &'a Arc<H>,
    event_store: &'a Arc<dyn EventStore>,
    authority: &'a Arc<dyn EventAuthority>,
}

async fn ingest_injected_message<Ctx, P, H, M>(
    candidate: Message,
    InjectedIngestParams {
        ctx,
        message_store,
        provider,
        tools,
        config,
        hooks,
        event_store,
        authority,
    }: InjectedIngestParams<'_, Ctx, P, H, M>,
) -> PersistentParkOutcome
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
{
    let decision = match guard_fresh_user_message(
        &candidate,
        &ctx.thread_id,
        message_store,
        provider,
        tools,
        config,
        hooks,
    )
    .await
    {
        Ok(decision) => decision,
        Err(error) => {
            warn!(
                "Injected message rejected before ingestion: {}",
                error.message
            );
            // Mirror the fresh-input seam: streaming consumers need the
            // block error on the event stream too, keyed under the next,
            // never-executed turn (best-effort — the block error itself
            // must surface regardless).
            if let Err(send_error) = send_event(
                event_store,
                &ctx.thread_id,
                ctx.turn.saturating_add(1),
                hooks,
                authority,
                AgentEvent::error(error.message.clone(), error.recoverable),
            )
            .await
            {
                warn!(
                    "Failed to emit injected-message guardrail event: {}",
                    send_error.message
                );
            }
            return PersistentParkOutcome::End(AgentRunState::Error(error));
        }
    };
    if let Err(error) = message_store.append(&ctx.thread_id, candidate).await {
        warn!("Failed to append injected message: {error}");
        return PersistentParkOutcome::End(AgentRunState::Error(AgentError::new(
            format!("Failed to append injected message: {error}"),
            false,
        )));
    }
    PersistentParkOutcome::Resume(decision)
}

async fn handle_persistent_done<Ctx, P, H, M, S>(
    PersistentDoneParams {
        ctx,
        rx,
        message_store,
        provider,
        tools,
        config,
        state_store,
        event_store,
        hooks,
        authority,
        current_turn,
        cancel_token,
        provenance,
        usage_limits,
    }: PersistentDoneParams<'_, Ctx, P, H, M, S>,
) -> PersistentParkOutcome
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    M: MessageStore,
    H: AgentHooks,
    S: StateStore,
{
    if let Err(state) =
        emit_persistent_turn_complete(ctx, event_store, hooks, authority, current_turn).await
    {
        return PersistentParkOutcome::End(state);
    }

    // `current_turn` was just finished above, and a text-only final turn has
    // no other state checkpoint in looping mode. Persist the advanced turn
    // counter now, BEFORE any of the terminal returns below (channel-close
    // `Done`, injected-input failure, cancel): otherwise the normal end of
    // every `run_persistent` leaves a stale `turn_count` and the next run on
    // the thread bricks on "cannot append to finished turn".
    persist_terminal_turn_state(ctx, state_store).await;

    // Evaluate the budget immediately after the completed turn, BEFORE
    // parking on the input channel. Otherwise an over-budget run would sit
    // waiting, accept a later prompt into history, and then terminate
    // without answering it — consuming the caller's message for nothing.
    if let Some((limit, cost)) = budget::status(
        usage_limits,
        ctx.cost_estimator.as_deref(),
        provenance,
        &ctx.total_usage,
        ctx.state.accumulated_cost_usd,
    ) {
        return PersistentParkOutcome::End(
            budget_exceeded_run_state(ctx, event_store, state_store, hooks, authority, limit, cost)
                .await,
        );
    }

    tokio::select! {
        msg = rx.recv() => {
            match msg {
                Some(AgentInput::Text(text)) => {
                    ingest_injected_message(
                        Message::user(&text),
                        InjectedIngestParams {
                            ctx,
                            message_store,
                            provider,
                            tools,
                            config,
                            hooks,
                            event_store,
                            authority,
                        },
                    )
                    .await
                }
                Some(AgentInput::Message(blocks)) => {
                    ingest_injected_message(
                        Message::user_with_content(blocks),
                        InjectedIngestParams {
                            ctx,
                            message_store,
                            provider,
                            tools,
                            config,
                            hooks,
                            event_store,
                            authority,
                        },
                    )
                    .await
                }
                // `Resume` / `SubmitToolResults` / `Continue` carry no meaning
                // between injected user turns. Surface a clear error rather
                // than treating them like a closed channel and reporting a
                // misleading `Done`.
                Some(other) => {
                    let kind = match other {
                        AgentInput::Resume { .. } => "Resume",
                        AgentInput::SubmitToolResults { .. } => "SubmitToolResults",
                        AgentInput::Continue => "Continue",
                        AgentInput::Text(_) | AgentInput::Message(_) => "unsupported",
                    };
                    PersistentParkOutcome::End(AgentRunState::Error(AgentError::new(
                        format!(
                            "AgentHandle::input_tx received an unsupported input variant ({kind}); \
                             only Text and Message may be injected between turns"
                        ),
                        false,
                    )))
                }
                // Sender dropped — no more injected messages. Exit cleanly.
                None => PersistentParkOutcome::End(done_run_state(ctx, provenance)),
            }
        }
        () = cancel_token.cancelled() => {
            #[cfg(feature = "otel")]
            crate::observability::instrument::record_root_event(
                "agent.cancelled",
                vec![
                    crate::observability::attrs::kv(
                        crate::observability::attrs::SDK_CANCEL_REASON,
                        "cancel_token",
                    ),
                    crate::observability::attrs::kv_i64(
                        crate::observability::attrs::SDK_TURN_NUMBER,
                        i64::try_from(ctx.turn).unwrap_or(0),
                    ),
                ],
            );
            // `current_turn` was just closed by
            // `emit_persistent_turn_complete`; key the terminal event
            // under the next turn so the append is accepted. The synthetic
            // turn stays unfinished and `turn_count` untouched (see the
            // synthetic terminal markers note); the state was already
            // persisted right after the turn completed above.
            let event_turn = current_turn.saturating_add(1);
            if let Err(error) =
                emit_cancelled_event(ctx, event_store, hooks, authority, event_turn).await
            {
                return PersistentParkOutcome::End(AgentRunState::Error(error));
            }
            PersistentParkOutcome::End(cancelled_run_state(ctx))
        }
    }
}

// The large Err is deliberate: turn/run control flow rides Err on the
// hot early-exit path, and boxing it would allocate on every exit.
#[allow(clippy::result_large_err)]
async fn finish_turn_or_run_state(
    event_store: &Arc<dyn EventStore>,
    thread_id: &ThreadId,
    turn: usize,
) -> Result<(), RunLoopTurnAction> {
    finish_turn_or_error(event_store, thread_id, turn)
        .await
        .map_err(|error| RunLoopTurnAction::Return(AgentRunState::Error(error)))
}

/// Inputs for [`mid_turn_budget_run_state`].
struct MidTurnBudgetParams<'a, S> {
    ctx: &'a TurnContext,
    state_store: &'a Arc<S>,
    event_store: &'a Arc<dyn EventStore>,
    current_turn: usize,
    limit: BudgetLimitKind,
    estimated_cost_usd: Option<f64>,
}

/// Close out a looping-mode mid-turn budget stop.
///
/// Spend that accrued *inside* the turn (compaction summarization / the
/// overflow turn's own usage) crossed a limit before the next LLM call.
/// The terminal event was already emitted under the still-open turn at the
/// detection site; this is a real, begun turn, so persist the advanced
/// counter and close it like the other real-turn terminal arms.
async fn mid_turn_budget_run_state<S>(
    MidTurnBudgetParams {
        ctx,
        state_store,
        event_store,
        current_turn,
        limit,
        estimated_cost_usd,
    }: MidTurnBudgetParams<'_, S>,
) -> AgentRunState
where
    S: StateStore,
{
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    finish_terminal_turn_if_saved(
        saved,
        event_store,
        &ctx.thread_id,
        current_turn,
        "mid-turn budget stop",
    )
    .await;
    AgentRunState::BudgetExceeded {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        estimated_cost_usd,
        limit,
    }
}

/// Checkpoint a completed (continuing) turn and finish it — gated on the
/// checkpoint (the same finish-only-on-saved contract as the terminal
/// arms): if this save fails AND a later terminal save also fails — e.g.
/// the loop-top budget stop right after this turn — the durable `turn_count`
/// still points before this turn, and the unfinished turn is the only
/// thing keeping the thread rerunnable (the synthetic marker cannot repair
/// a finished turn with a stale counter).
async fn checkpoint_and_continue<S>(
    ctx: &TurnContext,
    state_store: &Arc<S>,
    event_store: &Arc<dyn EventStore>,
    current_turn: usize,
) -> RunLoopTurnAction
where
    S: StateStore,
{
    match state_store.save(&ctx.state).await {
        Ok(()) => finish_turn_or_run_state(event_store, &ctx.thread_id, current_turn)
            .await
            .map_or_else(std::convert::identity, |()| RunLoopTurnAction::Continue {
                first_request_decision: None,
            }),
        Err(error) => {
            warn!(
                "Failed to save state checkpoint: {error}; leaving turn {current_turn} \
                 unfinished so a rerun cannot re-enter a finished turn"
            );
            RunLoopTurnAction::Continue {
                first_request_decision: None,
            }
        }
    }
}

/// Park a persistent run for injected input and map the outcome onto the
/// loop action (an ingested message's `pre_llm_request` decision rides the
/// `Continue`).
async fn park_persistent_run<Ctx, P, H, M, S>(
    params: super::types::PersistentDoneParams<'_, Ctx, P, H, M, S>,
) -> RunLoopTurnAction
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    match handle_persistent_done(params).await {
        PersistentParkOutcome::Resume(decision) => RunLoopTurnAction::Continue {
            first_request_decision: Some(decision),
        },
        PersistentParkOutcome::End(state) => RunLoopTurnAction::Return(state),
    }
}

async fn handle_run_loop_turn_result<Ctx, P, H, M, S>(
    RunLoopTurnResultParams {
        result,
        ctx,
        input_rx,
        message_store,
        provider,
        tools,
        config,
        state_store,
        event_store,
        hooks,
        authority,
        cancel_token,
        current_turn,
        provenance,
        usage_limits,
    }: RunLoopTurnResultParams<'_, Ctx, P, H, M, S>,
) -> RunLoopTurnAction
where
    Ctx: Send + Sync + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    match result {
        InternalTurnResult::Continue { .. } => {
            checkpoint_and_continue(ctx, state_store, event_store, current_turn).await
        }
        InternalTurnResult::Done { .. } => {
            if let Some(rx) = input_rx {
                park_persistent_run(super::types::PersistentDoneParams {
                    ctx,
                    rx,
                    message_store,
                    provider,
                    tools,
                    config,
                    state_store,
                    event_store,
                    hooks,
                    authority,
                    current_turn,
                    cancel_token,
                    provenance,
                    usage_limits,
                })
                .await
            } else {
                RunLoopTurnAction::FinishRun
            }
        }
        InternalTurnResult::BudgetExceeded {
            limit,
            estimated_cost_usd,
            // The looping run state reports run totals; the per-turn usage
            // only feeds the single-turn summary path.
            turn_usage: _,
        } => RunLoopTurnAction::Return(
            mid_turn_budget_run_state(MidTurnBudgetParams {
                ctx,
                state_store,
                event_store,
                current_turn,
                limit,
                estimated_cost_usd,
            })
            .await,
        ),
        InternalTurnResult::Refusal { .. } => RunLoopTurnAction::Return(
            refusal_turn_run_state(ctx, state_store, event_store, current_turn).await,
        ),
        InternalTurnResult::Cancelled { .. } => {
            // The LLM call or compaction was cancelled mid-turn. The
            // turn is still open (begin_turn started it, no finish has
            // run), so emit the terminal `Cancelled` event under
            // `current_turn`. History is already balanced (no orphan
            // tool_use), then close the turn and end the run. The turn
            // counter must be persisted alongside so a rerun does not
            // re-enter the finished turn.
            if let Err(error) =
                emit_cancelled_event(ctx, event_store, hooks, authority, current_turn).await
            {
                return RunLoopTurnAction::Return(AgentRunState::Error(error));
            }
            if !persist_terminal_turn_state(ctx, state_store).await {
                // Failed save: leave the turn unfinished so the stored
                // turn counter never points at a finished turn (see
                // `finish_terminal_turn_if_saved`).
                warn!(
                    "Leaving turn {current_turn} unfinished after mid-turn cancel: the state \
                     save failed"
                );
                return RunLoopTurnAction::Return(cancelled_run_state(ctx));
            }
            finish_turn_or_run_state(event_store, &ctx.thread_id, current_turn)
                .await
                .map_or_else(std::convert::identity, |()| {
                    RunLoopTurnAction::Return(cancelled_run_state(ctx))
                })
        }
        InternalTurnResult::AwaitingConfirmation {
            tool_call_id,
            tool_name,
            display_name,
            input,
            description,
            continuation,
        } => RunLoopTurnAction::Return(AgentRunState::AwaitingConfirmation {
            tool_call_id,
            tool_name,
            display_name,
            input,
            description,
            continuation: Box::new(ContinuationEnvelope::wrap(*continuation)),
        }),
        InternalTurnResult::PendingToolCalls { .. } => finish_turn_or_run_state(
            event_store,
            &ctx.thread_id,
            current_turn,
        )
        .await
        .map_or_else(std::convert::identity, |()| {
            RunLoopTurnAction::Return(AgentRunState::Error(crate::types::AgentError::new(
                "PendingToolCalls returned in looping mode (expected inline tool execution)",
                false,
            )))
        }),
        InternalTurnResult::Error(error) => RunLoopTurnAction::Return(
            error_turn_run_state(ctx, state_store, event_store, current_turn, error).await,
        ),
    }
}

/// Close out a looping-mode turn that ended in a refusal.
///
/// The refusal turn is finished here; the advanced turn counter is
/// persisted first or the next run re-enters the finished turn and bricks
/// the thread. A failed `finish_turn` must not replace the terminal Refusal
/// state — it is logged and the refusal is still returned.
async fn refusal_turn_run_state<S>(
    ctx: &TurnContext,
    state_store: &Arc<S>,
    event_store: &Arc<dyn EventStore>,
    current_turn: usize,
) -> AgentRunState
where
    S: StateStore,
{
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    finish_terminal_turn_if_saved(saved, event_store, &ctx.thread_id, current_turn, "refusal")
        .await;
    refusal_run_state(ctx)
}

/// Close out a looping-mode turn that ended in an error.
///
/// The errored turn is finished here; the advanced turn counter is
/// persisted first or the next run re-enters the finished turn and bricks
/// the thread. This matters even for *designed* error outcomes like a
/// `pre_llm_request` guardrail block, where the caller is expected to
/// rephrase and retry. (If the turn's `Start` append never landed — e.g.
/// `begin_turn` failed — the advanced counter is still safe: the event
/// store auto-creates unstarted turns.) A failed `finish_turn` — common
/// when the same store rejection that broke the append also rejects the
/// finish — must not mask the real cause: it is logged and the original
/// turn error is returned.
async fn error_turn_run_state<S>(
    ctx: &TurnContext,
    state_store: &Arc<S>,
    event_store: &Arc<dyn EventStore>,
    current_turn: usize,
    error: AgentError,
) -> AgentRunState
where
    S: StateStore,
{
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    finish_terminal_turn_if_saved(
        saved,
        event_store,
        &ctx.thread_id,
        current_turn,
        "turn error",
    )
    .await;
    AgentRunState::Error(error)
}

async fn finish_run_loop_success<H, S>(
    ctx: TurnContext,
    state_store: &Arc<S>,
    event_store: &Arc<dyn EventStore>,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
    provenance: &AuditProvenance,
) -> AgentRunState
where
    H: AgentHooks,
    S: StateStore,
{
    if let Err(error) = state_store.save(&ctx.state).await {
        warn!("Failed to save final state: {error}");
    }

    let duration = ctx.start_time.elapsed();
    let estimated_cost_usd = budget::run_cost_usd(
        ctx.state.accumulated_cost_usd,
        ctx.cost_estimator.as_deref(),
        provenance,
        &ctx.total_usage,
    );
    if let Err(error) = send_event(
        event_store,
        &ctx.thread_id,
        ctx.turn,
        hooks,
        authority,
        AgentEvent::done_with_cost(
            ctx.thread_id.clone(),
            ctx.turn,
            ctx.total_usage.clone(),
            duration,
            estimated_cost_usd,
        ),
    )
    .await
    {
        return AgentRunState::Error(error);
    }
    if let Err(error) = finish_turn_or_error(event_store, &ctx.thread_id, ctx.turn).await {
        return AgentRunState::Error(error);
    }

    AgentRunState::Done {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        estimated_cost_usd,
    }
}

/// Terminal state for a cancel honored BETWEEN turns (at the top of the
/// run loop).
///
/// The previous turn (`ctx.turn`) was already finished by the in-loop
/// result handler, so the terminal event is keyed under the next
/// (never-started) turn to avoid appending to a closed turn. The synthetic
/// turn stays unfinished and `turn_count` untouched (see the synthetic
/// terminal markers note), so a rerun re-enters it without bricking or
/// consuming an executed turn.
async fn between_turns_cancelled_state<H, S>(
    ctx: &TurnContext,
    event_store: &Arc<dyn EventStore>,
    state_store: &Arc<S>,
    hooks: &Arc<H>,
    authority: &Arc<dyn EventAuthority>,
) -> AgentRunState
where
    H: AgentHooks,
    S: StateStore,
{
    log::info!("Agent run cancelled before turn {}", ctx.turn);
    #[cfg(feature = "otel")]
    crate::observability::instrument::record_root_event(
        "agent.cancelled",
        vec![
            crate::observability::attrs::kv(
                crate::observability::attrs::SDK_CANCEL_REASON,
                "cancel_token",
            ),
            crate::observability::attrs::kv_i64(
                crate::observability::attrs::SDK_TURN_NUMBER,
                i64::try_from(ctx.turn).unwrap_or(0),
            ),
        ],
    );
    let event_turn = ctx.turn.saturating_add(1);
    if let Err(error) = emit_cancelled_event(ctx, event_store, hooks, authority, event_turn).await {
        return AgentRunState::Error(error);
    }
    persist_terminal_turn_state(ctx, state_store).await;
    cancelled_run_state(ctx)
}

pub(super) async fn run_loop_turns<Ctx, P, H, M, S>(
    RunLoopTurnsParams {
        ctx,
        tool_context,
        provider,
        tools,
        hooks,
        message_store,
        state_store,
        event_store,
        authority,
        config,
        compaction_config,
        compactor,
        execution_store,
        audit_sink,
        provenance,
        cancel_token,
        mut input_rx,
        turn_options,
        reminder_config,
        #[cfg(feature = "otel")]
        observability_store,
    }: RunLoopTurnsParams<'_, Ctx, P, H, M, S>,
) -> Option<AgentRunState>
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    loop {
        if cancel_token.is_cancelled() {
            return Some(
                between_turns_cancelled_state(ctx, event_store, state_store, hooks, authority)
                    .await,
            );
        }

        // Evaluate the budget BEFORE dispatching a (billable) LLM turn.
        // Sitting at the top of the loop makes the check cover every
        // dispatch edge with the same code: the first turn of a run on a
        // thread whose usage was rehydrated from state, the turn following
        // a completed resume, and every loop-back after a completed turn.
        if let Some((limit, cost)) = budget::status(
            config.usage_limits.as_ref(),
            ctx.cost_estimator.as_deref(),
            provenance,
            &ctx.total_usage,
            ctx.state.accumulated_cost_usd,
        ) {
            return Some(
                budget_exceeded_run_state(
                    ctx,
                    event_store,
                    state_store,
                    hooks,
                    authority,
                    limit,
                    cost,
                )
                .await,
            );
        }

        let current_turn = ctx.turn.saturating_add(1);
        let turn_tool_context = tool_context.clone().with_event_store(
            Arc::clone(event_store),
            ctx.thread_id.clone(),
            current_turn,
            Arc::clone(authority),
        );
        let result = execute_turn(ExecuteTurnParameters {
            event_store,
            authority,
            ctx,
            tool_context: &turn_tool_context,
            provider,
            tools,
            hooks,
            message_store,
            state_store,
            config,
            compaction_config,
            compactor,
            execution_store,
            audit_sink,
            provenance,
            turn_options,
            reminder_config,
            cancel_token,
            #[cfg(feature = "otel")]
            observability_store,
        })
        .await;

        match handle_run_loop_turn_result(super::types::RunLoopTurnResultParams {
            result,
            ctx,
            input_rx: input_rx.as_deref_mut(),
            message_store,
            provider,
            tools,
            config,
            state_store,
            event_store,
            hooks,
            authority,
            cancel_token,
            current_turn,
            provenance,
            usage_limits: config.usage_limits.as_ref(),
        })
        .await
        {
            // The turn completed and the run would continue; the budget
            // check at the top of the loop stops the run before another
            // (potentially costly) turn is dispatched. A persistent park
            // that just ingested a fresh injected message hands its
            // ingestion-time `pre_llm_request` decision to the next turn.
            RunLoopTurnAction::Continue {
                first_request_decision,
            } => {
                if let Some(decision) = first_request_decision {
                    ctx.pending_first_request = Some(decision);
                }
            }
            RunLoopTurnAction::FinishRun => return None,
            RunLoopTurnAction::Return(state) => return Some(state),
        }
    }
}

pub(super) async fn handle_single_turn_resume<Ctx, H, M, S>(
    SingleTurnResumeParams {
        resume_data,
        turn,
        total_usage,
        state,
        thread_id,
        tool_context,
        tools,
        hooks,
        event_store,
        authority,
        message_store,
        state_store,
        execution_store,
        audit_sink,
        provenance,
        turn_options,
        start_time,
        usage_limits,
        cost_estimator,
    }: SingleTurnResumeParams<Ctx, H, M, S>,
) -> TurnOutcome
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    // Scope the tool context to this turn's event stream. Done here rather
    // than at the call site so the wrapping lives next to its use (and the
    // caller stays under the clippy line ceiling).
    let tool_context = tool_context.with_event_store(
        Arc::clone(&event_store),
        thread_id.clone(),
        turn,
        Arc::clone(&authority),
    );
    let resume_result = process_resume(ResumeProcessingParameters {
        resume_data,
        turn,
        total_usage: &total_usage,
        state: &state,
        thread_id: &thread_id,
        tool_context: &tool_context,
        tools: &tools,
        hooks: &hooks,
        event_store: &event_store,
        authority: &authority,
        message_store: &message_store,
        execution_store: execution_store.as_ref(),
        audit_sink: &audit_sink,
        provenance: &provenance,
    })
    .await;

    match resume_result {
        Ok(ResumeProcessingResult::Completed {
            turn_usage,
            metrics,
        }) => {
            resume_completed_outcome(ResumeCompletedParams {
                turn,
                turn_usage,
                metrics,
                state,
                total_usage,
                thread_id: &thread_id,
                state_store: &state_store,
                event_store: &event_store,
                hooks: &hooks,
                authority: &authority,
                provenance: &provenance,
                turn_options: &turn_options,
                start_time,
                usage_limits: usage_limits.as_ref(),
                cost_estimator: cost_estimator.as_ref(),
            })
            .await
        }
        Ok(ResumeProcessingResult::AwaitingConfirmation {
            tool_call_id,
            tool_name,
            display_name,
            input,
            description,
            continuation,
        }) => {
            let turn_usage = continuation.turn_usage.clone();
            // The nested continuation carries the same pre-pause LLM
            // metadata that the resume read from the incoming
            // continuation, so the summary stays consistent across
            // every `AwaitingConfirmation` hop within this turn.
            let summary = build_turn_summary_from_parts(TurnSummaryParts {
                thread_id: &thread_id,
                turn,
                turn_usage,
                total_usage: &total_usage,
                provenance: &provenance,
                response_id: continuation.response_id.as_deref(),
                stop_reason: continuation.stop_reason,
                tool_call_count: continuation.pending_tool_calls.len(),
                start_time,
                turn_options: &turn_options,
            });
            TurnOutcome::AwaitingConfirmation {
                tool_call_id,
                tool_name,
                display_name,
                input,
                description,
                continuation: Box::new(ContinuationEnvelope::wrap(*continuation)),
                summary,
            }
        }
        Err(error) => {
            if let Err(store_error) = send_event(
                &event_store,
                &thread_id,
                turn,
                &hooks,
                &authority,
                AgentEvent::error(&error.message, error.recoverable),
            )
            .await
            {
                return TurnOutcome::Error(store_error);
            }
            TurnOutcome::Error(error)
        }
    }
}

/// Inputs for [`resume_completed_outcome`].
struct ResumeCompletedParams<'a, H, S> {
    turn: usize,
    turn_usage: TokenUsage,
    metrics: super::types::ResumeSummaryMetrics,
    state: AgentState,
    total_usage: TokenUsage,
    thread_id: &'a ThreadId,
    state_store: &'a Arc<S>,
    event_store: &'a Arc<dyn EventStore>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    provenance: &'a AuditProvenance,
    turn_options: &'a TurnOptions,
    start_time: Instant,
    usage_limits: Option<&'a UsageLimits>,
    cost_estimator: Option<&'a Arc<dyn CostEstimator>>,
}

/// Build the outcome for a single-turn resume whose pending tool batch
/// completed: checkpoint the state, then either continue or — when the
/// paused turn already crossed a usage budget — terminate.
async fn resume_completed_outcome<H, S>(
    ResumeCompletedParams {
        turn,
        turn_usage,
        metrics,
        state,
        total_usage,
        thread_id,
        state_store,
        event_store,
        hooks,
        authority,
        provenance,
        turn_options,
        start_time,
        usage_limits,
        cost_estimator,
    }: ResumeCompletedParams<'_, H, S>,
) -> TurnOutcome
where
    H: AgentHooks,
    S: StateStore,
{
    let mut updated_state = state;
    updated_state.turn_count = turn;
    let accumulated_cost_usd = updated_state.accumulated_cost_usd;
    if let Err(error) = state_store.save(&updated_state).await {
        warn!("Failed to save state checkpoint: {error}");
    }
    // Build the summary from real data threaded through
    // `process_resume` — the metrics describe the pre-pause
    // LLM call that produced this turn's tool calls, so the
    // resume-side summary matches the pre-pause summary for
    // the same turn.
    let summary = build_turn_summary_from_parts(TurnSummaryParts {
        thread_id,
        turn,
        turn_usage: turn_usage.clone(),
        total_usage: &total_usage,
        provenance,
        response_id: metrics.response_id.as_deref(),
        stop_reason: metrics.stop_reason,
        tool_call_count: metrics.tool_call_count,
        start_time,
        turn_options,
    });
    // The paused turn may already have crossed a usage budget:
    // returning `NeedsMoreTurns` here would invite the caller to
    // dispatch (and pay for) another LLM turn, so consult the
    // limits and yield the terminal outcome instead. The event is
    // keyed under `turn`, which is still open — the resume-state
    // wrapper finishes it after this returns.
    if let Some((limit, estimated_cost_usd)) = budget::status(
        usage_limits,
        cost_estimator.map(Arc::as_ref),
        provenance,
        &total_usage,
        accumulated_cost_usd,
    ) {
        warn!("Run-level usage budget exceeded on resume (turn={turn}, limit={limit:?})");
        if let Err(error) = send_event(
            event_store,
            thread_id,
            turn,
            hooks,
            authority,
            AgentEvent::budget_exceeded(
                thread_id.clone(),
                turn,
                total_usage.clone(),
                start_time.elapsed(),
                estimated_cost_usd,
                limit,
            ),
        )
        .await
        {
            return TurnOutcome::Error(error);
        }
        return TurnOutcome::BudgetExceeded {
            total_turns: turns_to_u32(turn),
            total_usage,
            estimated_cost_usd,
            limit,
            summary,
        };
    }
    TurnOutcome::NeedsMoreTurns {
        turn,
        turn_usage,
        total_usage,
        summary,
    }
}

/// Recovers from orphaned `tool_use` messages by writing synthetic
/// `tool_result` blocks so the conversation can continue.
///
/// A `tool_use` is "orphaned" when its id is not answered by a
/// `tool_result` in the immediately following message — the condition the
/// Anthropic Messages API rejects. This happens when a turn is interrupted
/// after the assistant `tool_use` was persisted but before every result
/// landed: a crash between the LLM response and tool execution, or — more
/// commonly — the user answering one of several questions and cancelling
/// the rest.
///
/// Unlike a naive last-message check, [`crate::llm::balance_tool_results`]
/// also repairs the *partial* case (some results present, some missing) by
/// folding the synthetic results into the existing results message, so the
/// durable history is left fully balanced rather than re-balanced on every
/// subsequent request.
async fn recover_orphaned_tool_use<M>(
    thread_id: &ThreadId,
    message_store: &Arc<M>,
) -> Result<(), AgentError>
where
    M: MessageStore,
{
    let history = message_store
        .get_history(thread_id)
        .await
        .map_err(|e| AgentError::new(format!("Failed to get history for recovery: {e}"), false))?;

    if crate::llm::has_unbalanced_tool_use(&history) {
        warn!(
            "Detected orphaned tool_use blocks — synthesizing cancelled tool results for recovery"
        );
        let repair_message = crate::llm::orphaned_tool_result_message(
            &history,
            crate::llm::USER_CANCELLED_TOOL_RESULT,
        )
        .ok_or_else(|| {
            AgentError::new(
                "Orphan recovery found no synthetic tool results to append",
                false,
            )
        })?;
        let balanced =
            crate::llm::balance_tool_results(&history, crate::llm::USER_CANCELLED_TOOL_RESULT);
        message_store
            .append_repair(thread_id, repair_message, balanced, history.len())
            .await
            .map_err(|e| {
                AgentError::new(
                    format!("Failed to persist recovered tool results: {e}"),
                    false,
                )
            })?;
    }
    Ok(())
}

pub(super) async fn run_loop<Ctx, P, H, M, S>(
    params: RunLoopParameters<Ctx, P, H, M, S>,
) -> AgentRunState
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    #[cfg(feature = "otel")]
    let started = crate::observability::instrument::start_root_span(
        &crate::observability::instrument::StartRootSpanParams {
            provider: params.provider.as_ref(),
            tools: &params.tools,
            config: &params.config,
            thread_id: &params.thread_id,
            input: &params.input,
            run_mode: "loop",
            run_options: &params.run_options,
        },
    );
    #[cfg(feature = "otel")]
    let trace_state = crate::observability::instrument::build_root_trace_state(
        started.is_recording,
        &params.run_options,
    );
    #[cfg(feature = "otel")]
    let root_context = {
        let cx = crate::observability::instrument::build_root_context(
            started.span_context.clone(),
            &params.run_options,
        );
        let cx =
            crate::observability::instrument::attach_root_event_sink(&cx, started.sink.clone());
        match trace_state.clone() {
            Some(state) => state.attach_to(&cx),
            None => cx,
        }
    };

    #[cfg(feature = "otel")]
    let result = {
        use opentelemetry::trace::FutureExt;

        run_loop_inner(params).with_context(root_context).await
    };
    #[cfg(not(feature = "otel"))]
    let result = run_loop_inner(params).await;

    #[cfg(feature = "otel")]
    {
        use crate::observability::instrument::{
            end_root_span, flush_root_trace_state, run_state_outcome,
        };

        let (turns, total_usage) = match &result {
            AgentRunState::Done {
                total_turns,
                total_usage,
                ..
            }
            | AgentRunState::BudgetExceeded {
                total_turns,
                total_usage,
                ..
            }
            | AgentRunState::Refusal {
                total_turns,
                total_usage,
            } => (usize::try_from(*total_turns).unwrap_or(0), total_usage),
            _ => {
                static EMPTY: TokenUsage = TokenUsage {
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_input_tokens: 0,
                    cache_creation_input_tokens: 0,
                };
                (0, &EMPTY)
            }
        };
        if let Some(state) = trace_state {
            flush_root_trace_state(&started.sink, state.as_ref());
        }
        end_root_span(started.sink, turns, total_usage, run_state_outcome(&result));
    }

    result
}

/// Borrowed dependencies threaded into [`run_loop_resume_branch`].
struct RunLoopResumeDeps<'a, Ctx, H, M> {
    tool_context: &'a ToolContext<Ctx>,
    thread_id: &'a ThreadId,
    tools: &'a Arc<ToolRegistry<Ctx>>,
    hooks: &'a Arc<H>,
    event_store: &'a Arc<dyn EventStore>,
    authority: &'a Arc<dyn EventAuthority>,
    message_store: &'a Arc<M>,
    execution_store: Option<&'a Arc<dyn ToolExecutionStore>>,
    audit_sink: &'a Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: &'a AuditProvenance,
}

/// Run the looping-mode resume branch: build the resume-scoped tool context
/// and execute the pending tool confirmation. Returns `Some(state)` when the
/// run terminated during resume. Extracted from [`run_loop_inner`] to keep it
/// under the clippy line ceiling.
async fn run_loop_resume_branch<Ctx, H, M>(
    resume_data: ResumeData,
    turn: usize,
    total_usage: &TokenUsage,
    state: &AgentState,
    deps: RunLoopResumeDeps<'_, Ctx, H, M>,
) -> Option<AgentRunState>
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
{
    let resume_tool_context = deps.tool_context.clone().with_event_store(
        Arc::clone(deps.event_store),
        deps.thread_id.clone(),
        turn,
        Arc::clone(deps.authority),
    );
    handle_run_loop_resume_state(ResumeProcessingParameters {
        resume_data,
        turn,
        total_usage,
        state,
        thread_id: deps.thread_id,
        tool_context: &resume_tool_context,
        tools: deps.tools,
        hooks: deps.hooks,
        event_store: deps.event_store,
        authority: deps.authority,
        message_store: deps.message_store,
        execution_store: deps.execution_store,
        audit_sink: deps.audit_sink,
        provenance: deps.provenance,
    })
    .await
}

/// Run the looping-mode resume branch when the initialization carried
/// resume data; `None` when there is nothing to resume or the resume
/// completed and the run continues.
async fn maybe_run_resume_branch<Ctx, H, M>(
    init: &mut InitializedState,
    deps: RunLoopResumeDeps<'_, Ctx, H, M>,
) -> Option<AgentRunState>
where
    Ctx: Send + Sync + Clone + 'static,
    H: AgentHooks,
    M: MessageStore,
{
    let resume_data = init.resume_data.take()?;
    run_loop_resume_branch(resume_data, init.turn, &init.total_usage, &init.state, deps).await
}

async fn run_loop_inner<Ctx, P, H, M, S>(
    RunLoopParameters {
        event_store,
        authority,
        thread_id,
        input,
        tool_context,
        provider,
        tools,
        hooks,
        message_store,
        state_store,
        config,
        cost_estimator,
        compaction_config,
        compactor,
        execution_store,
        audit_sink,
        cancel_token,
        mut input_rx,
        reminder_config,
        #[cfg(feature = "otel")]
            run_options: _,
        #[cfg(feature = "otel")]
        observability_store,
    }: RunLoopParameters<Ctx, P, H, M, S>,
) -> AgentRunState
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    let tool_context =
        apply_tool_boundary_controls(tool_context, &cancel_token, config.tool_timeout_ms);
    let provenance =
        agent_sdk_foundation::audit::AuditProvenance::new(provider.provider(), provider.model());
    let start_time = Instant::now();
    #[cfg(feature = "otel")]
    let input_kind = crate::observability::attrs::input_kind_str(&input);

    // Cancellation outranks the entry guards: report Cancelled, not
    // BudgetExceeded or a guardrail error, and evaluate no hooks.
    if cancel_token.is_cancelled() {
        return precheck_run_loop_cancelled(&event_store, &thread_id, &hooks, &authority).await;
    }

    let mut init = match init_run_loop_with_entry_guard(GuardedInitParams {
        input,
        thread_id: &thread_id,
        message_store: &message_store,
        state_store: &state_store,
        execution_store: execution_store.as_ref(),
        audit_sink: &audit_sink,
        event_store: &event_store,
        hooks: &hooks,
        authority: &authority,
        provenance: &provenance,
        provider: &provider,
        tools: &tools,
        config: &config,
        cost_estimator: cost_estimator.as_ref(),
        start_time,
        #[cfg(feature = "otel")]
        input_kind,
    })
    .await
    {
        Ok(init_state) => init_state,
        Err(state) => return state,
    };

    if let Some(outcome) = maybe_run_resume_branch(
        &mut init,
        RunLoopResumeDeps {
            tool_context: &tool_context,
            thread_id: &thread_id,
            tools: &tools,
            hooks: &hooks,
            event_store: &event_store,
            authority: &authority,
            message_store: &message_store,
            execution_store: execution_store.as_ref(),
            audit_sink: &audit_sink,
            provenance: &provenance,
        },
    )
    .await
    {
        return outcome;
    }

    let mut ctx = first_turn_context(
        init,
        &thread_id,
        start_time,
        cost_estimator,
        #[cfg(feature = "otel")]
        input_kind,
    );

    let default_turn_options = TurnOptions::default();

    if let Some(outcome) = run_loop_turns(RunLoopTurnsParams {
        ctx: &mut ctx,
        tool_context: &tool_context,
        provider: &provider,
        tools: &tools,
        hooks: &hooks,
        message_store: &message_store,
        state_store: &state_store,
        event_store: &event_store,
        authority: &authority,
        config: &config,
        compaction_config: compaction_config.as_ref(),
        compactor: compactor.as_ref(),
        execution_store: execution_store.as_ref(),
        audit_sink: &audit_sink,
        provenance: &provenance,
        cancel_token: &cancel_token,
        input_rx: input_rx.as_mut(),
        turn_options: &default_turn_options,
        reminder_config: reminder_config.as_ref(),
        #[cfg(feature = "otel")]
        observability_store: observability_store.as_ref(),
    })
    .await
    {
        return outcome;
    }

    finish_run_loop_success(
        ctx,
        &state_store,
        &event_store,
        &hooks,
        &authority,
        &provenance,
    )
    .await
}

/// Run a single turn of the agent loop.
///
/// This is similar to `run_loop` but only executes one turn and returns.
/// The caller is responsible for continuing execution by calling again with
/// `AgentInput::Continue`.
pub(super) async fn run_single_turn<Ctx, P, H, M, S>(
    params: TurnParameters<Ctx, P, H, M, S>,
) -> TurnOutcome
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    #[cfg(feature = "otel")]
    let started = crate::observability::instrument::start_root_span(
        &crate::observability::instrument::StartRootSpanParams {
            provider: params.provider.as_ref(),
            tools: &params.tools,
            config: &params.config,
            thread_id: &params.thread_id,
            input: &params.input,
            run_mode: "single_turn",
            run_options: &params.run_options,
        },
    );
    #[cfg(feature = "otel")]
    let trace_state = crate::observability::instrument::build_root_trace_state(
        started.is_recording,
        &params.run_options,
    );
    #[cfg(feature = "otel")]
    let root_context = {
        let cx = crate::observability::instrument::build_root_context(
            started.span_context.clone(),
            &params.run_options,
        );
        let cx =
            crate::observability::instrument::attach_root_event_sink(&cx, started.sink.clone());
        match trace_state.clone() {
            Some(state) => state.attach_to(&cx),
            None => cx,
        }
    };

    #[cfg(feature = "otel")]
    let outcome = {
        use opentelemetry::trace::FutureExt;

        run_single_turn_inner(params)
            .with_context(root_context)
            .await
    };
    #[cfg(not(feature = "otel"))]
    let outcome = run_single_turn_inner(params).await;

    #[cfg(feature = "otel")]
    {
        use crate::observability::instrument::{
            end_root_span, flush_root_trace_state, turn_outcome_str,
        };

        let (turns, total_usage) = match &outcome {
            TurnOutcome::Done {
                total_turns,
                total_usage,
                ..
            }
            | TurnOutcome::Refusal {
                total_turns,
                total_usage,
                ..
            }
            | TurnOutcome::Cancelled {
                total_turns,
                total_usage,
                ..
            }
            | TurnOutcome::BudgetExceeded {
                total_turns,
                total_usage,
                ..
            } => (usize::try_from(*total_turns).unwrap_or(0), total_usage),
            TurnOutcome::NeedsMoreTurns {
                turn, total_usage, ..
            } => (*turn, total_usage),
            _ => {
                static EMPTY: TokenUsage = TokenUsage {
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_input_tokens: 0,
                    cache_creation_input_tokens: 0,
                };
                (0, &EMPTY)
            }
        };
        if let Some(state) = trace_state {
            flush_root_trace_state(&started.sink, state.as_ref());
        }
        end_root_span(started.sink, turns, total_usage, turn_outcome_str(&outcome));
    }

    outcome
}

async fn run_single_turn_inner<Ctx, P, H, M, S>(
    TurnParameters {
        event_store,
        authority,
        thread_id,
        input,
        tool_context,
        provider,
        tools,
        hooks,
        message_store,
        state_store,
        config,
        cost_estimator,
        compaction_config,
        compactor,
        execution_store,
        audit_sink,
        cancel_token,
        turn_options,
        reminder_config,
        #[cfg(feature = "otel")]
            run_options: _,
        #[cfg(feature = "otel")]
        observability_store,
    }: TurnParameters<Ctx, P, H, M, S>,
) -> TurnOutcome
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    // Build provenance early so we can include it in the summary even
    // when the turn is cancelled before the first LLM call.
    let provenance =
        agent_sdk_foundation::audit::AuditProvenance::new(provider.provider(), provider.model());

    // Check for cancellation before starting any work.
    if cancel_token.is_cancelled() {
        return precheck_single_turn_cancelled(
            &event_store,
            &thread_id,
            &hooks,
            &authority,
            &provenance,
            &turn_options,
        )
        .await;
    }

    let tool_context =
        apply_tool_boundary_controls(tool_context, &cancel_token, config.tool_timeout_ms);
    let start_time = Instant::now();
    #[cfg(feature = "otel")]
    let input_kind = crate::observability::attrs::input_kind_str(&input);

    let mut init = match init_single_turn_with_entry_guard(
        GuardedInitParams {
            input,
            thread_id: &thread_id,
            message_store: &message_store,
            state_store: &state_store,
            execution_store: execution_store.as_ref(),
            audit_sink: &audit_sink,
            event_store: &event_store,
            hooks: &hooks,
            authority: &authority,
            provenance: &provenance,
            provider: &provider,
            tools: &tools,
            config: &config,
            cost_estimator: cost_estimator.as_ref(),
            start_time,
            #[cfg(feature = "otel")]
            input_kind,
        },
        &turn_options,
    )
    .await
    {
        Ok(init_state) => init_state,
        Err(outcome) => return outcome,
    };

    let resume_data = init.resume_data.take();
    let params = SingleTurnExecuteParams {
        event_store,
        authority,
        thread_id,
        tool_context,
        provider,
        tools,
        hooks,
        message_store,
        state_store,
        config,
        cost_estimator,
        compaction_config,
        compactor,
        execution_store,
        audit_sink,
        provenance,
        turn_options,
        reminder_config,
        cancel_token,
        turn: init.turn,
        total_usage: init.total_usage,
        state: init.state,
        first_request_decision: init.first_request_decision,
        start_time,
        #[cfg(feature = "otel")]
        input_kind,
        #[cfg(feature = "otel")]
        observability_store,
    };

    match resume_data {
        Some(resume_data) => handle_single_turn_resume_state(params.into_resume(resume_data)).await,
        None => run_single_turn_execute(params).await,
    }
}

/// Parameters for the non-resume single-turn execution path.
///
/// Split out of `run_single_turn_inner` so the top-level function stays
/// under the clippy too-many-lines threshold. A resume input reshapes these
/// same values into [`SingleTurnResumeParams`] via
/// [`SingleTurnExecuteParams::into_resume`] and branches to
/// `handle_single_turn_resume_state` instead.
struct SingleTurnExecuteParams<Ctx, P, H, M, S> {
    event_store: Arc<dyn EventStore>,
    authority: Arc<dyn EventAuthority>,
    thread_id: ThreadId,
    tool_context: crate::tools::ToolContext<Ctx>,
    provider: Arc<P>,
    tools: Arc<crate::tools::ToolRegistry<Ctx>>,
    hooks: Arc<H>,
    message_store: Arc<M>,
    state_store: Arc<S>,
    config: AgentConfig,
    cost_estimator: Option<Arc<dyn CostEstimator>>,
    compaction_config: Option<CompactionConfig>,
    compactor: Option<Arc<dyn ContextCompactor>>,
    execution_store: Option<Arc<dyn ToolExecutionStore>>,
    audit_sink: Arc<dyn crate::hooks::ToolAuditSink>,
    provenance: agent_sdk_foundation::audit::AuditProvenance,
    turn_options: TurnOptions,
    reminder_config: Option<crate::reminders::ReminderConfig>,
    cancel_token: CancellationToken,
    turn: usize,
    total_usage: TokenUsage,
    state: AgentState,
    /// Ingestion-time `pre_llm_request` decision for this (first) call.
    first_request_decision: Option<PreEvaluatedRequest>,
    start_time: Instant,
    #[cfg(feature = "otel")]
    input_kind: &'static str,
    #[cfg(feature = "otel")]
    observability_store: Option<Arc<dyn crate::observability::ObservabilityStore>>,
}

impl<Ctx, P, H, M, S> SingleTurnExecuteParams<Ctx, P, H, M, S> {
    /// Reshape the turn's inputs for the resume path, which answers an
    /// already-open turn instead of dispatching a fresh LLM call: the
    /// provider, compaction, reminder, and cancellation inputs a new call
    /// would need are dropped, and the rest carries over unchanged.
    fn into_resume(self, resume_data: ResumeData) -> SingleTurnResumeParams<Ctx, H, M, S> {
        SingleTurnResumeParams {
            resume_data,
            turn: self.turn,
            total_usage: self.total_usage,
            state: self.state,
            thread_id: self.thread_id,
            tool_context: self.tool_context,
            tools: self.tools,
            hooks: self.hooks,
            event_store: self.event_store,
            authority: self.authority,
            message_store: self.message_store,
            state_store: self.state_store,
            execution_store: self.execution_store,
            audit_sink: self.audit_sink,
            provenance: self.provenance,
            turn_options: self.turn_options,
            start_time: self.start_time,
            usage_limits: self.config.usage_limits,
            cost_estimator: self.cost_estimator,
        }
    }
}

async fn run_single_turn_execute<Ctx, P, H, M, S>(
    SingleTurnExecuteParams {
        event_store,
        authority,
        thread_id,
        tool_context,
        provider,
        tools,
        hooks,
        message_store,
        state_store,
        config,
        cost_estimator,
        compaction_config,
        compactor,
        execution_store,
        audit_sink,
        provenance,
        turn_options,
        reminder_config,
        cancel_token,
        turn,
        total_usage,
        state,
        first_request_decision,
        start_time,
        #[cfg(feature = "otel")]
        input_kind,
        #[cfg(feature = "otel")]
        observability_store,
    }: SingleTurnExecuteParams<Ctx, P, H, M, S>,
) -> TurnOutcome
where
    Ctx: Send + Sync + Clone + 'static,
    P: LlmProvider,
    H: AgentHooks,
    M: MessageStore,
    S: StateStore,
{
    let mut ctx = build_turn_context(
        &thread_id,
        turn,
        total_usage,
        state,
        start_time,
        cost_estimator,
        #[cfg(feature = "otel")]
        input_kind,
    );
    // Fresh-input turns already evaluated `pre_llm_request` at ingestion;
    // hand the decision to this call so the hook fires exactly once.
    ctx.pending_first_request = first_request_decision;

    let current_turn = ctx.turn.saturating_add(1);

    // An over-budget thread must not pay for another LLM round-trip: check
    // the cumulative usage rehydrated from state BEFORE dispatching the
    // turn, so a fresh `run_turn` (or a `SubmitToolResults` follow-up) on a
    // thread that already crossed a limit terminates without an LLM call.
    if let Some((limit, estimated_cost_usd)) = budget::status(
        config.usage_limits.as_ref(),
        ctx.cost_estimator.as_deref(),
        &provenance,
        &ctx.total_usage,
        ctx.state.accumulated_cost_usd,
    ) {
        return budget_exceeded_before_single_turn(BudgetBeforeSingleTurnParams {
            ctx: &ctx,
            event_store: &event_store,
            state_store: &state_store,
            hooks: &hooks,
            authority: &authority,
            event_turn: current_turn,
            provenance: &provenance,
            turn_options: &turn_options,
            limit,
            estimated_cost_usd,
        })
        .await;
    }

    let turn_tool_context = tool_context.clone().with_event_store(
        Arc::clone(&event_store),
        thread_id.clone(),
        current_turn,
        Arc::clone(&authority),
    );
    let result = execute_turn(ExecuteTurnParameters {
        event_store: &event_store,
        authority: &authority,
        ctx: &mut ctx,
        tool_context: &turn_tool_context,
        provider: &provider,
        tools: &tools,
        hooks: &hooks,
        message_store: &message_store,
        state_store: &state_store,
        config: &config,
        compaction_config: compaction_config.as_ref(),
        compactor: compactor.as_ref(),
        execution_store: execution_store.as_ref(),
        audit_sink: &audit_sink,
        provenance: &provenance,
        turn_options: &turn_options,
        reminder_config: reminder_config.as_ref(),
        cancel_token: &cancel_token,
        #[cfg(feature = "otel")]
        observability_store: observability_store.as_ref(),
    })
    .await;

    let ConvertedTurn {
        outcome,
        may_finish_turn,
    } = convert_turn_result(ConvertTurnResultParams {
        result,
        ctx,
        event_store: &event_store,
        hooks: &hooks,
        authority: &authority,
        thread_id: thread_id.clone(),
        current_turn,
        state_store: &state_store,
        provenance: &provenance,
        turn_options: &turn_options,
        usage_limits: config.usage_limits.as_ref(),
    })
    .await;

    if may_finish_turn
        && !turn_outcome_keeps_turn_open(&outcome)
        && let Err(store_error) = finish_turn_or_error(&event_store, &thread_id, current_turn).await
    {
        return TurnOutcome::Error(store_error);
    }

    outcome
}

/// Inputs for [`budget_exceeded_before_single_turn`].
struct BudgetBeforeSingleTurnParams<'a, H, S> {
    ctx: &'a TurnContext,
    event_store: &'a Arc<dyn EventStore>,
    state_store: &'a Arc<S>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    /// The never-started turn the terminal event is keyed under.
    event_turn: usize,
    provenance: &'a AuditProvenance,
    turn_options: &'a TurnOptions,
    limit: BudgetLimitKind,
    estimated_cost_usd: Option<f64>,
}

/// Terminate a single-turn dispatch whose thread is already over budget,
/// without paying for an LLM call.
///
/// The terminal [`AgentEvent::BudgetExceeded`] is keyed under `event_turn`
/// (the turn that would have run — never started, so the append is
/// accepted); the synthetic turn stays unfinished and `turn_count`
/// untouched (see the synthetic terminal markers note), so a later
/// `run_turn` re-enters it without bricking or consuming an executed turn.
/// A failed terminal-event append is surfaced as [`TurnOutcome::Error`],
/// matching how the `Done` path treats terminal persistence failures.
async fn budget_exceeded_before_single_turn<H, S>(
    BudgetBeforeSingleTurnParams {
        ctx,
        event_store,
        state_store,
        hooks,
        authority,
        event_turn,
        provenance,
        turn_options,
        limit,
        estimated_cost_usd,
    }: BudgetBeforeSingleTurnParams<'_, H, S>,
) -> TurnOutcome
where
    H: AgentHooks,
    S: StateStore,
{
    warn!(
        "Run-level usage budget exceeded before turn dispatch (turn={}, limit={limit:?})",
        ctx.turn
    );
    if let Err(error) = send_event(
        event_store,
        &ctx.thread_id,
        event_turn,
        hooks,
        authority,
        AgentEvent::budget_exceeded(
            ctx.thread_id.clone(),
            ctx.turn,
            ctx.total_usage.clone(),
            ctx.start_time.elapsed(),
            estimated_cost_usd,
            limit,
        ),
    )
    .await
    {
        return TurnOutcome::Error(error);
    }
    persist_terminal_turn_state(ctx, state_store).await;
    // No LLM call happened, so the summary carries zero turn usage.
    let summary = build_turn_summary(ctx, provenance, turn_options, TokenUsage::default());
    TurnOutcome::BudgetExceeded {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        estimated_cost_usd,
        limit,
        summary,
    }
}

/// A converted single-turn outcome plus whether the caller may run the
/// tail `finish_turn` barrier.
///
/// `may_finish_turn` is `false` when a terminal arm's state save failed:
/// finishing the turn then would leave the stored `turn_count` pointing at
/// a finished turn — the rerun brick — whereas leaving it unfinished fails
/// benign (appends to unfinished turns are allowed).
pub(super) struct ConvertedTurn {
    outcome: TurnOutcome,
    may_finish_turn: bool,
}

impl ConvertedTurn {
    /// Outcome whose turn may be finished normally by the caller's tail.
    const fn finish(outcome: TurnOutcome) -> Self {
        Self {
            outcome,
            may_finish_turn: true,
        }
    }

    /// Outcome from a gated terminal arm: finish only when `saved`.
    fn gated(outcome: TurnOutcome, saved: bool, outcome_label: &str) -> Self {
        if !saved {
            warn!(
                "Leaving the turn unfinished after {outcome_label}: the state save failed, \
                 and finishing would leave the stored turn counter pointing at a finished \
                 turn (rerun brick)"
            );
        }
        Self {
            outcome,
            may_finish_turn: saved,
        }
    }
}

/// Inputs for [`convert_cancelled_turn`].
struct ConvertCancelledParams<'a, H, S> {
    ctx: &'a TurnContext,
    event_store: &'a Arc<dyn EventStore>,
    state_store: &'a Arc<S>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    provenance: &'a AuditProvenance,
    turn_options: &'a TurnOptions,
    turn_usage: TokenUsage,
}

/// Build the single-turn `Cancelled` outcome: emit the terminal
/// `Cancelled` event under the still-open turn (`ctx.turn`, started by
/// `begin_turn` and never finished in single-turn mode), persist the
/// advanced turn counter (the caller finishes the turn right after, so a
/// stale `turn_count` would brick the thread on the next `run_turn`), then
/// return the cancelled `TurnOutcome`.
async fn convert_cancelled_turn<H, S>(
    ConvertCancelledParams {
        ctx,
        event_store,
        state_store,
        hooks,
        authority,
        provenance,
        turn_options,
        turn_usage,
    }: ConvertCancelledParams<'_, H, S>,
) -> ConvertedTurn
where
    H: AgentHooks,
    S: StateStore,
{
    if let Err(error) = emit_cancelled_event(ctx, event_store, hooks, authority, ctx.turn).await {
        return ConvertedTurn::finish(TurnOutcome::Error(error));
    }
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage);
    ConvertedTurn::gated(
        TurnOutcome::Cancelled {
            total_turns: turns_to_u32(ctx.turn),
            total_usage: ctx.total_usage.clone(),
            summary,
        },
        saved,
        "mid-turn cancel",
    )
}

struct ConvertDoneParams<'a, H, S> {
    ctx: &'a TurnContext,
    state_store: &'a Arc<S>,
    event_store: &'a Arc<dyn EventStore>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    thread_id: &'a ThreadId,
    current_turn: usize,
    provenance: &'a AuditProvenance,
    turn_options: &'a TurnOptions,
    /// The turn's own usage; the summary's `turn_usage` must be this, not
    /// the cumulative `ctx.total_usage`.
    turn_usage: TokenUsage,
}

/// Build the `Done` outcome: persist final state and emit the terminal
/// `Done` event. Extracted from `convert_turn_result` to keep it under the
/// clippy line ceiling.
async fn convert_done_turn<H, S>(params: ConvertDoneParams<'_, H, S>) -> TurnOutcome
where
    H: AgentHooks,
    S: StateStore,
{
    let ConvertDoneParams {
        ctx,
        state_store,
        event_store,
        hooks,
        authority,
        thread_id,
        current_turn,
        provenance,
        turn_options,
        turn_usage,
    } = params;
    if let Err(e) = state_store.save(&ctx.state).await {
        warn!("Failed to save final state: {e}");
    }
    let duration = ctx.start_time.elapsed();
    let estimated_cost_usd = budget::run_cost_usd(
        ctx.state.accumulated_cost_usd,
        ctx.cost_estimator.as_deref(),
        provenance,
        &ctx.total_usage,
    );
    if let Err(error) = send_event(
        event_store,
        thread_id,
        current_turn,
        hooks,
        authority,
        AgentEvent::done_with_cost(
            thread_id.clone(),
            ctx.turn,
            ctx.total_usage.clone(),
            duration,
            estimated_cost_usd,
        ),
    )
    .await
    {
        return TurnOutcome::Error(error);
    }
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage);
    TurnOutcome::Done {
        total_turns: turns_to_u32(ctx.turn),
        total_usage: ctx.total_usage.clone(),
        summary,
    }
}

struct ConvertContinueParams<'a, H, S> {
    ctx: TurnContext,
    turn_usage: TokenUsage,
    state_store: &'a Arc<S>,
    event_store: &'a Arc<dyn EventStore>,
    hooks: &'a Arc<H>,
    authority: &'a Arc<dyn EventAuthority>,
    thread_id: ThreadId,
    current_turn: usize,
    provenance: &'a AuditProvenance,
    turn_options: &'a TurnOptions,
    usage_limits: Option<&'a UsageLimits>,
}

/// Build the single-turn outcome for an [`InternalTurnResult::Continue`].
///
/// The turn produced tool results and would continue; if the cumulative
/// usage has crossed a configured budget, yield [`TurnOutcome::BudgetExceeded`]
/// (emitting the terminal event) instead of [`TurnOutcome::NeedsMoreTurns`]
/// so the caller does not dispatch another turn. Extracted from
/// [`convert_turn_result`] to keep it under the clippy line ceiling.
async fn convert_continue_turn<H: AgentHooks, S: StateStore>(
    ConvertContinueParams {
        ctx,
        turn_usage,
        state_store,
        event_store,
        hooks,
        authority,
        thread_id,
        current_turn,
        provenance,
        turn_options,
        usage_limits,
    }: ConvertContinueParams<'_, H, S>,
) -> ConvertedTurn {
    let saved = match state_store.save(&ctx.state).await {
        Ok(()) => true,
        Err(e) => {
            warn!("Failed to save state checkpoint: {e}");
            false
        }
    };
    if let Some((limit, estimated_cost_usd)) = budget::status(
        usage_limits,
        ctx.cost_estimator.as_deref(),
        provenance,
        &ctx.total_usage,
        ctx.state.accumulated_cost_usd,
    ) {
        let summary = build_turn_summary(&ctx, provenance, turn_options, turn_usage);
        // A failed terminal-event append must surface as an error (matching
        // the run-loop path, which returns `AgentRunState::Error`): silently
        // returning `BudgetExceeded` would leave a follow stream with no
        // persisted closing `done` frame.
        if let Err(error) = send_event(
            event_store,
            &thread_id,
            current_turn,
            hooks,
            authority,
            AgentEvent::budget_exceeded(
                thread_id.clone(),
                ctx.turn,
                ctx.total_usage.clone(),
                ctx.start_time.elapsed(),
                estimated_cost_usd,
                limit,
            ),
        )
        .await
        {
            // Even the error return must respect the state-save gate: with
            // a failed save AND a failed terminal append, finishing the
            // turn would still leave the stale durable turn_count pointing
            // at a finished turn (rerun brick).
            return ConvertedTurn::gated(
                TurnOutcome::Error(error),
                saved,
                "single-turn budget stop (terminal append failed)",
            );
        }
        // The checkpoint above IS this terminal's state save: when it
        // failed, finishing the turn would leave the durable turn_count
        // pointing at a finished turn (rerun brick) — gate like every
        // other real-turn terminal arm.
        return ConvertedTurn::gated(
            TurnOutcome::BudgetExceeded {
                total_turns: turns_to_u32(ctx.turn),
                total_usage: ctx.total_usage,
                estimated_cost_usd,
                limit,
                summary,
            },
            saved,
            "single-turn budget stop",
        );
    }
    let summary = build_turn_summary(&ctx, provenance, turn_options, turn_usage.clone());
    // Same finish-only-on-saved contract as the terminal arms: a
    // NeedsMoreTurns whose checkpoint failed must leave the turn
    // unfinished, or the next `run_turn` (whose counter rehydrates from the
    // stale store) re-enters a finished turn and bricks.
    ConvertedTurn::gated(
        TurnOutcome::NeedsMoreTurns {
            turn: ctx.turn,
            turn_usage,
            total_usage: ctx.total_usage,
            summary,
        },
        saved,
        "turn checkpoint failure",
    )
}

/// Single-turn conversion of a mid-turn budget stop (see the looping
/// handler's [`mid_turn_budget_run_state`]). The caller finishes this turn
/// right after; persist the advanced counter first. The summary carries
/// the stopping turn's own usage: the overflow turn's usage on the
/// overflow-recovery path, zero for compaction-only stops.
async fn convert_mid_turn_budget<S>(
    ctx: &TurnContext,
    state_store: &Arc<S>,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
    limit: BudgetLimitKind,
    estimated_cost_usd: Option<f64>,
    turn_usage: TokenUsage,
) -> ConvertedTurn
where
    S: StateStore,
{
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage);
    ConvertedTurn::gated(
        TurnOutcome::BudgetExceeded {
            total_turns: turns_to_u32(ctx.turn),
            total_usage: ctx.total_usage.clone(),
            estimated_cost_usd,
            limit,
            summary,
        },
        saved,
        "mid-turn budget stop",
    )
}

/// Single-turn conversion of a refusal: the caller finishes this turn right
/// after, so persist the advanced turn counter first or the next `run_turn`
/// re-enters the finished turn and bricks the thread.
async fn convert_refusal_turn<S>(
    ctx: &TurnContext,
    state_store: &Arc<S>,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
    turn_usage: TokenUsage,
) -> ConvertedTurn
where
    S: StateStore,
{
    let saved = persist_terminal_turn_state(ctx, state_store).await;
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage);
    ConvertedTurn::gated(
        TurnOutcome::Refusal {
            total_turns: turns_to_u32(ctx.turn),
            total_usage: ctx.total_usage.clone(),
            summary,
        },
        saved,
        "refusal",
    )
}

/// Single-turn conversion of an external-runtime tool handoff.
fn convert_pending_tool_calls(
    ctx: &TurnContext,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
    turn_usage: TokenUsage,
    pending_tool_calls: Vec<crate::types::PendingToolCallInfo>,
    continuation: Box<AgentContinuation>,
) -> TurnOutcome {
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage.clone());
    TurnOutcome::PendingToolCalls {
        turn: ctx.turn,
        turn_usage,
        total_usage: ctx.total_usage.clone(),
        tool_calls: pending_tool_calls,
        continuation: Box::new(ContinuationEnvelope::wrap(*continuation)),
        summary,
    }
}

/// Single-turn conversion of a confirmation pause. Takes the whole
/// [`InternalTurnResult`] (must be the `AwaitingConfirmation` variant) so
/// the caller's match stays within the line ceiling without a
/// one-shot params struct; any other variant is a caller bug.
fn convert_awaiting_confirmation(
    ctx: &TurnContext,
    provenance: &AuditProvenance,
    turn_options: &TurnOptions,
    result: InternalTurnResult,
) -> ConvertedTurn {
    let InternalTurnResult::AwaitingConfirmation {
        tool_call_id,
        tool_name,
        display_name,
        input,
        description,
        continuation,
    } = result
    else {
        return ConvertedTurn::finish(TurnOutcome::Error(AgentError::new(
            "convert_awaiting_confirmation called with a non-confirmation result".to_string(),
            false,
        )));
    };
    let turn_usage = continuation.turn_usage.clone();
    let summary = build_turn_summary(ctx, provenance, turn_options, turn_usage);
    ConvertedTurn::finish(TurnOutcome::AwaitingConfirmation {
        tool_call_id,
        tool_name,
        display_name,
        input,
        description,
        continuation: Box::new(ContinuationEnvelope::wrap(*continuation)),
        summary,
    })
}

pub(super) async fn convert_turn_result<H: AgentHooks, S: StateStore>(
    ConvertTurnResultParams {
        result,
        ctx,
        event_store,
        hooks,
        authority,
        thread_id,
        current_turn,
        state_store,
        provenance,
        turn_options,
        usage_limits,
    }: ConvertTurnResultParams<'_, H, S>,
) -> ConvertedTurn {
    match result {
        InternalTurnResult::Continue { turn_usage } => {
            convert_continue_turn(ConvertContinueParams {
                ctx,
                turn_usage,
                state_store,
                event_store,
                hooks,
                authority,
                thread_id,
                current_turn,
                provenance,
                turn_options,
                usage_limits,
            })
            .await
        }
        InternalTurnResult::Done { turn_usage } => ConvertedTurn::finish(
            convert_done_turn(ConvertDoneParams {
                ctx: &ctx,
                turn_usage,
                state_store,
                event_store,
                hooks,
                authority,
                thread_id: &thread_id,
                current_turn,
                provenance,
                turn_options,
            })
            .await,
        ),
        InternalTurnResult::BudgetExceeded {
            limit,
            estimated_cost_usd,
            turn_usage,
        } => {
            convert_mid_turn_budget(
                &ctx,
                state_store,
                provenance,
                turn_options,
                limit,
                estimated_cost_usd,
                turn_usage,
            )
            .await
        }
        InternalTurnResult::Refusal { turn_usage } => {
            convert_refusal_turn(&ctx, state_store, provenance, turn_options, turn_usage).await
        }
        InternalTurnResult::Cancelled { turn_usage } => {
            convert_cancelled_turn(ConvertCancelledParams {
                ctx: &ctx,
                event_store,
                state_store,
                hooks,
                authority,
                provenance,
                turn_options,
                turn_usage,
            })
            .await
        }
        awaiting @ InternalTurnResult::AwaitingConfirmation { .. } => {
            convert_awaiting_confirmation(&ctx, provenance, turn_options, awaiting)
        }
        InternalTurnResult::PendingToolCalls {
            turn_usage,
            pending_tool_calls,
            continuation,
        } => ConvertedTurn::finish(convert_pending_tool_calls(
            &ctx,
            provenance,
            turn_options,
            turn_usage,
            pending_tool_calls,
            continuation,
        )),
        InternalTurnResult::Error(e) => {
            // The caller finishes this turn right after (only when the save
            // landed); persist the advanced turn counter or the next
            // `run_turn` re-enters the finished turn and bricks the thread.
            // This matters even for *designed* error outcomes like a
            // `pre_llm_request` guardrail block, where the caller is
            // expected to rephrase and retry.
            let saved = persist_terminal_turn_state(&ctx, state_store).await;
            ConvertedTurn::gated(TurnOutcome::Error(e), saved, "turn error")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{Content, ContentBlock};

    fn assistant_with_tool_uses(ids: &[&str]) -> Message {
        let blocks = ids
            .iter()
            .map(|id| ContentBlock::ToolUse {
                id: (*id).to_string(),
                name: "ask_user".to_string(),
                input: serde_json::json!({}),
                thought_signature: None,
            })
            .collect();
        Message::assistant_with_content(blocks)
    }

    #[derive(Default)]
    struct RequiredMethodsMessageStore {
        histories: tokio::sync::RwLock<std::collections::HashMap<ThreadId, Vec<Message>>>,
    }

    #[async_trait::async_trait]
    impl MessageStore for RequiredMethodsMessageStore {
        async fn append(&self, thread_id: &ThreadId, message: Message) -> anyhow::Result<()> {
            self.histories
                .write()
                .await
                .entry(thread_id.clone())
                .or_default()
                .push(message);
            Ok(())
        }

        async fn get_history(&self, thread_id: &ThreadId) -> anyhow::Result<Vec<Message>> {
            Ok(self
                .histories
                .read()
                .await
                .get(thread_id)
                .cloned()
                .unwrap_or_default())
        }

        async fn clear(&self, thread_id: &ThreadId) -> anyhow::Result<()> {
            self.histories.write().await.remove(thread_id);
            Ok(())
        }

        async fn replace_history(
            &self,
            thread_id: &ThreadId,
            messages: Vec<Message>,
        ) -> anyhow::Result<()> {
            self.histories
                .write()
                .await
                .insert(thread_id.clone(), messages);
            Ok(())
        }
    }

    #[tokio::test]
    async fn recover_orphaned_tool_use_is_noop_when_balanced() -> anyhow::Result<()> {
        use crate::stores::InMemoryStore;

        let store = Arc::new(InMemoryStore::new());
        let thread = ThreadId::new();
        store.append(&thread, Message::user("hi")).await?;
        store
            .append(&thread, assistant_with_tool_uses(&["a"]))
            .await?;
        store
            .append(&thread, Message::tool_result("a", "done", false))
            .await?;

        recover_orphaned_tool_use(&thread, &store)
            .await
            .map_err(|e| anyhow::anyhow!(e.message))?;

        let history = store.get_history(&thread).await?;
        assert_eq!(history.len(), 3, "balanced history is left untouched");
        Ok(())
    }

    #[tokio::test]
    async fn recover_orphaned_tool_use_fills_partial_cancellation() -> anyhow::Result<()> {
        use crate::stores::InMemoryStore;

        // The screenshot case: four questions, one answered, three cancelled.
        let store = Arc::new(InMemoryStore::new());
        let thread = ThreadId::new();
        store
            .append(&thread, assistant_with_tool_uses(&["q1", "q2", "q3", "q4"]))
            .await?;
        store
            .append(&thread, Message::tool_result("q1", "answered", false))
            .await?;

        recover_orphaned_tool_use(&thread, &store)
            .await
            .map_err(|e| anyhow::anyhow!(e.message))?;

        let history = store.get_history(&thread).await?;
        assert!(
            !crate::llm::has_unbalanced_tool_use(&history),
            "history must be balanced after recovery",
        );

        // q2/q3/q4 now carry "User cancelled" error results.
        let Content::Blocks(blocks) = &history[1].content else {
            panic!("results message must carry blocks");
        };
        let cancelled: Vec<&str> = blocks
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error: Some(true),
                    ..
                } if content == crate::llm::USER_CANCELLED_TOOL_RESULT => {
                    Some(tool_use_id.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(cancelled, vec!["q2", "q3", "q4"]);
        Ok(())
    }

    #[tokio::test]
    async fn recover_orphaned_tool_use_handles_all_cancelled() -> anyhow::Result<()> {
        use crate::stores::InMemoryStore;

        // Cancel-all: the assistant tool_use turn is the last message.
        let store = Arc::new(InMemoryStore::new());
        let thread = ThreadId::new();
        store
            .append(&thread, assistant_with_tool_uses(&["q1", "q2"]))
            .await?;

        recover_orphaned_tool_use(&thread, &store)
            .await
            .map_err(|e| anyhow::anyhow!(e.message))?;

        let history = store.get_history(&thread).await?;
        assert_eq!(history.len(), 2, "a synthetic results message is appended");
        assert!(!crate::llm::has_unbalanced_tool_use(&history));
        Ok(())
    }

    #[tokio::test]
    async fn orphan_recovery_uses_required_replace_history_and_accepts_next_input()
    -> anyhow::Result<()> {
        use crate::stores::InMemoryStore;

        let message_store = Arc::new(RequiredMethodsMessageStore::default());
        let state_store = Arc::new(InMemoryStore::new());
        let thread = ThreadId::new();
        message_store
            .append(&thread, assistant_with_tool_uses(&["orphan"]))
            .await?;

        let audit_sink: Arc<dyn crate::hooks::ToolAuditSink> =
            Arc::new(crate::hooks::NoopAuditSink);
        let provenance = AuditProvenance::new("test", "test");
        let initialized = initialize_from_input(
            AgentInput::Text("next input".to_string()),
            &thread,
            &message_store,
            &state_store,
            None,
            &audit_sink,
            &provenance,
        )
        .await
        .map_err(|error| anyhow::anyhow!(error.message))?;

        assert_eq!(initialized.turn, 0);
        let history = message_store.get_history(&thread).await?;
        assert_eq!(
            history.len(),
            3,
            "recovery projection must be installed before the next input",
        );
        assert!(
            !crate::llm::has_unbalanced_tool_use(&history),
            "next input must leave provider-acceptable history",
        );
        assert!(
            matches!(
                &history[2],
                Message {
                    role: crate::llm::Role::User,
                    content: Content::Text(text),
                } if text == "next input"
            ),
            "the input following recovery must be appended",
        );
        Ok(())
    }

    #[test]
    fn test_validate_external_tool_results_ok() {
        use crate::types::{
            AgentContinuation, AgentState, ExternalToolResult, PendingToolCallInfo, TokenUsage,
            ToolResult,
        };

        let thread = ThreadId::new();
        let cont = AgentContinuation {
            thread_id: thread.clone(),
            turn: 1,
            total_usage: TokenUsage::default(),
            turn_usage: TokenUsage::default(),
            pending_tool_calls: vec![PendingToolCallInfo {
                id: "call_1".into(),
                name: "echo".into(),
                display_name: "Echo".into(),
                tier: crate::types::ToolTier::Observe,
                concurrency: agent_sdk_foundation::ToolConcurrency::Exclusive,
                replay: agent_sdk_foundation::ToolReplay::Unsafe,
                input: serde_json::json!({}),
                effective_input: serde_json::json!({}),
                listen_context: None,
            }],
            awaiting_index: 0,
            completed_results: Vec::new(),
            state: AgentState::new(thread),
            response_id: None,
            stop_reason: None,
            response_content: Vec::new(),
        };

        let results = vec![ExternalToolResult {
            tool_call_id: "call_1".into(),
            result: ToolResult::success("ok"),
        }];

        assert!(validate_external_tool_results(&cont, &results).is_ok());
    }

    #[test]
    fn test_validate_external_tool_results_missing() {
        use crate::types::{AgentContinuation, AgentState, PendingToolCallInfo, TokenUsage};

        let thread = ThreadId::new();
        let cont = AgentContinuation {
            thread_id: thread.clone(),
            turn: 1,
            total_usage: TokenUsage::default(),
            turn_usage: TokenUsage::default(),
            pending_tool_calls: vec![
                PendingToolCallInfo {
                    id: "call_1".into(),
                    name: "echo".into(),
                    display_name: "Echo".into(),
                    tier: crate::types::ToolTier::Observe,
                    concurrency: agent_sdk_foundation::ToolConcurrency::Exclusive,
                    replay: agent_sdk_foundation::ToolReplay::Unsafe,
                    input: serde_json::json!({}),
                    effective_input: serde_json::json!({}),
                    listen_context: None,
                },
                PendingToolCallInfo {
                    id: "call_2".into(),
                    name: "write".into(),
                    display_name: "Write".into(),
                    tier: crate::types::ToolTier::Confirm,
                    concurrency: agent_sdk_foundation::ToolConcurrency::Exclusive,
                    replay: agent_sdk_foundation::ToolReplay::Unsafe,
                    input: serde_json::json!({}),
                    effective_input: serde_json::json!({}),
                    listen_context: None,
                },
            ],
            awaiting_index: 0,
            completed_results: Vec::new(),
            state: AgentState::new(thread),
            response_id: None,
            stop_reason: None,
            response_content: Vec::new(),
        };

        // Only provide one result for two pending calls
        let results = vec![crate::types::ExternalToolResult {
            tool_call_id: "call_1".into(),
            result: crate::types::ToolResult::success("ok"),
        }];

        let err = validate_external_tool_results(&cont, &results);
        assert!(err.is_err());
        let msg = err.unwrap_err().to_string();
        assert!(
            msg.contains("call_2"),
            "Error should mention missing call_2: {msg}"
        );
    }

    #[test]
    fn test_validate_external_tool_results_unknown_id() {
        use crate::types::{
            AgentContinuation, AgentState, ExternalToolResult, PendingToolCallInfo, TokenUsage,
            ToolResult,
        };

        let thread = ThreadId::new();
        let cont = AgentContinuation {
            thread_id: thread.clone(),
            turn: 1,
            total_usage: TokenUsage::default(),
            turn_usage: TokenUsage::default(),
            pending_tool_calls: vec![PendingToolCallInfo {
                id: "call_1".into(),
                name: "echo".into(),
                display_name: "Echo".into(),
                tier: crate::types::ToolTier::Observe,
                concurrency: agent_sdk_foundation::ToolConcurrency::Exclusive,
                replay: agent_sdk_foundation::ToolReplay::Unsafe,
                input: serde_json::json!({}),
                effective_input: serde_json::json!({}),
                listen_context: None,
            }],
            awaiting_index: 0,
            completed_results: Vec::new(),
            state: AgentState::new(thread),
            response_id: None,
            stop_reason: None,
            response_content: Vec::new(),
        };

        // Provide the correct result AND an extra unknown one
        let results = vec![
            ExternalToolResult {
                tool_call_id: "call_1".into(),
                result: ToolResult::success("ok"),
            },
            ExternalToolResult {
                tool_call_id: "bogus_id".into(),
                result: ToolResult::success("extra"),
            },
        ];

        let err = validate_external_tool_results(&cont, &results);
        assert!(err.is_err());
        let msg = err.unwrap_err().to_string();
        assert!(
            msg.contains("bogus_id"),
            "Error should mention bogus_id: {msg}"
        );
    }

    #[test]
    fn test_validate_external_tool_results_empty_continuation() {
        use crate::types::{AgentContinuation, AgentState, TokenUsage};

        let thread = ThreadId::new();
        let cont = AgentContinuation {
            thread_id: thread.clone(),
            turn: 1,
            total_usage: TokenUsage::default(),
            turn_usage: TokenUsage::default(),
            pending_tool_calls: Vec::new(),
            awaiting_index: 0,
            completed_results: Vec::new(),
            state: AgentState::new(thread),
            response_id: None,
            stop_reason: None,
            response_content: Vec::new(),
        };

        let err = validate_external_tool_results(&cont, &[]);
        assert!(err.is_err());
        let msg = err.unwrap_err().to_string();
        assert!(msg.contains("no pending tool calls"), "Error: {msg}");
    }
}
