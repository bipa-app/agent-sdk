//! Model Context Protocol (MCP) client support.
//!
//! This module provides a client for connecting to MCP servers,
//! allowing agents to use tools provided by external services.
//!
//! # Overview
//!
//! MCP (Model Context Protocol) is a protocol for connecting LLM applications
//! to external tools and services. This module provides:
//!
//! - [`McpClient`] - Client for communicating with MCP servers
//! - [`McpTransport`] - Trait for transport implementations
//! - [`StdioTransport`] - Stdio-based transport (subprocess communication)
//! - [`StreamableHttpTransport`] - Streamable-HTTP / SSE transport with OAuth /
//!   bearer auth for remote (hosted) MCP servers
//! - [`McpToolBridge`] - Wrapper to use MCP tools as SDK tools
//!
//! # Example
//!
//! ```ignore
//! use agent_sdk::mcp::{McpClient, StdioTransport, register_mcp_tools};
//! use agent_sdk::ToolRegistry;
//! use std::sync::Arc;
//!
//! // Spawn an MCP server process
//! let transport = StdioTransport::spawn("npx", &["-y", "@modelcontextprotocol/server-filesystem"]).await?;
//!
//! // Create client and initialize
//! let client = Arc::new(McpClient::new(transport, "filesystem".to_string()).await?);
//!
//! // Register all MCP tools with the agent
//! let mut registry = ToolRegistry::new();
//! register_mcp_tools(&mut registry, client).await?;
//! ```
//!
//! # MCP Protocol
//!
//! This implementation negotiates a current MCP protocol revision during the
//! `initialize` handshake (advertising [`protocol::PREFERRED_PROTOCOL_VERSION`],
//! `2025-06-18`, and honouring whatever revision the server selects — including
//! legacy `2024-11-05` servers). It includes:
//!
//! - JSON-RPC 2.0 communication over stdio or streamable-HTTP / SSE
//! - Protocol-revision negotiation (no longer pinned to `2024-11-05`)
//! - Tool discovery (`tools/list`) and execution (`tools/call`)
//! - Resources surface: `resources/list`, `resources/read`
//! - Prompts surface: `prompts/list`, `prompts/get`
//! - Automatic initialization handshake
//!
//! # Connecting to a remote (HTTP) MCP server
//!
//! Enable the `mcp` feature. For a public endpoint, pass [`McpAuth::None`].
//! This example asks [Bitpont's hosted MCP server](https://www.bitpont.com/help/ai-agents/connect-bitpont-mcp/)
//! whether reading a Solana perpetuals order book requires a wallet. It calls
//! the permissions tool without fetching the order book.
//!
//! ```no_run
//! use agent_sdk::mcp::{McpAuth, McpClient, McpContent, StreamableHttpTransport};
//! use serde_json::json;
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> anyhow::Result<()> {
//! let transport = StreamableHttpTransport::new(
//!     "https://www.bitpont.com/api/v1/mcp",
//!     McpAuth::None,
//! )?;
//! let client = McpClient::new(transport, "bitpont".to_string()).await?;
//! let result = client
//!     .call_tool("bitpont_getToolPermissions", json!({"name": "solana-perps.book"}))
//!     .await?;
//! client.close().await?;
//!
//! anyhow::ensure!(!result.is_error, "permissions lookup failed");
//! for item in result.content {
//!     if let McpContent::Text { text } = item {
//!         println!("{text}");
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! For a server that requires a bearer token, supply the endpoint and token
//! through the environment instead:
//!
//! ```no_run
//! use agent_sdk::mcp::{McpAuth, McpClient, StreamableHttpTransport};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> anyhow::Result<()> {
//! let transport = StreamableHttpTransport::new(
//!     std::env::var("MCP_URL")?,
//!     McpAuth::Bearer(std::env::var("MCP_TOKEN")?),
//! )?;
//! let client = McpClient::new(transport, "remote".to_string()).await?;
//! let tools = client.list_tools().await?;
//! client.close().await?;
//! # Ok(())
//! # }
//! ```

pub mod client;
pub mod http;
pub mod protocol;
pub mod tool_bridge;
pub mod transport;

pub use client::McpClient;
pub use http::{
    DEFAULT_HTTP_TIMEOUT, DEFAULT_SEND_DEADLINE, HttpPoster, HttpReply, HttpRequest, McpAuth,
    ReqwestPoster, StreamableHttpTransport,
};
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpContent, McpPrompt, McpPromptArgument,
    McpPromptMessage, McpResource, McpResourceContents, McpRole, McpServerCapabilities,
    McpToolCallResult, McpToolDefinition, PromptGetResult, ResourceReadResult,
};
pub use tool_bridge::{McpToolBridge, register_mcp_tools, register_mcp_tools_with_tiers};
pub use transport::{McpTransport, StdioTransport};
