use pesti_structural_tokenizer::StructuralTokenizer;
use rmcp::{handler::server::wrapper::Parameters, schemars, tool, tool_router};
use std::sync::Arc;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct FileRequest {
    pub path: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SandboxRunRequest {
    pub sandbox_id: String,
    pub command: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SandboxShutdownRequest {
    pub sandbox_id: String,
}

#[derive(Debug)]
struct SandboxClient {
    base_url: String,
    http: reqwest::Client,
}

impl SandboxClient {
    fn new() -> Self {
        let base_url =
            std::env::var("SANDBOX_URL").unwrap_or_else(|_| "http://localhost:9090".to_string());
        Self {
            base_url,
            http: reqwest::Client::new(),
        }
    }

    async fn spawn(&self) -> Result<String, String> {
        let resp = self
            .http
            .post(format!("{}/sandboxes", self.base_url))
            .send()
            .await
            .map_err(|e| format!("Sandbox server unreachable at {}: {}", self.base_url, e))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Spawn failed ({}): {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            ));
        }
        let body: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
        body.get("sandbox_id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .ok_or_else(|| "No sandbox_id in response".to_string())
    }

    async fn run(&self, id: &str, cmd: &str) -> Result<String, String> {
        let resp = self
            .http
            .post(format!("{}/sandboxes/{}/run", self.base_url, id))
            .json(&serde_json::json!({"command": cmd}))
            .send()
            .await
            .map_err(|e| format!("Run failed: {}", e))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Run error ({}): {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            ));
        }
        resp.text().await.map_err(|e| e.to_string())
    }

    async fn shutdown(&self, id: &str) -> Result<String, String> {
        let resp = self
            .http
            .delete(format!("{}/sandboxes/{}", self.base_url, id))
            .send()
            .await
            .map_err(|e| format!("Shutdown failed: {}", e))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Shutdown error ({}): {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            ));
        }
        resp.text().await.map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct PestiMcpServer {
    sandbox: Arc<SandboxClient>,
}

impl Default for PestiMcpServer {
    fn default() -> Self {
        Self {
            sandbox: Arc::new(SandboxClient::new()),
        }
    }
}

#[tool_router(server_handler)]
impl PestiMcpServer {
    #[tool(description = "Tokenize Rust source file into structural tokens")]
    fn tokenize_file(&self, params: Parameters<FileRequest>) -> String {
        let path = &params.0.path;
        let tokenizer = StructuralTokenizer::new();
        match std::fs::read_to_string(path) {
            Ok(content) => match tokenizer.tokenize(&content) {
                Ok(tokens) => {
                    let mut results = Vec::new();
                    for token in &tokens {
                        results.push(format!("{:?}: {}", token.kind, token.text));
                    }
                    results.join("\n")
                }
                Err(e) => format!("Tokenization error: {}", e),
            },
            Err(e) => format!("Error reading {}: {}", path, e),
        }
    }

    #[tool(description = "List all function declarations in a Rust file")]
    fn list_functions(&self, params: Parameters<FileRequest>) -> String {
        let path = &params.0.path;
        let tokenizer = StructuralTokenizer::new();
        match std::fs::read_to_string(path) {
            Ok(content) => match tokenizer.tokenize(&content) {
                Ok(tokens) => {
                    let mut functions = Vec::new();
                    for token in &tokens {
                        if matches!(token.kind, pesti_structural_tokenizer::TokenKind::FnDecl) {
                            functions.push(token.text.clone());
                        }
                    }
                    functions.join("\n")
                }
                Err(e) => format!("Tokenization error: {}", e),
            },
            Err(e) => format!("Error reading {}: {}", path, e),
        }
    }

    #[tool(description = "Analyze code structure and return token distribution")]
    fn analyze_structure(&self, params: Parameters<FileRequest>) -> String {
        let path = &params.0.path;
        let tokenizer = StructuralTokenizer::new();
        match std::fs::read_to_string(path) {
            Ok(content) => match tokenizer.tokenize(&content) {
                Ok(tokens) => {
                    let mut distribution: std::collections::HashMap<String, usize> =
                        std::collections::HashMap::new();
                    for token in &tokens {
                        *distribution.entry(format!("{:?}", token.kind)).or_insert(0) += 1;
                    }
                    serde_json::to_string(&distribution).unwrap_or_default()
                }
                Err(e) => format!("Tokenization error: {}", e),
            },
            Err(e) => format!("Error reading {}: {}", path, e),
        }
    }

    #[tool(description = "Extract API surface (public functions and structs) from Rust file")]
    fn extract_api_surface(&self, params: Parameters<FileRequest>) -> String {
        let path = &params.0.path;
        let tokenizer = StructuralTokenizer::new();
        match std::fs::read_to_string(path) {
            Ok(content) => match tokenizer.tokenize(&content) {
                Ok(tokens) => {
                    let mut api_items = Vec::new();
                    for token in &tokens {
                        if matches!(
                            token.kind,
                            pesti_structural_tokenizer::TokenKind::FnDecl
                                | pesti_structural_tokenizer::TokenKind::StructDecl
                                | pesti_structural_tokenizer::TokenKind::EnumDecl
                        ) {
                            api_items.push(format!("{} ({:?})", token.text, token.kind));
                        }
                    }
                    api_items.join("\n")
                }
                Err(e) => format!("Tokenization error: {}", e),
            },
            Err(e) => format!("Error reading {}: {}", path, e),
        }
    }

    #[tool(
        description = "Spawn a new isolated microVM sandbox. Returns sandbox_id for use with sandbox_run and sandbox_shutdown."
    )]
    async fn sandbox_spawn(&self) -> String {
        match self.sandbox.spawn().await {
            Ok(id) => serde_json::json!({"sandbox_id": id, "status": "spawned"}).to_string(),
            Err(e) => format!("Error: {}", e),
        }
    }

    #[tool(
        description = "Run a shell command inside an existing sandbox. Returns stdout/stderr/exit_code as JSON."
    )]
    async fn sandbox_run(&self, params: Parameters<SandboxRunRequest>) -> String {
        match self
            .sandbox
            .run(&params.0.sandbox_id, &params.0.command)
            .await
        {
            Ok(body) => body,
            Err(e) => format!("Error: {}", e),
        }
    }

    #[tool(description = "Shut down and destroy a sandbox by its ID.")]
    async fn sandbox_shutdown(&self, params: Parameters<SandboxShutdownRequest>) -> String {
        match self.sandbox.shutdown(&params.0.sandbox_id).await {
            Ok(body) => body,
            Err(e) => format!("Error: {}", e),
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let server = PestiMcpServer::default();

    eprintln!(
        "PESTI MCP Server starting... (sandbox: {})",
        std::env::var("SANDBOX_URL").unwrap_or_else(|_| "http://localhost:9090".into())
    );
    let running = rmcp::serve_server(server, (tokio::io::stdin(), tokio::io::stdout())).await?;
    running.waiting().await?;

    Ok(())
}
