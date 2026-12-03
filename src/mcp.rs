// 本地 MCP 端点：Streamable HTTP（POST /mcp）。
//
// 插件进程同时提供两条通道：
//   - stdio 插件协议（src/pluginrpc.rs）：core 用来握手、下发设置、探活
//   - 本地 MCP 端点（本文件）：core 代理到 /plugins/image/mcp，Agent 通过它调工具
//
// 刻意不启用 TLS：端点只监听回环，由 NPA 主体代理出去。这样交叉编译不需要
// openssl/rustls，插件产物也保持最小。
use crate::tools;
use axum::body::Bytes;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};

/// MCP 协议版本（与 NPA 主体协商的版本一致）。
const PROTOCOL_VERSION: &str = "2025-06-18";

/// 起 MCP 端点。
pub async fn serve(bind: &str, port: u16) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/mcp", post(handle))
        .route("/health", get(health));
    let addr = format!("{bind}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "MCP 端点已监听");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health() -> Response {
    json_response(
        StatusCode::OK,
        &json!({"ok": true, "id": crate::PLUGIN_ID, "version": env!("CARGO_PKG_VERSION")}),
        None,
    )
}

/// POST /mcp —— MCP Streamable HTTP 的唯一必需方法。
async fn handle(body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({"jsonrpc":"2.0","id":Value::Null,
                        "error":{"code":-32700,"message":format!("parse error: {e}")}}),
                None,
            )
        }
    };
    // 批量请求（MCP 允许一次发多个）→ 逐个处理。
    if let Some(items) = req.as_array() {
        let out: Vec<Value> = items.iter().map(handle_one).collect();
        return json_response(StatusCode::OK, &Value::Array(out), None);
    }
    let resp = handle_one(&req);
    // 通知（没有 id）→ 202 Accepted，不带正文。
    if resp.get("id").is_none() {
        return StatusCode::ACCEPTED.into_response();
    }
    json_response(StatusCode::OK, &resp, None)
}

/// 处理一个 JSON-RPC 报文。
fn handle_one(req: &Value) -> Value {
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(json!({}));

    match method {
        "initialize" => json!({"jsonrpc":"2.0","id":id,"result":{
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": crate::PLUGIN_NAME, "version": env!("CARGO_PKG_VERSION")},
            "instructions": "NPA 图像插件：格式转换、色彩处理、裁剪、标注绘制、模板匹配、取色块。",
        }}),
        // 客户端确认握手：没有 id 的通知，返回空即可。
        "notifications/initialized" | "initialized" => json!({}),
        "ping" => json!({"jsonrpc":"2.0","id":id,"result":{}}),
        "tools/list" => json!({"jsonrpc":"2.0","id":id,"result":{"tools": tool_definitions()}}),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            // 没有这个工具 = 协议级错误；工具跑了但失败 = 结果里 isError=true。
            if tools::find(name).is_none() {
                return json!({"jsonrpc":"2.0","id":id,
                              "error":{"code":-32602,"message":format!("unknown tool: {name}")}});
            }
            match tools::call(name, args) {
                // 执行成功 → 正常结果
                Ok(result) => json!({"jsonrpc":"2.0","id":id,"result":{
                    "content": [{"type":"text","text": serde_json::to_string_pretty(&result).unwrap_or_default()}],
                    "isError": false,
                }}),
                // 执行失败 → 按 MCP 约定放进结果里（isError=true），让 Agent 看得到原因；
                // 协议级错误（比如方法不存在）才回 JSON-RPC error。
                Err(e) => json!({"jsonrpc":"2.0","id":id,"result":{
                    "content": [{"type":"text","text": e.to_string()}],
                    "isError": true,
                }}),
            }
        }
        _ => json!({"jsonrpc":"2.0","id":id,
                   "error":{"code":-32601,"message":format!("method not found: {method}")}}),
    }
}

/// 工具清单。
fn tool_definitions() -> Vec<Value> {
    tools::tools()
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "inputSchema": t.schema,
            })
        })
        .collect()
}

fn json_response(status: StatusCode, value: &Value, session: Option<HeaderValue>) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(body))
        .expect("构造响应");
    if let Some(s) = session {
        resp.headers_mut().insert("mcp-session-id", s);
    }
    resp
}
