// NPA 插件模式：stdin/stdout 上的 LSP 帧 JSON-RPC。
//
// 协议对端：internal/plugin（Content-Length 帧；plugin.initialize 握手；
// plugin.settings.describe / get / apply；plugin.health / plugin.shutdown）。
//
// 同一个插件进程还会开一个本地 MCP 端点（src/mcp.rs），把工具面以 MCP
// 暴露给 NPA 主体代理（/plugins/<标识>/mcp）。两条通道共用 src/tools.rs，
// 行为一致。
use crate::settings::Settings;
use crate::tools;
use anyhow::Result;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

/// 插件信息（对应 core 的 internal/plugin.Info）。
pub fn info(settings: &Settings) -> Value {
    json!({
        "id": crate::PLUGIN_ID,
        "name": crate::PLUGIN_NAME,
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": "1",
        "capabilities": tools::tools().iter().map(|t| format!("ocr.{}", t.name)).collect::<Vec<_>>(),
        "permission": "core.file",
        "settings": Settings::spec(),
        // 槽位自注册：core 靠这段声明知道「这个插件占哪个槽位、叫什么、
        // 提供哪些能力、MCP 在哪个端口」。core 不再为每个插件硬编码一份
        // 槽位表——新增插件只要在插件自己的握手里声明就行。
        "slot": {
            "name": "ocr",
            "title": "文字识别",
            "capabilities": ["ocr"],
            "http_port": settings.mcp_port,
            "http_exposure": "local",
            "has_mcp": true,
            "mcp_tls": false,
        },
        "mcp": {
            "endpoint": format!("http://{}:{}/mcp", settings.mcp_bind, settings.mcp_port),
            "tls": false,
            "tools": tools::tools().iter().map(|t| t.name).collect::<Vec<_>>(),
        },
    })
}

/// 插件模式主循环。
pub fn run(settings: &mut Settings) -> Result<()> {
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    loop {
        let line = match read_frame_line(&mut reader) {
            Some(l) => l,
            None => return Ok(()), // EOF：NPA 关了管道
        };
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "收到无法解析的帧");
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));
        let resp = match dispatch(method, &params, settings) {
            Ok(v) => json!({"jsonrpc":"2.0","id":id,"result":v}),
            Err(e) => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":e.to_string()}}),
        };
        write_frame(&mut out, &resp)?;
        if method == "plugin.shutdown" {
            return Ok(());
        }
    }
}

/// 方法分发。
pub fn dispatch(method: &str, params: &Value, settings: &mut Settings) -> Result<Value> {
    match method {
        "plugin.initialize" => Ok(info(settings)),
        "plugin.health" => Ok(json!({"ok": true, "id": crate::PLUGIN_ID})),
        "plugin.shutdown" => Ok(json!({"ok": true})),
        "plugin.settings.describe" => Ok(json!({"settings": Settings::spec()})),
        "plugin.settings.get" => Ok(json!({"values": settings.values()})),
        "plugin.settings.apply" => {
            let values = params.get("values").cloned().unwrap_or(json!({}));
            settings.apply(&values)?;
            crate::settings::set_current(settings);
            Ok(json!({"ok": true, "values": settings.values()}))
        }
        other => {
            // 工具方法（ocr.*）直接转给工具层。
            if let Some(tool) = other.strip_prefix("ocr.") {
                let args = params.get("arguments").cloned().unwrap_or_else(|| params.clone());
                return tools::call(tool, args);
            }
            anyhow::bail!("没有这个方法: {other}")
        }
    }
}

/// 每帧头部形如 `Content-Length: N\r\n\r\n`（逐行读，空行结束头部）。
fn read_frame_line<R: BufRead>(reader: &mut R) -> Option<String> {
    let mut length: Option<usize> = None;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).ok()? == 0 {
            return None;
        }
        let header = header.trim();
        if header.is_empty() {
            if let Some(n) = length {
                let mut body = vec![0u8; n];
                std::io::Read::read_exact(reader, &mut body).ok()?;
                return Some(String::from_utf8_lossy(&body).into_owned());
            }
            continue;
        }
        if let Some(v) = header
            .split_once(':')
            .filter(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.trim().parse().ok())
        {
            length = Some(v);
        }
    }
}

fn write_frame<W: Write>(out: &mut W, value: &Value) -> Result<()> {
    let data = serde_json::to_vec(value)?;
    write!(out, "Content-Length: {}\r\n\r\n", data.len())?;
    out.write_all(&data)?;
    out.flush()?;
    Ok(())
}
