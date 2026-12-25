//! Minimal zero-crate HTTP/1.1 helpers for `swage serve`.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;

use anyhow::Result;
use serde_json::{json, Value};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, x-api-key, anthropic-version, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct HttpReadError {
    pub status_code: u16,
    pub status_text: &'static str,
    pub message: String,
}

impl HttpReadError {
    fn new(status_code: u16, status_text: &'static str, message: impl Into<String>) -> Self {
        Self {
            status_code,
            status_text,
            message: message.into(),
        }
    }
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
}

pub fn read_http_request(
    stream: &mut TcpStream,
) -> std::result::Result<Option<HttpRequest>, HttpReadError> {
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find_header_end(&buffer) {
            break position;
        }
        if buffer.len() >= MAX_HEADER_BYTES {
            return Err(HttpReadError::new(
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB limit",
            ));
        }
        let bytes_read = match stream.read(&mut chunk) {
            Ok(0) => {
                if buffer.is_empty() {
                    return Ok(None);
                }
                return Err(HttpReadError::new(
                    400,
                    "Bad Request",
                    "Incomplete HTTP request headers",
                ));
            }
            Ok(count) => count,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(HttpReadError::new(
                    400,
                    "Bad Request",
                    format!("Failed to read request: {error}"),
                ));
            }
        };
        buffer.extend_from_slice(&chunk[..bytes_read]);
    };

    let header_text = std::str::from_utf8(&buffer[..header_end - 4]).map_err(|_| {
        HttpReadError::new(400, "Bad Request", "HTTP headers must be valid UTF-8")
    })?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpReadError::new(400, "Bad Request", "Missing HTTP request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpReadError::new(400, "Bad Request", "Missing HTTP method"))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| HttpReadError::new(400, "Bad Request", "Missing HTTP target path"))?;
    let path = target
        .split('?')
        .next()
        .unwrap_or(target)
        .to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((raw_name, raw_value)) = line.split_once(':') {
            headers.insert(
                raw_name.trim().to_ascii_lowercase(),
                raw_value.trim().to_string(),
            );
        }
    }

    let content_length = match headers.get("content-length") {
        Some(value) => value.parse::<usize>().map_err(|_| {
            HttpReadError::new(400, "Bad Request", "Invalid Content-Length header")
        })?,
        None => 0,
    };
    if content_length > MAX_BODY_BYTES {
        return Err(HttpReadError::new(
            413,
            "Payload Too Large",
            "Request body exceeds 16 MiB limit",
        ));
    }

    let mut body = Vec::with_capacity(content_length);
    let already_buffered = &buffer[header_end..];
    let take_count = already_buffered.len().min(content_length);
    body.extend_from_slice(&already_buffered[..take_count]);
    if body.len() < content_length {
        let remaining = content_length - body.len();
        let mut tail = vec![0u8; remaining];
        stream.read_exact(&mut tail).map_err(|error| {
            HttpReadError::new(
                400,
                "Bad Request",
                format!("Failed to read full request body: {error}"),
            )
        })?;
        body.extend_from_slice(&tail);
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn constant_time_equal(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&left_byte, &right_byte) in left.iter().zip(right.iter()) {
        diff |= left_byte ^ right_byte;
    }
    diff == 0
}

pub fn check_bearer_auth(headers: &HashMap<String, String>, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    if expected.is_empty() {
        return true;
    }
    let Some(header_value) = headers.get("authorization") else {
        return false;
    };
    let Some((scheme, token)) = header_value.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    constant_time_equal(token.trim().as_bytes(), expected.as_bytes())
}

fn is_disconnect_error(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
    )
}

pub fn write_cors_preflight(stream: &mut TcpStream) -> Result<()> {
    let response = format!(
        "HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Content-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()?;
    Ok(())
}

pub fn write_json_response(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    payload: &Value,
) -> Result<()> {
    let body = serde_json::to_vec(payload)?;
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{CORS_HEADERS}Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

pub fn write_openai_error(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    message: &str,
    error_type: &str,
) -> Result<()> {
    let payload = json!({
        "error": {
            "message": message,
            "type": error_type,
            "code": status_code,
        }
    });
    write_json_response(stream, status_code, status_text, &payload)
}

const CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'";

pub fn write_static_response(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: {CONTENT_SECURITY_POLICY}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

pub fn write_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n{CORS_HEADERS}Connection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()?;
    Ok(())
}

pub fn write_sse_data(stream: &mut TcpStream, payload: &Value) -> Result<bool> {
    let encoded = serde_json::to_string(payload)?;
    let frame = format!("data: {encoded}\n\n");
    match stream.write_all(frame.as_bytes()) {
        Ok(()) => match stream.flush() {
            Ok(()) => Ok(true),
            Err(error) if is_disconnect_error(&error) => Ok(false),
            Err(error) => Err(error.into()),
        },
        Err(error) if is_disconnect_error(&error) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub fn check_anthropic_or_bearer_auth(
    headers: &HashMap<String, String>,
    expected_key: Option<&str>,
) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    if expected.is_empty() {
        return true;
    }
    if let Some(api_key) = headers.get("x-api-key") {
        if constant_time_equal(api_key.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    check_bearer_auth(headers, Some(expected))
}

pub fn write_text_response(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    content_type: &str,
    body: &str,
) -> Result<()> {
    let bytes = body.as_bytes();
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{CORS_HEADERS}Connection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()?;
    Ok(())
}

pub fn write_sse_event(
    stream: &mut TcpStream,
    event_name: &str,
    payload: &Value,
) -> Result<bool> {
    let encoded = serde_json::to_string(payload)?;
    let frame = format!("event: {event_name}\ndata: {encoded}\n\n");
    match stream.write_all(frame.as_bytes()) {
        Ok(()) => match stream.flush() {
            Ok(()) => Ok(true),
            Err(error) if is_disconnect_error(&error) => Ok(false),
            Err(error) => Err(error.into()),
        },
        Err(error) if is_disconnect_error(&error) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub fn write_sse_done(stream: &mut TcpStream) -> Result<()> {
    match stream.write_all(b"data: [DONE]\n\n") {
        Ok(()) => {
            let _ = stream.flush();
            Ok(())
        }
        Err(error) if is_disconnect_error(&error) => Ok(()),
        Err(error) => Err(error.into()),
    }
}
