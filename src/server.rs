use std::convert::Infallible;
use std::sync::{Arc, RwLock};

use anyhow::Result;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use tokio::sync::broadcast;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;

use crate::dict::Dict;
use crate::settings::Settings;

#[derive(Clone)]
pub struct Shared {
    pub tx: broadcast::Sender<String>,
    pub settings: Arc<RwLock<Settings>>,
    pub dict: Arc<RwLock<Dict>>,
}

impl Shared {
    fn broadcast(&self, msg: String) {
        let _ = self.tx.send(msg);
    }

    pub fn send_commit(&self, text: &str) {
        self.broadcast(serde_json::json!({"type": "commit", "text": text}).to_string());
    }

    pub fn send_partial(&self, text: &str) {
        self.broadcast(serde_json::json!({"type": "partial", "text": text}).to_string());
    }

    fn send_settings(&self, s: &Settings) {
        self.broadcast(
            serde_json::json!({
                "type": "settings",
                "fontSize": s.font_size,
                "maxLines": s.max_lines,
                "clearSeconds": s.clear_seconds,
            })
            .to_string(),
        );
    }
}

pub async fn serve(port: u16, shared: Shared) -> Result<()> {
    let app = Router::new()
        .route("/", get(overlay))
        .route("/control", get(control))
        .route("/events", get(events))
        .route("/api/settings", get(get_settings))
        .route("/api/settings", post(post_settings))
        .route("/api/dict", get(get_dict))
        .route("/api/dict", post(post_dict))
        .with_state(shared);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn overlay() -> Html<&'static str> {
    Html(include_str!("../static/index.html"))
}

async fn control() -> Html<&'static str> {
    Html(include_str!("../static/control.html"))
}

async fn events(State(shared): State<Shared>) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let rx = shared.tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(msg) => Some(Ok(Event::default().data(msg))),
        Err(_) => None, // lagged behind: subtitles catch up with the next line anyway
    });
    Sse::new(stream).keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(15)))
}

async fn get_settings(State(shared): State<Shared>) -> Json<Settings> {
    Json(shared.settings.read().unwrap().clone())
}

async fn post_settings(State(shared): State<Shared>, Json(new): Json<Settings>) -> impl IntoResponse {
    let new = new.sanitized();
    new.save();
    *shared.settings.write().unwrap() = new.clone();
    shared.send_settings(&new);
    StatusCode::NO_CONTENT
}

async fn get_dict() -> impl IntoResponse {
    let raw = std::fs::read_to_string(crate::dict::PATH).unwrap_or_default();
    ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], raw)
}

async fn post_dict(State(shared): State<Shared>, body: String) -> impl IntoResponse {
    match Dict::update(body) {
        Ok(mut dict) => {
            let generation = shared.dict.read().unwrap().generation + 1;
            dict.generation = generation;
            *shared.dict.write().unwrap() = dict;
            StatusCode::NO_CONTENT
        }
        Err(e) => {
            eprintln!("dict save: {e}");
            StatusCode::INTERNAL_SERVER_ERROR
        }
    }
}
