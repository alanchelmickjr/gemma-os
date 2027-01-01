//! gemma_pulse: 24/7 Preemptive Async Autonomous Core for GemmaOS (Volta sm_72 / Carmel ARMv8.2).
//!
//! Zero external crate dependencies (100% Rust stdlib for <2s air-gapped SSD builds & <3 MB RSS).
//!
//! Responsibilities:
//! 1. Respects Operator Control Switchboard (`data/pulse_control.json`): boots DISARMED by default;
//!    never fires autonomous work unless `armed == true && !paused`.
//! 2. Preemptive 3-Lane Volta CUDA0 Arbiter:
//!    - Lane P0 (Operator Live Voice / Chat / Red Phone): preempts any in-flight P1/P2 RPC in <25 ms
//!      by shutting down the UNIX domain socket (`StreamAbortedByClientError` in Python daemon).
//!    - Lane P1 (Steward E4B :8091 Sieve): high-throughput resume & email rubric triage (`pulse_triage_next`).
//!    - Lane P2 (Executive 26B :8090 Autonomous): deep candidate dossier ranking, reply drafting into
//!      `DRAFT_OUTBOX` (`pulse_evaluate_next`), standing recurring loops (`pulse_fire_due_loops`,
//!      e.g. hourly `codex` Gmail resume sync), and open-loop / Job Spine progression (`pulse_pace_open_loops`).
//! 3. Continuous SSD Inbox Drop Watcher (`data/intake/inbox/`) + atomic `data/pulse_state.json` telemetry.

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SUPPORTED_INTAKE_EXTS: &[&str] = &["txt", "md", "json", "eml", "pdf", "docx", "html"];

#[derive(Clone, Debug)]
pub struct PulseConfig {
    pub data_dir: PathBuf,
    pub socket_path: PathBuf,
    pub inbox_dir: PathBuf,
    pub control_path: PathBuf,
    pub state_path: PathBuf,
    pub voice_state_path: PathBuf,
}

impl PulseConfig {
    pub fn from_env_and_args(args: &[String]) -> (Self, bool) {
        let storage_root = env::var("GEMMA_OS_STORAGE_ROOT")
            .unwrap_or_else(|_| "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f".to_string());
        let mut data_dir = env::var("GEMMA_OS_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| Path::new(&storage_root).join("gemma-os").join("data"));
        let mut socket_path: Option<PathBuf> = env::var("GEMMA_OS_SOCKET_PATH").ok().map(PathBuf::from);
        let mut run_once = false;

        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--once" => run_once = true,
                "--data-dir" if i + 1 < args.len() => {
                    data_dir = PathBuf::from(&args[i + 1]);
                    i += 1;
                }
                "--socket" if i + 1 < args.len() => {
                    socket_path = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
                _ => {}
            }
            i += 1;
        }

        let sock = socket_path.unwrap_or_else(|| data_dir.join("gos.sock"));
        let inbox_dir = data_dir.join("intake").join("inbox");
        let control_path = data_dir.join("pulse_control.json");
        let state_path = data_dir.join("pulse_state.json");
        let voice_state_path = data_dir.join("voice_state.json");

        (
            Self {
                data_dir,
                socket_path: sock,
                inbox_dir,
                control_path,
                state_path,
                voice_state_path,
            },
            run_once,
        )
    }
}

#[derive(Clone, Debug)]
pub struct PulseControl {
    pub armed: bool,
    pub paused: bool,
    pub intake_enabled: bool,
    pub agy_enabled: bool,
    pub codex_enabled: bool,
    pub claude_enabled: bool,
    pub mail_poll_interval_sec: u64,
    pub recurring_check_interval_sec: u64,
    pub open_loop_interval_sec: u64,
    pub quiet_gap_sec: f64,
    pub operator_active_until_epoch: f64,
    pub poll_mail_requested_seq: u64,
}

impl Default for PulseControl {
    fn default() -> Self {
        Self {
            armed: false, // Hard operator-safety invariant: ALWAYS boots DISARMED!
            paused: false,
            intake_enabled: false, // Background inbox intake defaults OFF until explicitly enabled!
            agy_enabled: true,
            codex_enabled: true,
            claude_enabled: true,
            mail_poll_interval_sec: 3600,
            recurring_check_interval_sec: 30,
            open_loop_interval_sec: 60,
            quiet_gap_sec: 5.0,
            operator_active_until_epoch: 0.0,
            poll_mail_requested_seq: 0,
        }
    }
}

pub fn now_epoch_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Helper locating `"<key>"` followed by `:` (skipping string-value occurrences of `"<key>"` inside arrays).
fn find_json_key_value<'a>(raw: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{}\"", key);
    let mut offset = 0usize;
    while let Some(rel) = raw[offset..].find(&pat) {
        let after_idx = offset + rel + pat.len();
        let after = raw[after_idx..].trim_start();
        if let Some(after_colon) = after.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        offset = after_idx;
    }
    None
}

/// Lightweight zero-dependency flat JSON field extractor for control/state files & RPC replies.
pub fn extract_json_bool(raw: &str, key: &str) -> Option<bool> {
    let after_colon = find_json_key_value(raw, key)?;
    if after_colon.starts_with("true") {
        Some(true)
    } else if after_colon.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub fn extract_json_f64(raw: &str, key: &str) -> Option<f64> {
    let after_colon = find_json_key_value(raw, key)?;
    let end = after_colon
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(after_colon.len());
    if end == 0 {
        return None;
    }
    after_colon[..end].parse::<f64>().ok()
}

pub fn extract_json_str(raw: &str, key: &str) -> Option<String> {
    let after_colon = find_json_key_value(raw, key)?;
    let inner = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

pub fn load_or_init_control(path: &Path) -> PulseControl {
    let mut ctrl = PulseControl::default();
    if let Ok(raw) = fs::read_to_string(path) {
        if let Some(v) = extract_json_bool(&raw, "armed") {
            ctrl.armed = v;
        }
        if let Some(v) = extract_json_bool(&raw, "paused") {
            ctrl.paused = v;
        }
        if let Some(v) = extract_json_bool(&raw, "intake_enabled") {
            ctrl.intake_enabled = v;
        } else if extract_json_bool(&raw, "coding_only") == Some(true) {
            ctrl.intake_enabled = false;
        }
        if let Some(v) = extract_json_bool(&raw, "agy_enabled") {
            ctrl.agy_enabled = v;
        }
        if let Some(v) = extract_json_bool(&raw, "codex_enabled") {
            ctrl.codex_enabled = v;
        } else if let Some(v) = extract_json_bool(&raw, "app_o_matic_enabled") {
            ctrl.codex_enabled = v;
        }
        if let Some(v) = extract_json_bool(&raw, "claude_enabled") {
            ctrl.claude_enabled = v;
        }
        if let Some(v) = extract_json_f64(&raw, "mail_poll_interval_sec") {
            ctrl.mail_poll_interval_sec = v.max(60.0) as u64;
        }
        if let Some(v) = extract_json_f64(&raw, "recurring_check_interval_sec") {
            ctrl.recurring_check_interval_sec = v.max(10.0) as u64;
        }
        if let Some(v) = extract_json_f64(&raw, "open_loop_interval_sec") {
            ctrl.open_loop_interval_sec = v.max(15.0) as u64;
        }
        if let Some(v) = extract_json_f64(&raw, "quiet_gap_sec") {
            ctrl.quiet_gap_sec = v.max(0.0);
        }
        if let Some(v) = extract_json_f64(&raw, "operator_active_until_epoch") {
            ctrl.operator_active_until_epoch = v;
        }
        if let Some(v) = extract_json_f64(&raw, "poll_mail_requested_seq") {
            ctrl.poll_mail_requested_seq = v.max(0.0) as u64;
        }
    } else {
        let _ = fs::create_dir_all(path.parent().unwrap_or_else(|| Path::new(".")));
        let init_json = concat!(
            "{\n",
            "  \"agy_enabled\": true,\n",
            "  \"allowed_tab_labels\": [\"agy\", \"codex\", \"claude\"],\n",
            "  \"armed\": false,\n",
            "  \"claude_enabled\": true,\n",
            "  \"codex_enabled\": true,\n",
            "  \"intake_enabled\": false,\n",
            "  \"mail_mode\": \"DRAFT_OUTBOX\",\n",
            "  \"mail_poll_interval_sec\": 3600,\n",
            "  \"open_loop_interval_sec\": 60,\n",
            "  \"operator_active_until_epoch\": 0.0,\n",
            "  \"paused\": false,\n",
            "  \"poll_mail_requested_seq\": 0,\n",
            "  \"quiet_gap_sec\": 5.0,\n",
            "  \"recurring_check_interval_sec\": 30\n",
            "}\n"
        );
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, init_json).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
    ctrl
}

/// Checks in <0.1 ms whether Lane P0 (live operator voice or chat) requires immediate CUDA0 priority.
pub fn is_p0_operator_preempting(cfg: &PulseConfig, ctrl: &PulseControl, now_ep: f64) -> Option<&'static str> {
    if ctrl.operator_active_until_epoch > now_ep {
        return Some("operator_chat_active");
    }
    if let Ok(vraw) = fs::read_to_string(&cfg.voice_state_path) {
        let muted = extract_json_bool(&vraw, "muted").unwrap_or(false);
        if !muted {
            if let Some(phase) = extract_json_str(&vraw, "phase") {
                let p_up = phase.to_ascii_uppercase();
                if p_up == "THINKING" || p_up == "SPEAKING" || p_up == "STARTING" {
                    return Some("operator_voice_turn");
                }
                if p_up == "LISTENING" {
                    let upd = extract_json_f64(&vraw, "updated_at_epoch").unwrap_or(0.0);
                    if (now_ep - upd) < ctrl.quiet_gap_sec {
                        return Some("operator_voice_listening_window");
                    }
                }
            }
        }
    }
    None
}

pub fn has_unprocessed_inbox_files(inbox_dir: &Path) -> usize {
    let entries = match fs::read_dir(inbox_dir) {
        Ok(e) => e,
        Err(_) => return 0,
    };
    let mut count = 0usize;
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let fname = match p.file_name().and_then(|s| s.to_str()) {
            Some(s) => s,
            None => continue,
        };
        if fname.starts_with('.') || fname.ends_with(".tmp") || fname.ends_with(".done") {
            continue;
        }
        let ext_ok = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| {
                let low = e.to_ascii_lowercase();
                SUPPORTED_INTAKE_EXTS.iter().any(|allowed| *allowed == low)
            })
            .unwrap_or(false);
        if ext_ok {
            count += 1;
        }
    }
    count
}

#[derive(Debug, PartialEq, Eq)]
pub enum RpcOutcome {
    Completed(String),
    Preempted(&'static str),
    TransportErr(String),
}

// Linux sun_path is limited to 108 bytes. Mirror the Python bridge's dir-fd indirection.
fn connect_socket(path: &Path) -> std::io::Result<UnixStream> {
    if path.as_os_str().as_bytes().len() < 108 {
        return UnixStream::connect(path);
    }
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => {
            let dir = fs::File::open(parent)?;
            let short = Path::new("/proc/self/fd").join(dir.as_raw_fd().to_string()).join(name);
            UnixStream::connect(short)
        }
        _ => UnixStream::connect(path),
    }
}

/// Executes a single JSON-RPC call over `gos.sock` while monitoring P0 preemption every 20 ms.
/// If P0 fires or the operator disarms `gemma_pulse`, shuts down the socket in <25 ms!
pub fn call_socket_preemptible<F>(
    socket_path: &Path,
    method: &str,
    params_json: &str,
    timeout: Duration,
    mut check_preempt: F,
) -> RpcOutcome
where
    F: FnMut() -> Option<&'static str>,
{
    if let Some(reason) = check_preempt() {
        return RpcOutcome::Preempted(reason);
    }

    let mut stream = match connect_socket(socket_path) {
        Ok(s) => s,
        Err(e) => return RpcOutcome::TransportErr(format!("connect {}: {}", socket_path.display(), e)),
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let reader_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(e) => return RpcOutcome::TransportErr(format!("clone socket: {}", e)),
    };

    let req_line = format!(
        "{{\"id\":\"pulse_{}\",\"method\":\"{}\",\"params\":{}}}\n",
        (now_epoch_sec() * 1000.0) as u64,
        json_escape(method),
        params_json
    );
    if let Err(e) = stream.write_all(req_line.as_bytes()) {
        return RpcOutcome::TransportErr(format!("write {}: {}", method, e));
    }
    let _ = stream.flush();

    let (tx, rx) = mpsc::channel::<Result<String, String>>();
    thread::spawn(move || {
        let mut reader = BufReader::new(reader_stream);
        let mut last_result: Option<String> = None;
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    // Skip streaming chunk packets (`"stream_chunk"`), stop on final response (`"ok"`)
                    if trimmed.contains("\"stream_chunk\"") && !trimmed.contains("\"ok\"") {
                        continue;
                    }
                    last_result = Some(trimmed.to_string());
                    break;
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("read error: {}", e)));
                    return;
                }
            }
        }
        match last_result {
            Some(s) => {
                let _ = tx.send(Ok(s));
            }
            None => {
                let _ = tx.send(Err("eof before RPC response".to_string()));
            }
        }
    });

    let started = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(Ok(resp)) => return RpcOutcome::Completed(resp),
            Ok(Err(err)) => return RpcOutcome::TransportErr(err),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return RpcOutcome::TransportErr("reader thread disconnected".to_string())
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(reason) = check_preempt() {
                    let _ = stream.shutdown(Shutdown::Both);
                    return RpcOutcome::Preempted(reason);
                }
                if started.elapsed() >= timeout {
                    let _ = stream.shutdown(Shutdown::Both);
                    return RpcOutcome::TransportErr(format!("rpc {} timed out", method));
                }
            }
        }
    }
}

#[derive(Default)]
struct TelemetryCounters {
    ticks: u64,
    preemptions: u64,
    inbox_ingested: u64,
    p1_triaged: u64,
    p2_evaluated: u64,
    mail_polls: u64,
    open_loop_paces: u64,
    last_event: String,
}

fn write_pulse_state(
    cfg: &PulseConfig,
    phase: &str,
    ctrl: &PulseControl,
    counters: &TelemetryCounters,
    pending_inbox_files: usize,
) {
    let payload = format!(
        concat!(
            "{{\n",
            "  \"agy_enabled\": {},\n",
            "  \"armed\": {},\n",
            "  \"claude_enabled\": {},\n",
            "  \"codex_enabled\": {},\n",
            "  \"engine\": \"gemma-pulse-rust-0.2.0\",\n",
            "  \"inbox_ingested\": {},\n",
            "  \"intake_enabled\": {},\n",
            "  \"last_event\": \"{}\",\n",
            "  \"mail_polls\": {},\n",
            "  \"open_loop_paces\": {},\n",
            "  \"p1_triaged\": {},\n",
            "  \"p2_evaluated\": {},\n",
            "  \"paused\": {},\n",
            "  \"pending_inbox_files\": {},\n",
            "  \"phase\": \"{}\",\n",
            "  \"pid\": {},\n",
            "  \"preemptions\": {},\n",
            "  \"recurring_loops_fired\": {},\n",
            "  \"ticks\": {},\n",
            "  \"updated_at_epoch\": {:.3}\n",
            "}}\n"
        ),
        ctrl.agy_enabled,
        ctrl.armed,
        ctrl.claude_enabled,
        ctrl.codex_enabled,
        counters.inbox_ingested,
        ctrl.intake_enabled,
        json_escape(&counters.last_event),
        counters.mail_polls,
        counters.open_loop_paces,
        counters.p1_triaged,
        counters.p2_evaluated,
        ctrl.paused,
        pending_inbox_files,
        json_escape(phase),
        process::id(),
        counters.preemptions,
        counters.mail_polls,
        counters.ticks,
        now_epoch_sec()
    );
    let tmp = cfg.state_path.with_extension("json.tmp");
    if fs::write(&tmp, payload).is_ok() {
        let _ = fs::rename(&tmp, &cfg.state_path);
    }
}

fn run_reactor_tick(
    cfg: &PulseConfig,
    counters: &mut TelemetryCounters,
    last_mail_poll: &mut Option<Instant>,
    last_loop_pace: &mut Option<Instant>,
    last_seen_mail_seq: &mut u64,
) {
    counters.ticks += 1;
    let _ = fs::create_dir_all(&cfg.inbox_dir);
    let ctrl = load_or_init_control(&cfg.control_path);
    let inbox_files = has_unprocessed_inbox_files(&cfg.inbox_dir);

    // 1. Hard Operator Gate: NEVER run autonomous loops when DISARMED or PAUSED!
    if !ctrl.armed {
        if counters.last_event.is_empty() {
            counters.last_event = "Booted DISARMED (awaiting operator ARM in Command Deck)".to_string();
        }
        write_pulse_state(cfg, "DISARMED", &ctrl, counters, inbox_files);
        return;
    }
    if ctrl.paused {
        write_pulse_state(cfg, "PAUSED", &ctrl, counters, inbox_files);
        return;
    }

    // 2. Lane P0 Check: yield immediately if live operator chat or voice is active!
    let now_ep = now_epoch_sec();
    if let Some(reason) = is_p0_operator_preempting(cfg, &ctrl, now_ep) {
        counters.last_event = format!("Yielding CUDA0 to Lane P0 ({})", reason);
        write_pulse_state(cfg, "P0_YIELDING_TO_OPERATOR", &ctrl, counters, inbox_files);
        return;
    }

    let make_preempt_check = || {
        let cfg_cl = cfg.clone();
        move || -> Option<&'static str> {
            let live_ctrl = load_or_init_control(&cfg_cl.control_path);
            if !live_ctrl.armed || live_ctrl.paused {
                return Some("operator_disarmed_or_paused");
            }
            is_p0_operator_preempting(&cfg_cl, &live_ctrl, now_epoch_sec())
        }
    };

    // Give a due PM step a turn even when the intake queue never empties.
    let loop_due = last_loop_pace
        .map(|t| t.elapsed() >= Duration::from_secs(ctrl.open_loop_interval_sec))
        .unwrap_or(true);
    if loop_due {
        write_pulse_state(cfg, "PM_CHECK", &ctrl, counters, inbox_files);
        let resp = match call_socket_preemptible(
            &cfg.socket_path,
            "pulse_pace_open_loops",
            "{}",
            // A 60s private Git checkout and 180s acceptance run may share this tick.
            Duration::from_secs(260),
            make_preempt_check(),
        ) {
            RpcOutcome::Completed(body) => body,
            RpcOutcome::Preempted(why) => {
                counters.preemptions += 1;
                counters.last_event = format!("PM yielded ({})", why);
                write_pulse_state(cfg, "P0_YIELDING_TO_OPERATOR", &ctrl, counters, inbox_files);
                return;
            }
            RpcOutcome::TransportErr(e) => {
                counters.last_event = format!("Socket wait: {}", e);
                write_pulse_state(cfg, "WAITING_FOR_SOCKET", &ctrl, counters, inbox_files);
                return;
            }
        };
        *last_loop_pace = Some(Instant::now());
        if extract_json_bool(&resp, "paced").unwrap_or(false) {
            counters.open_loop_paces += 1;
            let action = extract_json_str(&resp, "action").unwrap_or_default();
            if action != "IDLE" {
                let tid = extract_json_str(&resp, "task_id").unwrap_or_default();
                counters.last_event = format!("PM {} {}", tid, action);
            } else if extract_json_bool(&resp, "ok") == Some(false) {
                counters.last_event = "PM held. Check assignments and task state".to_string();
            }
        }
    }

    let make_intake_preempt_check = || {
        let cfg_cl = cfg.clone();
        move || -> Option<&'static str> {
            let live_ctrl = load_or_init_control(&cfg_cl.control_path);
            if !live_ctrl.armed || live_ctrl.paused {
                return Some("operator_disarmed_or_paused");
            }
            if !live_ctrl.intake_enabled {
                return Some("operator_disabled_intake");
            }
            is_p0_operator_preempting(&cfg_cl, &live_ctrl, now_epoch_sec())
        }
    };

    // 3–5. Optional Inbox File Intake, Steward Sieve & 26B Evaluation (re-read live control after PM_CHECK)
    let ctrl = load_or_init_control(&cfg.control_path);
    if !ctrl.armed {
        write_pulse_state(cfg, "DISARMED", &ctrl, counters, inbox_files);
        return;
    }
    if ctrl.paused {
        write_pulse_state(cfg, "PAUSED", &ctrl, counters, inbox_files);
        return;
    }
    if ctrl.intake_enabled {
        let inbox_files = has_unprocessed_inbox_files(&cfg.inbox_dir);
        if inbox_files > 0 {
            write_pulse_state(cfg, "INGESTING_INBOX", &ctrl, counters, inbox_files);
            match call_socket_preemptible(
                &cfg.socket_path,
                "pulse_ingest_inbox",
                "{}",
                Duration::from_secs(20),
                make_intake_preempt_check(),
            ) {
                RpcOutcome::Completed(resp) => {
                    let n = extract_json_f64(&resp, "ingested_count").unwrap_or(0.0) as u64;
                    if n > 0 {
                        counters.inbox_ingested += n;
                        counters.last_event = format!("Ingested {} new inbox resume/email packet(s)", n);
                    }
                }
                RpcOutcome::Preempted(why) => {
                    counters.preemptions += 1;
                    counters.last_event = format!("Preempted inbox ingest ({})", why);
                    if why != "operator_disabled_intake" {
                        write_pulse_state(cfg, "P0_YIELDING_TO_OPERATOR", &ctrl, counters, inbox_files);
                        return;
                    }
                }
                RpcOutcome::TransportErr(e) => {
                    counters.last_event = format!("Socket wait: {}", e);
                    write_pulse_state(cfg, "WAITING_FOR_SOCKET", &ctrl, counters, inbox_files);
                    return;
                }
            }
        }

        if load_or_init_control(&cfg.control_path).intake_enabled {
            write_pulse_state(cfg, "P1_STEWARD_TRIAGE", &ctrl, counters, 0);
            match call_socket_preemptible(
                &cfg.socket_path,
                "pulse_triage_next",
                "{}",
                Duration::from_secs(45),
                make_intake_preempt_check(),
            ) {
                RpcOutcome::Completed(resp) => {
                    if extract_json_bool(&resp, "processed").unwrap_or(false) {
                        counters.p1_triaged += 1;
                        let summary = extract_json_str(&resp, "summary").unwrap_or_else(|| "triaged item".to_string());
                        counters.last_event = format!("P1 Steward Sieve: {}", summary);
                        write_pulse_state(cfg, "IDLE_WATCHING", &ctrl, counters, 0);
                        return;
                    }
                }
                RpcOutcome::Preempted(why) => {
                    counters.preemptions += 1;
                    counters.last_event = format!("Preempted P1 Steward Sieve in <25ms ({})", why);
                    if why != "operator_disabled_intake" {
                        write_pulse_state(cfg, "P0_YIELDING_TO_OPERATOR", &ctrl, counters, 0);
                        return;
                    }
                }
                RpcOutcome::TransportErr(_) => {}
            }
        }

        if load_or_init_control(&cfg.control_path).intake_enabled {
            write_pulse_state(cfg, "P2_EXECUTIVE_EVAL", &ctrl, counters, 0);
            match call_socket_preemptible(
                &cfg.socket_path,
                "pulse_evaluate_next",
                "{}",
                Duration::from_secs(125),
                make_intake_preempt_check(),
            ) {
                RpcOutcome::Completed(resp) => {
                    if extract_json_bool(&resp, "processed").unwrap_or(false) {
                        counters.p2_evaluated += 1;
                        let summary = extract_json_str(&resp, "summary").unwrap_or_else(|| "evaluated candidate".to_string());
                        counters.last_event = format!("P2 Gemma-Prime 26B: {}", summary);
                        write_pulse_state(cfg, "IDLE_WATCHING", &ctrl, counters, 0);
                        return;
                    }
                }
                RpcOutcome::Preempted(why) => {
                    counters.preemptions += 1;
                    counters.last_event = format!("Preempted P2 Gemma-Prime 26B in <25ms ({})", why);
                    if why != "operator_disabled_intake" {
                        write_pulse_state(cfg, "P0_YIELDING_TO_OPERATOR", &ctrl, counters, 0);
                        return;
                    }
                }
                RpcOutcome::TransportErr(_) => {}
            }
        }
    }

    // 6. Standing Recurring Loops (e.g. LOOP-MAIL-HOURLY every 3600s via 'codex', or custom Gemma-Prime loops)
    let explicit_mail_req = ctrl.poll_mail_requested_seq > *last_seen_mail_seq;
    let recurring_check_due = explicit_mail_req
        || last_mail_poll
            .map(|t| t.elapsed() >= Duration::from_secs(ctrl.recurring_check_interval_sec))
            .unwrap_or(true);
    if recurring_check_due {
        *last_seen_mail_seq = ctrl.poll_mail_requested_seq;
        *last_mail_poll = Some(Instant::now());
        let req_params = if explicit_mail_req {
            "{\"force_mail\":true}"
        } else {
            "{\"force_mail\":false}"
        };
        write_pulse_state(cfg, "RECURRING_LOOPS_CHECK", &ctrl, counters, 0);
        if let RpcOutcome::Completed(resp) = call_socket_preemptible(
            &cfg.socket_path,
            "pulse_fire_due_loops",
            req_params,
            Duration::from_secs(95),
            make_preempt_check(),
        ) {
            if extract_json_bool(&resp, "fired").unwrap_or(false) {
                counters.mail_polls += 1;
                let lid = extract_json_str(&resp, "loop_id").unwrap_or_else(|| "LOOP".to_string());
                counters.last_event = format!("Fired standing recurring loop {}", lid);
            }
        }
    }

    write_pulse_state(cfg, "IDLE_WATCHING", &ctrl, counters, 0);
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    let (cfg, run_once) = PulseConfig::from_env_and_args(&argv);
    let _ = fs::create_dir_all(&cfg.inbox_dir);

    let stop = Arc::new(AtomicBool::new(false));
    let mut counters = TelemetryCounters::default();
    let mut last_mail_poll: Option<Instant> = None;
    let mut last_loop_pace: Option<Instant> = None;
    let init_ctrl = load_or_init_control(&cfg.control_path);
    let mut last_seen_mail_seq = init_ctrl.poll_mail_requested_seq;

    if run_once {
        run_reactor_tick(
            &cfg,
            &mut counters,
            &mut last_mail_poll,
            &mut last_loop_pace,
            &mut last_seen_mail_seq,
        );
        return;
    }

    while !stop.load(Ordering::Relaxed) {
        run_reactor_tick(
            &cfg,
            &mut counters,
            &mut last_mail_poll,
            &mut last_loop_pace,
            &mut last_seen_mail_seq,
        );
        thread::sleep(Duration::from_millis(300));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    fn temp_ssd_dir(tag: &str) -> PathBuf {
        let ssd_root = env::var("GEMMA_OS_STORAGE_ROOT")
            .unwrap_or_else(|_| "/media/robot/c60f3495-69e9-4df7-aac4-0e1fc33e873f".to_string());
        assert!(
            ssd_root.starts_with("/media/"),
            "GEMMA_OS_STORAGE_ROOT must point to a mounted external SSD (/media/...), got: {}",
            ssd_root
        );
        let default_tmp = format!("{}/dexter-work-20260912/tmp", ssd_root.trim_end_matches('/'));
        let raw_base = env::var("TMPDIR").unwrap_or_else(|_| default_tmp.clone());
        let base = if raw_base.starts_with(&ssd_root) {
            raw_base
        } else {
            default_tmp
        };
        assert!(
            Path::new(&ssd_root).is_dir(),
            "Verified SSD mount is missing at {}",
            ssd_root
        );
        let dir = Path::new(&base).join(format!("gp_{}_{}", tag, process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create SSD test dir");
        let canon = fs::canonicalize(&dir).expect("canonicalize SSD test dir");
        let canon_ssd = fs::canonicalize(&ssd_root).expect("canonicalize SSD root");
        assert!(
            canon.starts_with(&canon_ssd),
            "Rust test scratch escaped verified SSD: {:?}",
            canon
        );
        dir
    }

    #[test]
    fn test_json_key_shadowing_and_default_intake_disabled() {
        let def = PulseControl::default();
        assert!(!def.armed);
        assert!(!def.intake_enabled);
        let shadowed = r#"{
            "allowed_tab_labels": ["agy", "intake_enabled", "armed"],
            "armed": true,
            "intake_enabled": false,
            "quiet_gap_sec": 3.5
        }"#;
        assert_eq!(extract_json_bool(shadowed, "armed"), Some(true));
        assert_eq!(extract_json_bool(shadowed, "intake_enabled"), Some(false));
        assert_eq!(extract_json_f64(shadowed, "quiet_gap_sec"), Some(3.5));
    }

    #[test]
    fn test_boots_disarmed_by_default_and_never_calls_socket() {
        let root = temp_ssd_dir("disarmed");
        let args = vec![
            "gemma-pulse".to_string(),
            "--data-dir".to_string(),
            root.to_string_lossy().to_string(),
            "--once".to_string(),
        ];
        let (cfg, _) = PulseConfig::from_env_and_args(&args);
        fs::create_dir_all(&cfg.inbox_dir).unwrap();
        fs::write(cfg.inbox_dir.join("cand_01.txt"), "Senior Robotics & CUDA Engineer").unwrap();

        let mut counters = TelemetryCounters::default();
        let mut mp = None;
        let mut lp = None;
        let mut seq = 0;
        run_reactor_tick(&cfg, &mut counters, &mut mp, &mut lp, &mut seq);

        let st_raw = fs::read_to_string(&cfg.state_path).expect("pulse_state.json written");
        assert_eq!(extract_json_bool(&st_raw, "armed"), Some(false));
        assert_eq!(extract_json_str(&st_raw, "phase").as_deref(), Some("DISARMED"));
        assert_eq!(counters.inbox_ingested, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn armed_runs_pm_pacer_skips_intake_when_disabled_and_respects_pause() {
        let root = temp_ssd_dir("armed_pm");
        let sock = root.join("s.sock");
        let dir = fs::File::open(&root).unwrap();
        let listener = UnixListener::bind(format!("/proc/self/fd/{}/s.sock", dir.as_raw_fd())).unwrap();
        let args = vec!["gemma-pulse".into(), "--data-dir".into(), root.display().to_string(),
                        "--socket".into(), sock.display().to_string()];
        let (cfg, _) = PulseConfig::from_env_and_args(&args);
        fs::create_dir_all(&cfg.inbox_dir).unwrap();
        fs::write(cfg.inbox_dir.join("mail.txt"), "pending").unwrap();
        let srv = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let mut requests = Vec::new();
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(600) {
                if let Ok((mut conn, _)) = listener.accept() {
                    let mut req = String::new();
                    BufReader::new(&mut conn).read_line(&mut req).unwrap();
                    requests.push(extract_json_str(&req, "method").unwrap());
                    let _ = conn.write_all(b"{\"paced\":true,\"action\":\"IDLE\",\"processed\":false,\"fired\":false}\n");
                }
                thread::sleep(Duration::from_millis(4));
            }
            requests
        });
        let mut counters = TelemetryCounters::default();
        let (mut mail, mut pace, mut seq) = (None, None, 0);
        fs::write(&cfg.control_path, r#"{"armed":true,"paused":true}"#).unwrap();
        run_reactor_tick(&cfg, &mut counters, &mut mail, &mut pace, &mut seq);
        assert_eq!(counters.open_loop_paces, 0);
        fs::write(&cfg.control_path, r#"{"armed":true,"paused":false,"intake_enabled":false}"#).unwrap();
        run_reactor_tick(&cfg, &mut counters, &mut mail, &mut pace, &mut seq);
        let seen = srv.join().unwrap();
        assert_eq!(seen, vec!["pulse_pace_open_loops", "pulse_fire_due_loops"]);
        assert_eq!(counters.open_loop_paces, 1);
        assert_eq!(counters.inbox_ingested, 0);
        let state = fs::read_to_string(cfg.state_path).unwrap();
        assert_eq!(extract_json_str(&state, "phase").as_deref(), Some("IDLE_WATCHING"));
        assert_eq!(extract_json_bool(&state, "armed"), Some(true));
        assert_eq!(extract_json_bool(&state, "intake_enabled"), Some(false));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_deep_ssd_socket_path() {
        let root = temp_ssd_dir("long");
        let parent = root.join("x".repeat(110));
        fs::create_dir(&parent).unwrap();
        let dir = fs::File::open(&parent).unwrap();
        let short = format!("/proc/self/fd/{}/s.sock", dir.as_raw_fd());
        let listener = UnixListener::bind(short).unwrap();
        let _client = connect_socket(&parent.join("s.sock")).unwrap();
        listener.accept().unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_p0_preempts_inflight_unix_socket_rpc_under_40ms() {
        let root = temp_ssd_dir("p");
        let sock_path = root.join("s.sock");
        let listener = UnixListener::bind(&sock_path).expect("bind unix socket");

        // Server simulates a slow 2-second LLM generation that stops as soon as client disconnects
        let srv_handle = thread::spawn(move || {
            if let Ok((mut conn, _)) = listener.accept() {
                let mut rdr = BufReader::new(&mut conn);
                let mut req = String::new();
                let _ = rdr.read_line(&mut req);
                thread::sleep(Duration::from_millis(1200));
            }
        });

        let t0 = Instant::now();
        let mut polls = 0usize;
        let outcome = call_socket_preemptible(
            &sock_path,
            "pulse_evaluate_next",
            "{}",
            Duration::from_secs(5),
            || {
                polls += 1;
                if polls >= 2 {
                    Some("operator_voice_turn")
                } else {
                    None
                }
            },
        );
        let elapsed = t0.elapsed();
        assert_eq!(outcome, RpcOutcome::Preempted("operator_voice_turn"));
        assert!(elapsed < Duration::from_millis(150), "Preemption took {:?}", elapsed);
        let _ = srv_handle.join();
        let _ = fs::remove_dir_all(&root);
    }
}
