//! Lightweight zero-external-crate raw-mode terminal UI primitives using
//! `libc` termios + ANSI escape sequences. Always restores terminal state on
//! drop (including errors).

use std::io::{self, Write};
use std::os::fd::AsRawFd;

/// Return true if both stdin and stdout are attached to an interactive TTY.
pub fn is_interactive_tty() -> bool {
    unsafe {
        libc::isatty(io::stdin().as_raw_fd()) == 1 && libc::isatty(io::stdout().as_raw_fd()) == 1
    }
}

/// Current terminal dimensions `(cols, rows)` with safe defaults.
pub fn terminal_size() -> (usize, usize) {
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(io::stdout().as_raw_fd(), libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (100, 32)
}

/// ANSI color palette respecting `NO_COLOR`.
#[derive(Clone, Copy)]
pub struct Palette {
    pub color: bool,
}

impl Palette {
    pub fn detect() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some();
        Self { color: !no_color }
    }

    pub fn wrap(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{}m{}\x1b[0m", code, text)
        } else {
            text.to_string()
        }
    }

    pub fn dim(&self, s: &str) -> String { self.wrap("90", s) }
    pub fn accent(&self, s: &str) -> String { self.wrap("1;38;5;214", s) }
    pub fn cyan(&self, s: &str) -> String { self.wrap("36", s) }
    pub fn bold_cyan(&self, s: &str) -> String { self.wrap("1;36", s) }
    pub fn green(&self, s: &str) -> String { self.wrap("32", s) }
    pub fn bold_green(&self, s: &str) -> String { self.wrap("1;32", s) }
    pub fn yellow(&self, s: &str) -> String { self.wrap("33", s) }
    pub fn red(&self, s: &str) -> String { self.wrap("31", s) }
    pub fn bold_white(&self, s: &str) -> String { self.wrap("1;97", s) }
}

/// RAII guard for raw mode + alternate screen + hidden cursor.
pub struct TermGuard {
    orig: libc::termios,
    fd: i32,
    active: bool,
}

impl TermGuard {
    pub fn enter() -> Result<Self, String> {
        let fd = io::stdin().as_raw_fd();
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut orig) } != 0 {
            return Err("failed to read terminal attributes (is stdin a TTY?)".to_string());
        }
        let mut raw = orig;
        // Raw-ish input: disable canonical line buffering, echo, and ISIG so
        // we handle Ctrl-C cleanly via `Key::CtrlC` and restore termios safely.
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;

        if unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, &raw) } != 0 {
            return Err("failed to enter raw terminal mode".to_string());
        }

        // Enter alternate screen buffer & hide cursor.
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();

        Ok(Self {
            orig,
            fd,
            active: true,
        })
    }

    pub fn show_cursor(&self) {
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?25h");
        let _ = out.flush();
    }

    pub fn hide_cursor(&self) {
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?25l");
        let _ = out.flush();
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        if self.active {
            let mut out = io::stdout();
            let _ = write!(out, "\x1b[0m\x1b[?25h\x1b[?1049l");
            let _ = out.flush();
            unsafe {
                let _ = libc::tcsetattr(self.fd, libc::TCSAFLUSH, &self.orig);
            }
            self.active = false;
        }
    }
}

/// Decoded keyboard event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Esc,
    Backspace,
    Tab,
    CtrlC,
    CtrlU,
    Char(char),
}

fn read_raw_byte(fd: i32) -> io::Result<u8> {
    let mut b = 0u8;
    loop {
        let rc = unsafe { libc::read(fd, &mut b as *mut u8 as *mut libc::c_void, 1) };
        if rc == 1 {
            return Ok(b);
        }
        if rc == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF on stdin"));
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Read one keypress from raw stdin using unbuffered `libc::read` + `libc::poll`
/// so multi-byte ANSI arrow/CSI sequences are never split by Rust's `Stdin` buffer.
pub fn read_key() -> io::Result<Key> {
    let fd = io::stdin().as_raw_fd();
    let first = read_raw_byte(fd)?;
    match first {
        3 => Ok(Key::CtrlC),
        21 => Ok(Key::CtrlU),
        b'\r' | b'\n' => Ok(Key::Enter),
        b'\t' => Ok(Key::Tab),
        127 | 8 => Ok(Key::Backspace),
        27 => {
            // Check briefly if another byte follows (escape sequence vs bare Esc).
            if has_pending_input(fd, 25) {
                if let Ok(b1) = read_raw_byte(fd) {
                    if (b1 == b'[' || b1 == b'O') && has_pending_input(fd, 25) {
                        if let Ok(b2) = read_raw_byte(fd) {
                            return Ok(match b2 {
                                b'A' => Key::Up,
                                b'B' => Key::Down,
                                b'C' => Key::Right,
                                b'D' => Key::Left,
                                _ => Key::Esc,
                            });
                        }
                    }
                }
            }
            Ok(Key::Esc)
        }
        first => {
            // Decode UTF-8 scalar if multi-byte.
            let width = if first < 0x80 {
                1
            } else if first & 0xE0 == 0xC0 {
                2
            } else if first & 0xF0 == 0xE0 {
                3
            } else if first & 0xF8 == 0xF0 {
                4
            } else {
                1
            };
            let mut buf = [0u8; 4];
            buf[0] = first;
            for i in 1..width {
                if let Ok(next_b) = read_raw_byte(fd) {
                    buf[i] = next_b;
                }
            }
            let s = std::str::from_utf8(&buf[..width]).unwrap_or("");
            if let Some(ch) = s.chars().next() {
                Ok(Key::Char(ch))
            } else {
                Ok(Key::Esc)
            }
        }
    }
}

fn has_pending_input(fd: i32, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    rc > 0 && (pfd.revents & libc::POLLIN) != 0
}

/// Truncate a string cleanly to at most `max_chars` Unicode characters with `…`.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Clear screen & move cursor home, then write the rendered frame in one flush.
pub fn draw_frame(frame: &str) {
    let mut out = io::stdout();
    let _ = write!(out, "\x1b[H\x1b[2J{}", frame);
    let _ = out.flush();
}

/// Interactive single-line text input modal rendered inside the TUI frame.
/// Returns `Some(text)` on Enter, `None` on Esc/Ctrl-C.
pub fn prompt_inline_text(
    term: &TermGuard,
    pal: &Palette,
    header: &str,
    title: &str,
    hint: &str,
    initial: &str,
    error_msg: Option<&str>,
) -> io::Result<Option<String>> {
    let mut buf = initial.to_string();
    term.show_cursor();
    let result = loop {
        let (cols, _) = terminal_size();
        let w = cols.clamp(60, 108);
        let mut frame = String::new();
        frame.push_str(header);
        frame.push_str("\r\n");
        frame.push_str(&format!("  {}\r\n", pal.bold_white(title)));
        if !hint.is_empty() {
            frame.push_str(&format!("  {}\r\n", pal.dim(&truncate_chars(hint, w - 4))));
        }
        frame.push_str("\r\n");
        let rule = "─".repeat(w.saturating_sub(6));
        frame.push_str(&format!("  {}\r\n", pal.dim(&format!("┌{}┐", rule))));
        let display_val = truncate_chars(&buf, w.saturating_sub(12));
        frame.push_str(&format!("  {} {} ", pal.dim("│"), pal.accent("›")));
        frame.push_str(&display_val);
        frame.push_str("\r\n");
        frame.push_str(&format!("  {}\r\n", pal.dim(&format!("└{}┘", rule))));
        if let Some(err) = error_msg {
            frame.push_str(&format!("\r\n  {}\r\n", pal.red(err)));
        }
        frame.push_str(&format!(
            "\r\n  {}\r\n",
            pal.dim("Enter confirm · Ctrl-U clear · Esc cancel")
        ));

        draw_frame(&frame);
        match read_key()? {
            Key::Enter => break Ok(Some(buf)),
            Key::Esc | Key::CtrlC => break Ok(None),
            Key::CtrlU => buf.clear(),
            Key::Backspace => {
                buf.pop();
            }
            Key::Char(c) if !c.is_control() => buf.push(c),
            _ => {}
        }
    };
    term.hide_cursor();
    result
}
