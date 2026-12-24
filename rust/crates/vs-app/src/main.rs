// packaged: no console of its own; what it prints goes to the one it was started from
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    vs_app::leave(vs_app::run(&args));
}
