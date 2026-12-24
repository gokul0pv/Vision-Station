//! Runs a package, a job's folder or a model's folder on one picture, without
//! windows. Ends with 0 when the part is good, 1 when not or when it could
//! not be inspected, 2 when the command is wrong.
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use vs_engine::{imio, py, PyErr, PyResult};

const USAGE: &str = "usage: vision-run [-h] [--job JOB] [--save SAVE] [--show] [--json]
                  package image";
const HELP: &str = "\nRun a Vision Station package on an image.\n
positional arguments:
  package      .vsp package, or an application folder
  image        image file to inspect\n
options:
  -h, --help   show this help message and exit
  --job JOB    job name or id (needed when there are several)
  --save SAVE  write the annotated image here
  --show       show the annotated image
  --json       print the full result as JSON";

#[derive(Default)]
struct Args {
    plain: Vec<String>,
    job: Option<String>,
    save: Option<String>,
    show: bool,
    json: bool,
}
const OPTIONS: [&str; 6] = ["-h", "--help", "--job", "--save", "--show", "--json"];

/// Text that starts with a dash and yet is no option: a dash alone, a
/// negative number, anything with a space in it.
fn plain(s: &str) -> bool {
    let number = |s: &str| {
        let (whole, part) = s.split_once('.').unwrap_or((s, "0"));
        whole.chars().chain(part.chars()).all(|c| c.is_ascii_digit()) && !part.is_empty() && (s.contains('.') || !whole.is_empty())
    };
    let known = |s: &str| !matches!(option(s.split('=').next().unwrap_or(s)), Ok(None));
    !s.starts_with('-') || s == "-" || number(&s[1..]) || (s.contains(' ') && !known(s))
}
/// The option meant: its name, or a beginning that only one long one has.
fn option(name: &str) -> Result<Option<&'static str>, String> {
    if let Some(o) = OPTIONS.iter().find(|o| **o == name) {
        return Ok(Some(o));
    }
    let like: Vec<&str> = OPTIONS.into_iter().filter(|o| name.starts_with("--") && o.starts_with(name)).collect();
    match like[..] {
        [] => Ok(None),
        [one] => Ok(Some(one)),
        _ => Err(format!("ambiguous option: {name} could match {}", like.join(", "))),
    }
}
/// As Python's argparse takes them, its words included.
fn parse(from: impl Iterator<Item = String>) -> Result<Args, String> {
    let (mut a, mut from, mut only_plain, mut unknown) = (Args::default(), from.peekable(), false, vec![]);
    while let Some(s) = from.next() {
        if !only_plain && s == "--" {
            only_plain = true;
            continue;
        }
        if only_plain || plain(&s) {
            if a.plain.len() < 2 { a.plain.push(s) } else { unknown.push(s) }
            continue;
        }
        let (name, given) = s.split_once('=').map_or((s.as_str(), None), |(n, v)| (n, Some(v.to_string())));
        let Some(name) = option(name)? else {
            unknown.push(s);
            continue;
        };
        match name {
            "--job" | "--save" => {
                let v = given.or_else(|| from.next_if(|v| plain(v))).ok_or(format!("argument {name}: expected one argument"))?;
                *(if name == "--job" { &mut a.job } else { &mut a.save }) = Some(v);
            }
            _ if given.is_some() => {
                let name = if name.starts_with("-h") || name == "--help" { "-h/--help" } else { name };
                return Err(format!("argument {name}: ignored explicit argument {}", py::quoted(&given.unwrap_or_default())));
            }
            "--show" => a.show = true,
            "--json" => a.json = true,
            _ => {
                println!("{USAGE}\n{HELP}");
                std::process::exit(0);
            }
        }
    }
    let missing = ["package", "image"][a.plain.len()..].join(", ");
    if !missing.is_empty() {
        return Err(format!("the following arguments are required: {missing}"));
    }
    if !unknown.is_empty() {
        return Err(format!("unrecognized arguments: {}", unknown.join(" ")));
    }
    Ok(a)
}
/// In the program this PC shows pictures with.
fn show(p: &Path) -> PyResult<()> {
    let program = if cfg!(windows) { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let p = std::path::absolute(p).unwrap_or(p.into());
    vs_os::quiet(program).arg(&p).spawn().map(|_| ()).map_err(|e| PyErr::new("OSError", format!("{program}: {e}")))
}
fn run(a: &Args) -> PyResult<bool> {
    let app = vs_package::load(Path::new(&a.plain[0]))?;
    let r = app.run_file(Path::new(&a.plain[1]), a.job.as_deref())?;
    if a.json {
        println!("{}", vs_core::pyjson::dumps(&r.raw, Some(2)));
    } else {
        println!("{}: {}  ({:.0} ms)", r.job_name, r.verdict(), r.total_ms());
        for t in r.tools() {
            let word = |k: &str| t.get(k).filter(|v| !v.is_null()).map_or(String::new(), |v: &Value| py::str_of(v));
            println!("  {:<24} {:<5} {}", word("tool_id"), word("status"), word("message"));
        }
    }
    if a.save.is_none() && !a.show {
        return Ok(r.passed());
    }
    let at = a.save.as_ref().map_or_else(|| std::env::temp_dir().join(format!("vision-run-{}.png", std::process::id())), PathBuf::from);
    if !imio::imwrite(&at, &r.annotated(&Default::default())?, &[], None) {
        return Err(PyErr::new("OSError", format!("could not write {}", at.display())));
    }
    if a.show {
        show(&at)?;
    }
    Ok(r.passed())
}
fn main() -> ExitCode {
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{USAGE}\nvision-run: error: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&a) {
        Ok(good) => ExitCode::from(!good as u8),
        Err(e) => {
            eprintln!("vision-run: {}", e.msg);
            ExitCode::FAILURE
        }
    }
}
