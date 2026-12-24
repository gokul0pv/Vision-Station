//! The editors' own dialogs: where the first picture comes from, a job's
//! image source, terminals to add, the check picker, posted items.
use crate::show::{model, words};
use crate::ui::*;
use crate::{guide, with_main};
use serde_json::json;
use slint::{ComponentHandle, Model, Window};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;
use vs_core::terminals;
use vs_station::source::{ImageSource, Mode};
use vs_station::words::find;
use vs_station::{recipe, Controller};
use vs_ui::window::{close_modal, open_modal};

/// Opens a dialog whose x and Escape are `cancel`.
fn open<T: ComponentHandle + 'static>(owner: Option<&Window>, ui: &T, cancel: impl Fn(&T) + 'static) {
    let weak = ui.as_weak();
    open_modal(owner, ui, move || {
        if let Some(ui) = weak.upgrade() {
            cancel(&ui);
        }
        false
    });
}

pub const ADVANCED_NOTE: &str = "Take one reference picture as usual, then mark everything to inspect: parts that must be present (Find parts) and text to verify or read (Find text). Then choose Run \u{25BE} Model teaching run: Vision Station takes %d more pictures of the good part, adds them to every check's good pictures and trains the job's own AI model on the graphics card - a few minutes, with a window showing how far it is. A normal Run only inspects.";

/// ReferenceSourceDialog: "camera", "file" or "" (cancelled).
pub fn choose_source(owner: Option<&Window>, title: &str, advanced: bool, done: impl Fn(&str) + 'static) -> Option<SourceChoiceWindow> {
    let ui = SourceChoiceWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    ui.set_name(title.into());
    if advanced {
        ui.set_advanced_note(ADVANCED_NOTE.replace("%d", &vs_engine::training::PICTURES.to_string()).into());
    }
    let weak = ui.as_weak();
    ui.on_chosen(move |what| {
        if let Some(ui) = weak.upgrade() {
            close_modal(&ui);
        }
        done(&what);
    });
    open(owner, &ui, |ui| ui.invoke_chosen("".into()));
    Some(ui)
}

/// ImageSourceDialog: where a job's pictures come from, saved with the job.
pub fn image_source(c: &Controller, pid: &str, owner: &Window) -> Option<Box<dyn Any>> {
    let job = c.job(pid)?;
    let src = ImageSource::from_spec(Some(&job.source));
    let ui = ImageSourceWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    ui.set_name((&job.name).into());
    ui.set_mode(match src.mode { Mode::Reference => 0, Mode::Files => 1, Mode::Folder => 2, Mode::Camera => 3 });
    let files: Rc<RefCell<Vec<String>>> = Rc::default();
    if src.mode == Mode::Files {
        *files.borrow_mut() = src.files.iter().map(|f| f.to_string_lossy().into_owned()).collect();
    }
    let put = { let (ui, files) = (ui.as_weak(), files.clone()); move || if let Some(ui) = ui.upgrade() {
        ui.set_files(model(files.borrow().iter().map(|f| ListRow { text: f.into(), tip: f.into(), ..Default::default() }).collect()));
    } };
    put();
    ui.set_folder((&src.folder).into());
    ui.set_consume(src.mode == Mode::Folder && src.consume);
    ui.set_feed(src.fed_by_camera());
    ui.set_camera(src.camera_index as i32);
    let weak = ui.as_weak();
    ui.on_add_files({ let (files, put) = (files.clone(), put.clone()); move || {
        let Some(ui) = weak.upgrade() else { return };
        let (weak, files, put) = (ui.as_weak(), files.clone(), put.clone());
        vs_ui::files::ask_open_many(Some(ui.window()), "Images", Path::new(""), crate::job::PICTURES, move |more| if let (Some(ui), false) = (weak.upgrade(), more.is_empty()) {
            files.borrow_mut().extend(more.iter().map(|p| p.to_string_lossy().into_owned()));
            put();
            ui.set_mode(1);
        });
    } });
    ui.on_clear_files({ let files = files.clone(); move || {
        files.borrow_mut().clear();
        put();
    } });
    let weak = ui.as_weak();
    ui.on_browse(move || if let Some(ui) = weak.upgrade() {
        let weak = ui.as_weak();
        vs_ui::files::ask_folder(Some(ui.window()), "Folder of part images", Path::new(ui.get_folder().as_str()), move |d| if let (Some(ui), Some(d)) = (weak.upgrade(), d) {
            ui.set_folder(d.to_string_lossy().as_ref().into());
            ui.set_mode(2);
        });
    });
    let weak = ui.as_weak();
    ui.on_live(move || if let Some(ui) = weak.upgrade() {
        vs_shell::windows().show_live_camera(Some(ui.get_camera().max(0) as usize));
    });
    let (c, pid, weak) = (c.clone(), pid.to_string(), ui.as_weak());
    ui.on_done(move |ok| if let Some(ui) = weak.upgrade() {
        let camera = ui.get_camera();
        let folder = ui.get_folder();
        let source = match ui.get_mode() {
            1 => json!({"mode": "files", "paths": *files.borrow(), "folder": "", "camera": camera}),
            2 => json!({"mode": "folder", "paths": [], "folder": vs_core::py::strip(&folder), "camera": camera,
                        "consume": ui.get_consume(), "camera_feed": ui.get_feed()}),
            3 => json!({"mode": "camera", "paths": [], "folder": "", "camera": camera}),
            _ => json!({"mode": "reference", "paths": [], "folder": "", "camera": camera}),
        };
        if !ok || c.set_source(&pid, &source, true) {
            close_modal(&ui);
        }
    });
    open(Some(owner), &ui, |ui| ui.invoke_done(false));
    Some(Box::new(ui))
}

pub const NO_SOURCE: &str = "No earlier tool has produced a number yet - run the job once, or move this tool after the one it should read.";
/// MemberBrowser: one of a check's settings becomes an input, driven by an
/// earlier check's number. Stands beside the editor: the job can be run
/// meanwhile, for the numbers.
pub fn terminals(c: &Controller, pid: &str, tid: &str, _owner: &Window) -> Option<Box<dyn Any>> {
    let ui = TerminalsWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    let job = c.job(pid)?;
    let keys = terminals::linkable_params(find(recipe::tools_of(&job.spec), tid)?);
    ui.set_name(tid.into());
    ui.set_settings(model(keys.iter().map(|(k, label)| ListRow { text: format!("{label}   ({k})").into(), ..Default::default() }).collect()));
    ui.set_setting(if keys.is_empty() { -1 } else { 0 });
    let from: Rc<RefCell<Vec<(String, String)>>> = Rc::default();
    let fill = { let (c, pid, tid, keys, from, ui) = (c.clone(), pid.to_string(), tid.to_string(), keys.clone(), from.clone(), ui.as_weak()); move |i: i32| {
        let (Some(ui), Some((key, _))) = (ui.upgrade(), keys.get(i.max(0) as usize)) else { return };
        let Some(job) = c.job(&pid) else { return };
        let all = terminals::compatible_sources(recipe::tools_of(&job.spec), &tid, key, Some(&crate::tree::by_id(job.last.as_deref())));
        ui.set_sources(words(all.iter().map(|(id, out)| format!("{id}.{out}"))));
        ui.set_source(if all.is_empty() { -1 } else { 0 });
        ui.set_words(if all.is_empty() { NO_SOURCE } else { "" }.into());
        *from.borrow_mut() = all;
    } };
    fill(0);
    ui.on_setting_chosen(fill);
    let (c, pid, tid, weak) = (c.clone(), pid.to_string(), tid.to_string(), ui.as_weak());
    ui.on_add(move || {
        let Some(ui) = weak.upgrade() else { return };
        let at = |i: i32| usize::try_from(i).ok();
        let (Some((key, _)), Some((id, out))) = (at(ui.get_setting()).and_then(|i| keys.get(i)), at(ui.get_source()).and_then(|i| from.borrow().get(i).cloned())) else { return };
        // why not is said by the station, in the editor's status bar
        if c.link(&pid, (&tid, key), (&id, &out)) {
            ui.set_words(format!("Linked {key} <- {id}.{out}").into());
        }
    });
    let weak = ui.as_weak();
    ui.on_done(move || if let Some(ui) = weak.upgrade() {
        let _ = ui.hide();
    });
    vs_ui::window::show(&ui, &serde_json::Value::Null);
    Some(Box::new(ui))
}

const COLUMNS: usize = 3;
/// CheckPicker: "What do you want to check?" Every check under the question it
/// answers; `done` gets the one chosen.
pub fn pick_check(owner: Option<&Window>, advanced: bool, done: impl Fn(&str) + 'static) -> Option<Box<dyn Any>> {
    let ui = CheckPickWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    ui.set_advanced(advanced);
    let weak = ui.as_weak();
    let fill = move || if let Some(ui) = weak.upgrade() {
        let all = guide::questions(&ui.get_words(), ui.get_advanced());
        ui.set_questions(model(all.iter().map(|q| {
            let rows = q.cards.chunks(COLUMNS).map(|r| {
                let mut r: Vec<PickCard> = r.iter().map(|c| PickCard { ty: (&c.ty).into(), name: (&c.name).into(), why: (&c.why).into() }).collect();
                r.resize(COLUMNS, PickCard::default());
                model(r)
            }).collect();
            PickQuestion { ask: (&q.ask).into(), about: (&q.about).into(), rows: model(rows) }
        }).collect()));
    };
    fill();
    ui.on_filter(fill);
    let weak = ui.as_weak();
    ui.on_first(move || if let Some(ui) = weak.upgrade() {
        let typed = ui.get_words();
        if let Some(ty) = guide::first(&guide::questions(&typed, ui.get_advanced()), &typed) {
            ui.invoke_chosen(ty.into());
        }
    });
    let weak = ui.as_weak();
    ui.on_chosen(move |ty| {
        if let Some(ui) = weak.upgrade() {
            close_modal(&ui);
        }
        if !ty.is_empty() {
            done(&ty);
        }
    });
    open(owner, &ui, |ui| ui.invoke_chosen("".into()));
    Some(Box::new(ui))
}

/// PostedItemsDialog: result values as columns of the results queue.
pub fn posted(c: &Controller) -> Option<PostedWindow> {
    #[derive(Clone, Default)]
    struct Row {
        /// "" for a job or a check; else what is posted
        item: String,
        text: String,
        value: String,
        ticked: bool,
        depth: i32,
    }
    let mut all: Vec<Row> = vec![];
    let mut open_rows = HashSet::new();
    for (job, tools) in c.postable() {
        open_rows.insert(all.len());
        all.push(Row { text: job, ..Default::default() });
        for (id, values) in tools {
            // open where something is chosen already, so that it can be seen
            if values.iter().any(|v| v.posted) {
                open_rows.insert(all.len());
            }
            all.push(Row { text: id, depth: 1, ..Default::default() });
            all.extend(values.into_iter().map(|v| Row { item: v.item, text: v.name, value: v.value, ticked: v.posted, depth: 2 }));
        }
    }
    let ui = PostedWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    let state = Rc::new(RefCell::new((all, open_rows, Vec::<usize>::new())));
    let put = { let (ui, state) = (ui.as_weak(), state.clone()); move || {
        let Some(ui) = ui.upgrade() else { return };
        let (all, open, seen) = &mut *state.borrow_mut();
        seen.clear();
        let mut rows = vec![];
        let mut hidden = i32::MAX; // rows deeper than this are under a closed one
        for (i, r) in all.iter().enumerate() {
            if r.depth > hidden {
                continue;
            }
            hidden = if open.contains(&i) || !r.item.is_empty() { i32::MAX } else { r.depth };
            seen.push(i);
            rows.push(TreeRow {
                text: (&r.text).into(), depth: r.depth, parent: all.get(i + 1).is_some_and(|n| n.depth > r.depth), open: open.contains(&i),
                check: if r.item.is_empty() { 0 } else if r.ticked { 2 } else { 1 },
                cells: model(vec![Cell { text: (&r.value).into(), ..Default::default() }]), ..Default::default()
            });
        }
        let old = ui.get_rows();
        if old.row_count() == rows.len() && old.row_count() > 0 {
            rows.into_iter().enumerate().for_each(|(i, r)| old.set_row_data(i, r));
        } else {
            ui.set_rows(model(rows));
        }
    } };
    put();
    ui.on_toggled({ let (state, put) = (state.clone(), put.clone()); move |i| {
        {
            let (_, open, seen) = &mut *state.borrow_mut();
            let Some(&at) = seen.get(i.max(0) as usize) else { return };
            if !open.remove(&at) {
                open.insert(at);
            }
        }
        put();
    } });
    ui.on_ticked({ let state = state.clone(); move |i| {
        {
            let (all, _, seen) = &mut *state.borrow_mut();
            if let Some(r) = seen.get(i.max(0) as usize).and_then(|&at| all.get_mut(at)) {
                r.ticked = !r.ticked;
            }
        }
        put();
    } });
    let (c, weak) = (c.clone(), ui.as_weak());
    ui.on_done(move |ok| {
        let Some(ui) = weak.upgrade() else { return };
        close_modal(&ui);
        if ok {
            let items = state.borrow().0.iter().filter(|r| r.ticked).map(|r| r.item.clone()).collect();
            if let Err(why) = c.set_posted(items) {
                with_main(|w| vs_ui::dialogs::message(w, vs_ui::dialogs::Kind::Warning, "Configure Posted Items", &why, || ()));
            }
        }
    });
    with_main(|w| open(w, &ui, |ui| ui.invoke_done(false)));
    Some(ui)
}
