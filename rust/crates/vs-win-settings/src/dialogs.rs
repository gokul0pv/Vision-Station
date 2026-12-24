//! The two small windows: Barcode check and Communication.
use crate::pages::{put, BarcodePage, Edit};
use crate::state::{barcode as kept, comms};
use crate::ui::{BarcodeWindow, CommunicationWindow};
use crate::view::Models;
use crate::window::Outside;
use crate::work;
use slint::ComponentHandle;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};
use vs_core::py::{int_or, truthy};
use vs_station::Event;
use vs_ui::window as win;

/// The one open already comes to the front.
fn in_front<T: ComponentHandle>(open: &RefCell<Option<T>>) -> bool {
    let o = open.borrow();
    let w = o.as_ref().filter(|w| w.window().is_visible());
    w.inspect(|w| win::to_front(w.window())).is_some()
}

/// The Barcode check window opened last. The controller's listeners stay for
/// good: there is one pair, and it speaks to this one.
pub type Newest = OnceLock<Arc<Mutex<slint::Weak<BarcodeWindow>>>>;
fn listen(c: &vs_station::Controller, newest: Arc<Mutex<slint::Weak<BarcodeWindow>>>) {
    let now = move || newest.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
    let cancel = now.clone();
    crate::close_when_locked(c, move || if let Some(ui) = cancel() { ui.invoke_cancel() });
    c.listen(move |e| {
        if let Event::Scanner(text) = e {
            let now = now.clone();
            win::on_window_thread(move || if let Some(ui) = now() { ui.invoke_scanner(text.into()) });
        }
    });
}

pub fn barcode(open: &RefCell<Option<BarcodeWindow>>, newest: &Newest, out: &Outside) {
    if in_front(open) {
        return;
    }
    let c = vs_shell::windows().controller();
    let Ok(ui) = BarcodeWindow::new() else { return };
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    let ports: Vec<String> = (out.ports)().into_iter().map(|p| p.0).collect();
    let mut page = BarcodePage::new(&ports, &vs_core::py::str_or_empty(c.settings().results().get("folder")));
    page.show_values(&kept(&c));
    page.show_auto_state(&c.scanner_text());
    let models = Models::default();
    models.show(&page.form, None);
    ui.set_groups(models.groups.clone().into());
    let page = Rc::new(RefCell::new(page));
    let edit = {
        let page = page.clone();
        let models = models.clone();
        Rc::new(move |id: &str, e: Edit| {
            let mut p = page.borrow_mut();
            if put(&mut p.form, id, &e) {
                p.changed(id);
            }
            models.show(&p.form, None);
        })
    };
    macro_rules! edits {
        ($($on:ident $v:ident $e:expr;)*) => {$(
            let f = edit.clone();
            ui.$on(move |id, $v| f(&id, $e));
        )*};
    }
    edits! {
        on_toggled v Edit::On(v);
        on_number v Edit::Number(v as f64);
        on_chosen v Edit::Pick(v);
        on_typed v Edit::Text(v.into());
    }
    let (p, m) = (page.clone(), models);
    ui.on_scanner(move |text| {
        p.borrow_mut().show_auto_state(&text);
        m.show(&p.borrow().form, None);
    });
    match newest.get() {
        Some(n) => *n.lock().unwrap_or_else(|e| e.into_inner()) = ui.as_weak(),
        None => listen(&c, newest.get_or_init(|| Arc::new(Mutex::new(ui.as_weak()))).clone()),
    }
    let weak = ui.as_weak();
    ui.on_cancel(move || {
        let _ = weak.unwrap().hide();
    });
    let weak = ui.as_weak();
    ui.on_done(move || {
        let (weak, page, c) = (weak.clone(), page.clone(), c.clone());
        // a number still being typed counts
        win::later(0, move || {
            let v = page.borrow().values();
            // the scanner's port is closed and opened: not on this thread
            work::beside(move || c.apply_barcode(&v), |r| if let Err(e) = r {
                vs_shell::windows().status(&e, 8000);
            });
            if let Some(ui) = weak.upgrade() {
                let _ = ui.hide();
            }
        });
    });
    win::show(&ui, &serde_json::Value::Null);
    *open.borrow_mut() = Some(ui);
}

pub fn communication(open: &RefCell<Option<CommunicationWindow>>) {
    if in_front(open) {
        return;
    }
    let c = vs_shell::windows().controller();
    let Ok(ui) = CommunicationWindow::new() else { return };
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    let (v, why) = comms(&c);
    ui.set_why(why.into());
    ui.set_listens(truthy(v.get("enabled")));
    ui.set_port(int_or(v.get("port"), 3000).unwrap_or(3000) as i32);
    ui.set_broadcast(truthy(v.get("broadcast")));
    let weak = ui.as_weak();
    ui.on_cancel(move || {
        if let Some(ui) = weak.upgrade() {
            win::close_modal(&ui);
        }
    });
    let weak = ui.as_weak();
    ui.on_ok(move || {
        let (weak, c) = (weak.clone(), c.clone());
        win::later(0, move || {
            let Some(ui) = weak.upgrade() else { return };
            let (on, port, all) = (ui.get_listens(), ui.get_port().clamp(1, 65535) as u16, ui.get_broadcast());
            win::close_modal(&ui);
            if !ui.get_why().is_empty() {
                return; // what is shown is not what is kept
            }
            // the server stops and starts
            work::beside(move || c.communication(on, port, all), |r| {
                if let Err(e) = r.and_then(|r| r) {
                    vs_shell::windows().status(&e, 8000);
                }
            });
        });
    });
    let weak = ui.as_weak();
    let on_x = Rc::new(move || {
        if let Some(ui) = weak.upgrade() {
            ui.invoke_cancel();
        }
        false
    });
    crate::over_main(|main| {
        let x = on_x.clone();
        win::open_modal(main, &ui, move || x());
    });
    *open.borrow_mut() = Some(ui);
}
