//! No to a question of the station's ends the command, as in Python: it was asked again without end.
use std::cell::Cell;
use std::rc::Rc;
use vs_station::{Answer, Ask, AskKind, Q};
use vs_ui::{dialogs, testing as t};

/// Asks, presses the button; how often the command ran and whether it was done.
fn press(kind: AskKind, button: &str) -> (u32, Option<Answer>) {
    let (runs, done) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(None)));
    let (r, d) = (runs.clone(), done.clone());
    vs_shell::ask_through(
        None,
        move |said| {
            r.set(r.get() + 1);
            assert!(r.get() < 5, "asked again and again");
            match said.get(Q::Sure) {
                Some(a) if kind != AskKind::YesNo || *a == Answer::Yes => Ok(a.clone()),
                _ => Err(Ask { q: Q::Sure, title: "Remove job".into(), text: "Remove it?".into(), kind: kind.clone() }),
            }
        },
        move |a| d.set(Some(a)),
    );
    t::wait(50);
    dialogs::answer(button);
    t::wait(200);
    assert_eq!((dialogs::asked(), vs_ui::window::modals()), (None, 0), "{button}: a question is still open");
    (runs.get(), done.take())
}

#[test]
fn each_answer_is_asked_for_once() {
    t::no_screen();
    assert_eq!(press(AskKind::YesNo, "Yes"), (2, Some(Answer::Yes)));
    assert_eq!(press(AskKind::YesNo, "No"), (1, None));
    // here No is an answer of its own: without the draft
    assert_eq!(press(AskKind::YesNoCancel, "No"), (2, Some(Answer::No)));
    assert_eq!(press(AskKind::YesNoCancel, "Cancel"), (1, None));
    assert_eq!(press(AskKind::SaveDiscard, "Discard"), (2, Some(Answer::Discard)));
}
