//! The first picture of a good part for a new application or job
//! (QuickBuild._first_picture): a file or the camera, the best light, the choice.
use crate::ui::SourceChoiceWindow;
use crate::{ai, dialogs, job::PICTURES, with_main};
use slint::Window;
use std::cell::RefCell;
use std::path::Path;
use vs_station::{Controller, FirstPicture};

type Done = Box<dyn FnOnce(Option<FirstPicture>)>;
thread_local! {
    static CHOICE: RefCell<Option<SourceChoiceWindow>> = const { RefCell::new(None) };
}
/// For tests: the question that is open.
pub fn choice() -> Option<SourceChoiceWindow> {
    use slint::ComponentHandle;
    CHOICE.with_borrow(|c| c.as_ref().map(|c| c.clone_strong()))
}

pub fn first_picture(c: &Controller, owner: Option<&Window>, title: &str, done: Done) {
    let (c, name) = (c.clone(), title.to_string());
    let once = RefCell::new(Some(done));
    let advanced = c.settings().yes(vs_station::settings::ADVANCED_TRAINING, false);
    CHOICE.set(dialogs::choose_source(owner, title, advanced, move |what| {
        let Some(done) = once.take() else { return };
        vs_ui::window::later(0, || drop(CHOICE.take()));
        match what {
            "camera" => {
                let c2 = c.clone();
                with_main(|w| ai::search(&c, w, &name, None, move |got| done(got.map(|p| {
                    c2.status(&p.message, 15000);
                    p.first()
                }))));
            }
            "file" => {
                let (c, name) = (c.clone(), name.clone());
                with_main(|w| vs_ui::files::ask_open(w, "Picture of a GOOD part - every part is compared with it", Path::new(""), PICTURES,
                    move |p| done(p.and_then(|p| c.first_picture_file(&name, &p)))));
            }
            _ => done(None),
        }
    }));
}
