//! Selecting several rows of a List or Table with `multi`.
use slint::{Model, ModelRc};

/// For the control's `picked(index, control, shift)`: a plain click selects
/// one row, Ctrl adds or takes one, Shift selects from the last one clicked
/// (`anchor`, kept by the caller) to this one. `flag` is the row's `selected`.
///
/// `ui.on_picked(move |i, c, s| rows::select(&model, &anchor, i, c, s, |r| &mut r.selected));`
pub fn select<T: Clone + 'static>(rows: &ModelRc<T>, anchor: &std::cell::Cell<i32>, index: i32, control: bool, shift: bool, flag: impl Fn(&mut T) -> &mut bool) {
    let (lo, hi) = if shift && !control { (anchor.get().min(index), anchor.get().max(index)) } else { (index, index) };
    for i in 0..rows.row_count() {
        let Some(mut row) = rows.row_data(i) else { continue };
        let (at, was) = (i as i32, *flag(&mut row));
        let on = if control { was ^ (at == index) } else { (lo..=hi).contains(&at) };
        if on != was {
            *flag(&mut row) = on;
            rows.set_row_data(i, row);
        }
    }
    if control || !shift {
        anchor.set(index);
    }
}

/// The numbers of the selected rows.
pub fn selected<T: Clone + 'static>(rows: &ModelRc<T>, flag: impl Fn(&T) -> bool) -> Vec<usize> {
    rows.iter().enumerate().filter(|(_, r)| flag(r)).map(|(i, _)| i).collect()
}
