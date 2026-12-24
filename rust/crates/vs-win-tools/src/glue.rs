//! Joins the panels' markup, compiled into the crate that shows it, with
//! their logic here.

/// A callback of the markup to a method; a click may end the panel, so it is
/// kept for the length of the call.
#[doc(hidden)]
#[macro_export]
macro_rules! on {
    ($g:ident $me:ident $set:ident, |$p:ident $(, $a:ident)*| $do:expr) => {{
        let me = $me.clone();
        $g.$set(move |$($a),*| if let Some($p) = me.upgrade() { $do } else { ::std::default::Default::default() });
    }};
}
/// Writes what changed since the last view: a field being typed into keeps
/// what is in it.
#[doc(hidden)]
#[macro_export]
macro_rules! put {
    ($g:ident $old:ident $new:ident; $($set:ident $f:ident $to:expr;)*) => {
        $(if $old.is_none_or(|o| o.$f != $new.$f) { $g.$set($to); })*
    };
}

/// Opens Find parts or Find text in window `$ui`: `Rc<FindParts>`. `$m`: where
/// the window crate's own Slint types are (left out: the crate's root).
#[macro_export]
macro_rules! find_parts {
    ($ui:expr, $host:expr, $kind:expr) => { $crate::find_parts!($ui, $host, $kind, crate) };
    ($ui:expr, $host:expr, $kind:expr, $m:path) => {{
        use $m as vs_types;
        use vs_types::{FindPartsData as Data, FindPartsRow as Row};
        use $crate::slint::{ComponentHandle as _, Model as _};
        let panel: ::std::rc::Rc<$crate::FindParts> = $crate::FindParts::new($host, $kind);
        let g = $ui.global::<Data>();
        let me = ::std::rc::Rc::downgrade(&panel);
        let n = $crate::vs_ui::exact;
        $crate::on!(g me on_mode_chosen, |p, i| p.choose_mode(i as usize));
        $crate::on!(g me on_draw_area, |p| p.draw_area());
        $crate::on!(g me on_whole_picture, |p| p.set_area(None));
        $crate::on!(g me on_angle_edited, |p, v| p.turn_area(n(v)));
        $crate::on!(g me on_find, |p| p.find());
        $crate::on!(g me on_sensitivity_edited, |p, v| p.set_sensitivity(v.round() as i64));
        $crate::on!(g me on_any_angle_toggled, |p, v| p.set_any_angle(v));
        $crate::on!(g me on_draw_like, |p| p.draw_like());
        $crate::on!(g me on_alike_edited, |p, v| p.set_alike(v.round() as i64));
        $crate::on!(g me on_seated_toggled, |p, v| p.set_seated(v));
        $crate::on!(g me on_confidence_edited, |p, v| p.set_confidence(n(v)));
        $crate::on!(g me on_keep_all, |p, v| p.keep_all(v));
        $crate::on!(g me on_add, |p| { p.add_checks(); });
        $crate::on!(g me on_close, |p| $crate::SidePanel::close(&*p));
        $crate::on!(g me on_row_selected, |p, i| p.select_row(i as usize));
        $crate::on!(g me on_row_clicked, |p, i| p.click_row(i as usize));
        $crate::on!(g me on_row_double_clicked, |p, i, c| p.double_click_row(i as usize, c as usize));
        $crate::on!(g me on_may_edit, |p, c| p.may_edit(c as usize));
        $crate::on!(g me on_cell_edited, |p, i, c, t| p.edit_cell(i as usize, c as usize, &t));
        $crate::on!(g me on_threshold_edited, |p, i, v| p.set_threshold(i as usize, n(v)));
        let weak = $ui.as_weak();
        let before = ::std::cell::RefCell::new(None::<$crate::parts::View>);
        let rows = ::std::cell::RefCell::new(::std::rc::Rc::new($crate::slint::VecModel::<Row>::default()));
        panel.on_view(move |v| {
            let Some(ui) = weak.upgrade() else { return };
            let g = ui.global::<Data>();
            let old = before.replace(Some(v.clone()));
            let old = old.as_ref();
            let words = |w: &[&str]| $crate::slint::ModelRc::from(w.iter().map(|t| $crate::slint::SharedString::from(*t)).collect::<Vec<_>>().as_slice());
            $crate::put! { g old v;
                set_title title v.title.into();
                set_modes modes words(&v.modes);
                set_mode mode v.mode as i32;
                set_of_text of_text v.of_text;
                set_area area (&v.area).into();
                set_angle angle v.angle as f32;
                set_can_turn can_turn v.can_turn;
                set_find_text find v.find.into();
                set_can_find can_find v.can_find;
                set_can_like can_like v.can_like;
                set_searching progress v.progress.is_some();
                set_progress progress v.progress.unwrap_or(0.0) as f32;
                set_status status (&v.status).into();
                set_sensitivity sensitivity v.sensitivity as f32;
                set_any_angle any_angle v.any_angle;
                set_alike alike v.alike as f32;
                set_seated seated v.seated;
                set_reads reads v.reads;
                set_confidence confidence v.confidence as f32;
                set_columns columns words(&v.columns);
                set_add_text add (&v.add).into();
                set_can_add can_add v.can_add;
            }
            let row = |r: &$crate::parts::Row| Row {
                label: (&r.label).into(), own_colour: r.colour.is_some(),
                colour: r.colour.map_or_else(Default::default, |c| $crate::slint::Color::from_rgb_u8(c[0], c[1], c[2])),
                found: (&r.found).into(), name: (&r.name).into(), least: r.least as f32, kept: r.kept,
                found_tip: r.found_tip.into(), name_tip: r.name_tip.into(), least_tip: (&r.least_tip).into(),
            };
            match old.filter(|o| o.list == v.list) {
                // the same list: only the rows that changed, so that a cell
                // being typed into and the scrolling stay
                Some(o) => {
                    let rows = rows.borrow().clone();
                    for (i, r) in v.rows.iter().enumerate() {
                        if o.rows.get(i) != Some(r) {
                            rows.set_row_data(i, row(r));
                        }
                    }
                }
                None => {
                    let new = ::std::rc::Rc::new($crate::slint::VecModel::from(v.rows.iter().map(row).collect::<Vec<_>>()));
                    g.set_edit_row(-1);
                    g.set_rows(new.clone().into());
                    *rows.borrow_mut() = new;
                }
            }
            $crate::put! { g old v; set_selected selected v.selected.map_or(-1, |i| i as i32); }
        });
        panel
    }};
}

/// Opens Picture settings in window `$ui`: `Rc<PictureSettings>`. Ask
/// `may_set_picture` first.
#[macro_export]
macro_rules! picture_settings {
    ($ui:expr, $host:expr) => { $crate::picture_settings!($ui, $host, crate) };
    ($ui:expr, $host:expr, $m:path) => {{
        use $m as vs_types;
        use vs_types::PictureData as Data;
        use $crate::slint::ComponentHandle as _;
        let panel: ::std::rc::Rc<$crate::PictureSettings> = $crate::PictureSettings::new($host);
        let g = $ui.global::<Data>();
        let me = ::std::rc::Rc::downgrade(&panel);
        let n = $crate::vs_ui::exact;
        $crate::on!(g me on_level_edited, |p, v| p.set_level(v.round() as i64));
        $crate::on!(g me on_ms_edited, |p, v| p.set_ms(n(v)));
        $crate::on!(g me on_ms_slid, |p, v| p.slide_ms(v.round() as i64));
        $crate::on!(g me on_gain_edited, |p, v| p.set_gain(n(v)));
        $crate::on!(g me on_gain_own_toggled, |p, v| p.set_gain_own(v));
        $crate::on!(g me on_clear_toggled, |p, v| p.set_clear(v));
        $crate::on!(g me on_black_edited, |p, v| p.set_black(v.round() as i64));
        $crate::on!(g me on_white_edited, |p, v| p.set_white(v.round() as i64));
        $crate::on!(g me on_colour_edited, |p, v| p.set_saturation(v.round() as i64));
        $crate::on!(g me on_auto_levels, |p| p.auto_levels());
        $crate::on!(g me on_ai, |p| p.let_ai_choose());
        $crate::on!(g me on_use_as_reference, |p| p.use_as_reference());
        $crate::on!(g me on_save, |p| p.save());
        $crate::on!(g me on_close, |p| $crate::SidePanel::close(&*p));
        let weak = $ui.as_weak();
        let before = ::std::cell::RefCell::new(None::<$crate::picture::View>);
        panel.on_view(move |v| {
            let Some(ui) = weak.upgrade() else { return };
            let g = ui.global::<Data>();
            let old = before.replace(Some(v.clone()));
            let old = old.as_ref();
            $crate::put! { g old v;
                set_stats stats (&v.stats).into();
                set_level level v.level as f32;
                set_lit lit v.lit;
                set_ms ms v.ms as f32;
                set_ms_slider ms_slider v.ms_slider as f32;
                set_gain_min gain_min v.gain_min as f32;
                set_gain_max gain_max v.gain_max as f32;
                set_gain_decimals gain_decimals v.gain_decimals as i32;
                set_gain_unit gain_unit v.gain_unit.into();
                set_gain gain v.gain as f32;
                set_gain_own gain_own v.gain_own;
                set_clear clear v.clear;
                set_black black v.black as f32;
                set_white white v.white as f32;
                set_colour colour v.colour as f32;
                set_busy busy v.busy;
            }
        });
        panel
    }};
}
