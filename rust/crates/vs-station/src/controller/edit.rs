//! A job's recipe edited: every change is recorded for Undo, drafted and
//! marked unsaved here, and the editors hear `Event::JobChanged`.
use super::*;
use std::sync::atomic::AtomicU64;
use crate::recipe::{self, apply_region, describe_change, free_id, params, tools_mut, tools_of, Good, Taught};
use crate::source::{Mode, Need};
use crate::station::write_recipe_keys;
use crate::words::{display_name, find};
use vs_core::py::is_space;
use vs_core::schema::{defaults, deletable};
use vs_core::terminals;
use vs_engine::engine::Project;
use vs_engine::py::{float, rf, str_of};
use vs_engine::{imio, scale, side};
use vs_store::editor_drafts;

fn fixture_kept(ids: &str) -> String {
    format!("{ids} is the fixture every check follows: it cannot be deleted (open it to change it, or switch it off)")
}

impl Controller {
    /// False: the editor must not open. Asks about a draft (`Q::Draft`).
    pub fn open_editor(&self, pid: &str, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            if c.st.job(pid).is_none() || c.locked_out() {
                return Ok(false);
            }
            if c.dirty.contains(pid) { Ok(true) } else { c.offer_draft(pid, said) }
        })
    }
    pub fn job(&self, pid: &str) -> Option<JobNow> {
        self.s.read(|c| c.st.job(pid).map(|j| JobNow {
            pid: pid.into(), name: j.name.clone(), folder: j.project.folder.clone(), spec: j.spec.clone(), reference: j.reference.clone(),
            dirty: c.dirty.contains(pid), last: j.last.clone(), preview: j.preview.clone(), source: j.source.to_spec(),
            source_text: j.source.describe(), current: j.source.current.clone(), trained: j.project.network.is_some(),
        }))
    }
    /// Any change to a recipe, as one Undo step; nothing is recorded when
    /// nothing changed. `label` None: described by what changed. None: no such
    /// job, or editing is locked.
    pub fn edit<R>(&self, pid: &str, label: Option<&str>, change: impl FnOnce(&mut Dict) -> R) -> Option<R> {
        self.s.with(|c| c.edit(pid, label, change))
    }
    /// Settings changed in the properties panel: `new` replaces the check's
    /// own; a typed "Known length" sets the job's scale.
    pub fn set_params(&self, pid: &str, tool: &str, new: Dict) {
        self.s.with(|c| {
            let Some((reference, lens)) = c.st.job(pid).map(|j| (j.reference.clone(), j.project.lens.clone())) else { return };
            let ids = c.advanced();
            let said = c.touch(pid, None, |spec| {
                let Some(t) = tool_mut(spec, tool) else { return (vec![], false) };
                *params(t) = new;
                let mut say = vec![];
                let moved = barcode::place_compare_checks(tools_mut(spec));
                if !moved.is_empty() {
                    let ids: Vec<_> = moved.iter().map(str_of).collect();
                    say.push((format!("{} moved to just after the fixture: the barcode is checked first", ids.join(", ")), 8000));
                }
                let name = name_in(spec, tool, ids);
                let (mm, text) = recipe::known_length_changed(spec, reference.as_ref(), lens.as_ref(), tool, &name);
                say.push((text, mm.map_or(10000, |m| if m > 0.0 { 12000 } else { 8000 })));
                (say, true)
            });
            for (text, ms) in said.into_iter().flatten().filter(|s| !s.0.is_empty()) {
                c.say(text, ms);
            }
        });
    }
    /// A region drawn, dragged or typed; the check is taught again from it.
    pub fn set_region(&self, pid: &str, tool: &str, shape: &Shape) {
        self.set_regions(pid, &[(tool.into(), shape.clone())]);
    }
    /// Several checks moved together, as one Undo step. Only the first is
    /// taught again, as in Python; a polygon never is.
    pub fn set_regions(&self, pid: &str, regions: &[(String, Shape)]) {
        self.s.with(|c| {
            let taught = c.edit_taught(pid, |spec, good| {
                let (mut moved, mut always, mut first) = (false, false, None);
                for (tool, shape) in regions {
                    let Some(t) = tool_mut(spec, tool) else { continue };
                    let (m, a) = place(t, shape);
                    (moved, always) = (moved | m, always | a);
                    first.get_or_insert((tool, m || !matches!(shape, Shape::Polygon(_))));
                }
                (first.filter(|f| moved && f.1).map(|f| good.teach(spec, f.0)), always)
            });
            if let Some(t) = taught.flatten().filter(|t| !t.message.is_empty()) {
                c.say(t.message, 10000);
            }
        });
    }
    /// Turned by its grip, or typed. A finer angle a recipe has is kept by
    /// `set_region`; here it is rounded, as in Python, even when it is the same.
    pub fn set_angle(&self, pid: &str, tool: &str, degrees: f64) {
        self.touch(pid, |spec| {
            if let Some(t) = tool_mut(spec, tool) {
                params(t).insert("angle".into(), json!(rf(degrees, 3)));
            }
            false
        });
    }
    /// "Move here": the area drawn last becomes this check's region, and the
    /// check is taught again from it.
    pub fn region_here(&self, pid: &str, tool: &str, area: &Shape) {
        self.s.with(|c| {
            let taught = c.edit_taught(pid, |spec, good| {
                let Some(t) = tool_mut(spec, tool) else { return (None, false) };
                apply_region(t, area);
                (Some(good.teach(spec, tool)), true)
            });
            let Some(t) = taught.flatten() else { return };
            if !t.message.is_empty() {
                c.say(t.message, 10000);
            }
            c.say(format!("New {} region for {tool}", area.kind()), 4000);
        });
    }
    /// Its region cannot be dragged.
    pub fn lock_region(&self, pid: &str, tool: &str, locked: bool) {
        self.touch(pid, |spec| {
            let Some(t) = tool_mut(spec, tool) else { return false };
            if locked {
                params(t).insert("locked".into(), json!(true));
            } else {
                params(t).shift_remove("locked");
            }
            true
        });
    }
    /// A new check, on the area drawn before it when there is one.
    pub fn add_tool(&self, pid: &str, ty: &str, area: Option<&Shape>) -> Option<Added> {
        self.s.with(|c| {
            let (id, taught) = c.edit_taught(pid, |spec, good| {
                let mut t = recipe::new_tool(tools_of(spec), ty, good.reference.as_ref());
                if let Some(a) = area.filter(|_| !matches!(ty, "distance" | "image_process")) {
                    apply_region(&mut t, a);
                    let side = |k: usize| t["params"]["roi"][k].as_i64().unwrap_or(0);
                    if ty == "measure_length" && side(3) > side(2) {
                        t["params"]["axis"] = json!("y"); // along the box's long side
                    }
                }
                let id = text(&t, "id").to_string();
                tools_mut(spec).push(t);
                let taught = good.teach(spec, &id);
                ((id, taught), true)
            })?;
            let name = c.shown_name(pid, &id);
            match taught.value.filter(|v| !v.is_empty()) {
                Some(v) => c.say(format!("Added {name} - it expects '{v}', read from its box (change it under Settings)"), 10000),
                None => {
                    if !taught.message.is_empty() {
                        c.say(taught.message.clone(), 10000);
                    }
                    if c.advanced() {
                        c.say(format!("Added {id} - double-click it to set it up"), 5000);
                    } else {
                        c.say(format!("Added {name} - drag the blue box over the feature, then say what to expect under Settings"), 8000);
                    }
                }
            }
            Some(Added { id, message: taught.message })
        })
    }
    /// A length check along a line; its nominal is its length on the teach
    /// picture unless given. Snap the line first with `scale::measure_line`.
    pub fn add_length_check(&self, pid: &str, a: [f64; 2], b: [f64; 2], tolerance_mm: f64, nominal_mm: Option<f64>) -> Option<Added> {
        self.s.with(|c| {
            if c.locked_out() {
                return None;
            }
            let (id, taught) = c.edit_taught(pid, |spec, good| {
                let id = free_id(tools_of(spec), "length");
                let mut p = defaults("measure_length");
                p.extend(scale::check_region(a, b).as_object().cloned().unwrap_or_default());
                p.extend([("min_contrast".into(), json!(4.0)), ("tolerance_mm".into(), json!(tolerance_mm)), ("nominal_mm".into(), json!(nominal_mm.unwrap_or(0.0)))]);
                tools_mut(spec).push(json!({"id": id, "type": "measure_length", "params": p}));
                let taught = good.teach(spec, &id);
                ((id, taught), true)
            })?;
            let name = c.shown_name(pid, &id);
            if taught.value.as_ref().is_none_or(String::is_empty) && !taught.message.is_empty() {
                c.say(taught.message.clone(), 10000);
            }
            let how = taught.value.filter(|v| !v.is_empty()).map_or("set its nominal under Settings".into(), |v| format!("nominal {v}"));
            c.say(format!("Added {name} - {how}, ± {tolerance_mm:.3} mm (change it under Settings)"), 10000);
            Some(Added { id, message: taught.message })
        })
    }
    /// The fixture every check follows is kept: said. True when any was deleted.
    pub fn delete_tools(&self, pid: &str, ids: &[String]) -> bool {
        self.s.with(|c| {
            if c.locked_out() {
                return false;
            }
            let Some(gone) = c.edit(pid, None, |spec| {
                let gone = deletable(tools_of(spec), ids);
                tools_mut(spec).retain(|t| !gone.iter().any(|g| g == text(t, "id")));
                gone
            }) else { return false };
            let kept: Vec<_> = ids.iter().filter(|i| !gone.contains(i)).cloned().collect();
            let mut say = vec![];
            if !gone.is_empty() {
                say.push(format!("Deleted {} - Ctrl+Z brings {} back", gone.join(", "), if gone.len() == 1 { "it" } else { "them" }));
            }
            if !kept.is_empty() {
                say.push(fixture_kept(&kept.join(", ")));
            }
            c.say(say.join(". "), 6000);
            !gone.is_empty()
        })
    }
    /// One up (-1) or down (1).
    pub fn move_tool(&self, pid: &str, tool: &str, step: i32) {
        self.edit(pid, None, |spec| {
            let all = tools_mut(spec);
            let Some(i) = all.iter().position(|t| text(t, "id") == tool) else { return };
            if let Some(j) = i.checked_add_signed(step as isize).filter(|j| *j < all.len()) {
                all.swap(i, j);
            }
        });
    }
    /// On or off.
    pub fn toggle_tool(&self, pid: &str, tool: &str) {
        self.edit(pid, None, |spec| {
            if let Some(t) = tool_mut(spec, tool) {
                let on = params(t).get("enabled").is_none_or(|v| truthy(Some(v)));
                params(t).insert("enabled".into(), json!(!on));
            }
        });
    }
    /// The new name; None, having said why, when it cannot be.
    pub fn rename_tool(&self, pid: &str, tool: &str, name: &str) -> Option<String> {
        let name = strip(name).replace(' ', "_");
        self.s.with(|c| {
            if name == tool {
                return None;
            }
            if let Some(why) = recipe::bad_name(c.st.job(pid).map_or(&[], |j| tools_of(&j.spec)), &name) {
                c.say(format!("Not renamed: {why}"), 8000);
                return None;
            }
            c.edit(pid, None, |spec| {
                for t in tools_mut(spec).iter_mut().filter(|t| text(t, "id") == tool) {
                    t["id"] = json!(name);
                }
                terminals::rename_references(tools_mut(spec), tool, &name); // every link still points at it
            })?;
            Some(name)
        })
    }
    /// Copies just beside their originals; their names.
    pub fn duplicate_tools(&self, pid: &str, ids: &[String]) -> Vec<String> {
        self.s.with(|c| {
            let new = c.edit(pid, None, |spec| {
                let all = tools_mut(spec);
                let mut new = vec![];
                for id in ids {
                    let Some(i) = all.iter().position(|t| text(t, "id") == id) else { continue };
                    let mut d = all[i].clone();
                    let base = format!("{id}_copy");
                    let nid = std::iter::once(base.clone()).chain((2..).map(|n| format!("{base}{n}"))).find(|n| find(all, n).is_none()).expect("numbers do not end");
                    d["id"] = json!(nid);
                    let p = params(&mut d);
                    if let Some([x, y, ..]) = p.get_mut("roi").and_then(Value::as_array_mut).map(Vec::as_mut_slice) {
                        (*x, *y) = (beside(x), beside(y));
                    }
                    for q in p.get_mut("points").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_array_mut).flatten() {
                        *q = beside(q);
                    }
                    p.shift_remove("locked");
                    all.insert(i + 1, d);
                    new.push(nid);
                }
                new
            }).unwrap_or_default();
            if !new.is_empty() {
                c.say(format!("Duplicated {}", ids.join(", ")), 4000);
            }
            new
        })
    }
    /// `to`: (check, input); `from`: (check, output).
    pub fn can_link(&self, pid: &str, to: (&str, &str), from: (&str, &str)) -> bool {
        self.s.read(|c| c.st.job(pid).is_some_and(|j| {
            let last: Dict = j.last.as_ref().map_or(&[][..], |r| r.tools()).iter().map(|t| (text(t, "tool_id").to_string(), t.clone())).collect();
            terminals::compatible_sources(tools_of(&j.spec), to.0, to.1, Some(&last)).iter().any(|s| (&*s.0, &*s.1) == from)
        }))
    }
    /// False, having said why, when they do not fit.
    pub fn link(&self, pid: &str, to: (&str, &str), from: (&str, &str)) -> bool {
        self.s.with(|c| match c.touch(pid, None, |spec| {
            let r = terminals::link(tools_mut(spec), to.0, to.1, from.0, from.1);
            let ok = r.is_ok();
            (r, ok)
        }) {
            Some(Ok(())) => {
                c.say(format!("Linked {}.{} -> {}.{}", from.0, from.1, to.0, to.1), 4000);
                true
            }
            Some(Err(why)) => {
                c.say(format!("Not linked: {why}"), 8000);
                false
            }
            None => false,
        })
    }
    pub fn unlink(&self, pid: &str, tool: &str, input: &str) {
        self.touch(pid, |spec| {
            terminals::unlink(tools_mut(spec), tool, input);
            true
        });
    }
    /// The accept threshold of a whole group.
    pub fn set_group_threshold(&self, pid: &str, ids: &[String], value: f64) {
        self.group(pid, ids, |all| {
            let mut word = None;
            let mut n = 0;
            for t in all {
                if let Some((k, w)) = recipe::threshold_key(text(t, "type")) {
                    params(t).insert(k.into(), json!(rf(value, 3)));
                    word = word.or(Some(w));
                    n += 1;
                }
            }
            word.map(|w| format!("{w} {value:.2} on {n} checks"))
        });
    }
    /// Every text check of a group expects what it read on the teach picture
    /// (`preview`).
    pub fn teach_group_texts(&self, pid: &str, ids: &[String]) {
        let seen = self.job(pid).and_then(|j| j.preview);
        self.group(pid, ids, |all| {
            let (mut n, mut missing) = (0, vec![]);
            for t in all {
                let ocv = match text(t, "type") {
                    "ocv" => true,
                    "ocr" => false,
                    _ => continue,
                };
                let id = text(t, "id").to_string();
                let v = seen.as_ref().and_then(|r| find_result(r, &id)).and_then(|r| r.get("values"));
                let read = v.map_or(String::new(), |v| if ocv { str_or_empty(v.get("text")) } else {
                    v.get("lines").and_then(Value::as_array).into_iter().flatten().map(str_of).collect::<Vec<_>>().join(" ")
                });
                let read = strip(&read);
                if read.is_empty() {
                    missing.push(id);
                    continue;
                }
                let p = params(t);
                if ocv {
                    let squeeze = p.get("strip_spaces").is_none_or(|v| truthy(Some(v)));
                    let e: String = if squeeze { read.chars().filter(|c| !is_space(*c)).collect() } else { read.into() };
                    p.extend([("expect_text".to_string(), json!(e)), ("expect_auto".to_string(), json!(e))]);
                } else {
                    p.insert("expect_contains".into(), json!(read));
                }
                n += 1;
            }
            missing.truncate(4);
            let more = if missing.is_empty() { String::new() } else { format!("; nothing read in {}", missing.join(", ")) };
            Some(format!("{n} text checks now expect what they read on the teach picture{more}"))
        });
    }
    /// A group's checks on or off.
    pub fn set_group_enabled(&self, pid: &str, ids: &[String], on: bool) {
        self.group(pid, ids, |all| {
            for t in all.iter_mut() {
                if on {
                    params(t).shift_remove("enabled");
                } else {
                    params(t).insert("enabled".into(), json!(false));
                }
            }
            Some(format!("{} checks turned {}", all.len(), if on { "on" } else { "off" }))
        });
    }
    fn touch(&self, pid: &str, change: impl FnOnce(&mut Dict) -> bool) {
        self.s.with(|c| c.touch(pid, None, |s| ((), change(s))));
    }
    /// One change to several checks, and what to say about it.
    fn group(&self, pid: &str, ids: &[String], change: impl FnOnce(&mut Vec<&mut Value>) -> Option<String>) {
        self.s.with(|c| {
            let say = c.touch(pid, None, |spec| {
                let say = change(&mut tools_mut(spec).iter_mut().filter(|t| ids.iter().any(|i| i == text(t, "id"))).collect());
                let any = say.is_some();
                (say, any)
            });
            if let Some(s) = say.flatten() {
                c.say(s, 6000);
            }
        });
    }
    /// The job's scale for its teach picture, or 0.
    pub fn mm_per_px(&self, pid: &str) -> f64 {
        self.s.read(|c| c.st.job(pid).and_then(|j| scale::for_frame(&j.spec, j.project.lens.as_ref(), j.reference.as_ref()?).ok())).unwrap_or(0.0)
    }

    // -------------------------------------------------------- undo, save
    /// What was undone.
    pub fn undo(&self, pid: &str) -> Option<String> {
        self.s.with(|c| c.step(pid, true))
    }
    pub fn redo(&self, pid: &str) -> Option<String> {
        self.s.with(|c| c.step(pid, false))
    }
    /// False, having said why, when it could not be written.
    pub fn save_job(&self, pid: &str) -> bool {
        self.s.with(|c| c.save_job(pid))
    }
    pub fn save_all(&self) -> bool {
        self.s.with(|c| c.save_all())
    }
    /// Unsaved edits thrown away: every changed job read back from disk. Undo
    /// can still bring them back.
    pub fn discard_changes(&self) {
        self.s.with(|c| c.discard_changes());
    }
    /// Read from disk again, after something wrote into its folder.
    pub fn reload_job(&self, pid: &str) {
        self.s.with(|c| c.reload_job(pid));
    }
    /// Every check run on the teach picture, in the background: `Event::Preview`.
    /// Editors ask about 180 ms after the last change.
    pub fn preview(&self, pid: &str) -> bool {
        self.s.with(|c| c.st.preview(pid))
    }
    /// The last result forgotten.
    pub fn reset_job(&self, pid: &str) {
        self.s.with(|c| {
            if let Some(j) = c.st.job_mut(pid) {
                j.last = None;
            }
            c.changed(pid);
        });
    }

    // -------------------------------------------------------- pictures
    /// A picture of a good part becomes the job's reference. `moved`: the
    /// picture is the last run's: when its part lay elsewhere every region
    /// goes with it. False, having said why, when it does not fit.
    pub fn set_reference(&self, pid: &str, image: &Mat, moved: bool) -> bool {
        self.s.with(|c| c.set_reference(pid, image, moved))
    }
    /// ...from a file, with the light level kept in it.
    pub fn set_reference_file(&self, pid: &str, path: &Path) -> bool {
        const TITLE: &str = "Good reference";
        // Python's bug: a file that cannot be read is said, and then the job's
        // current picture is taken instead
        let image = self.first_picture_file(TITLE, path).map(|f| f.image).or_else(|| self.job(pid)?.current);
        self.s.with(|c| {
            let Some(image) = image else {
                c.inform(TITLE, "No picture yet - run the inspection once on a good part, or choose a file.");
                return false;
            };
            if !c.set_reference(pid, &image, false) {
                return false;
            }
            // one without a level drops the old: the light is matched to the
            // new picture before the next camera picture
            let level = imio::read_info(path).get("light_level").and_then(|v| int_or(Some(v), 0).ok());
            c.write_keys(pid, &Dict::from_iter([("light_level".to_string(), json!(level))]));
            c.st.light.forget_job(pid);
            true
        })
    }
    /// The picture the last run, or the source, has.
    pub fn current_picture(&self, pid: &str) -> Option<Mat> {
        self.s.read(|c| c.st.job(pid).and_then(|j| j.last.as_ref().and_then(|r| r.input.clone()).or_else(|| j.source.current.clone())))
    }
    /// Where the job's pictures come from, as `ImageSource::to_spec`; part of
    /// the recipe when `save`, else for now only. False, having said why, when
    /// it cannot be.
    pub fn set_source(&self, pid: &str, source: &Value, save: bool) -> bool {
        self.s.with(|c| {
            let mode = text(source, "mode");
            let none = |k: &str| source.get(k).and_then(Value::as_array).is_none_or(Vec::is_empty);
            let folder = str_or_empty(source.get("folder"));
            let base = c.st.folder().unwrap_or_default();
            if mode == "files" && none("paths") {
                c.warn("Image Source", "Add at least one image.");
                return false;
            }
            if mode == "folder" && (folder.is_empty() || !base.join(&folder).is_dir()) {
                c.warn("Image Source", "That folder does not exist.");
                return false;
            }
            let mut spec = Dict::from_iter([("image_source".to_string(), source.clone())]);
            let Some(j) = c.st.job(pid) else { return false };
            // black and white, and the colour, belong to the job's camera
            for (k, v) in [("mono", j.source.mono.as_ref().map(|m| json!(m))), ("colour", j.source.colour.as_ref().map(|c| c.json()))] {
                if let Some(v) = v.filter(|_| source.get(k).is_none()) {
                    spec["image_source"][k] = v;
                }
            }
            let mut new = c.st.source_of(&spec, &base);
            if new.mode == Mode::Camera {
                match new.open.as_ref().map(|o| o(new.camera_index)) {
                    Some(Ok(cam)) => new.camera = Some(cam),
                    Some(Err(e)) => {
                        c.warn("Image Source", format!("Could not open the camera: {e}"));
                        return false;
                    }
                    None => {}
                }
            }
            let kept = new.to_spec();
            if let Some(j) = c.st.job_mut(pid) {
                new.chosen = j.source.chosen + 1;
                // the last picture stays until the new source gives one
                (new.current, new.current_path, new.last_error) = (j.source.current.take(), j.source.current_path.take(), std::mem::take(&mut j.source.last_error));
                j.source.stop_camera();
                j.source = new;
            }
            if save {
                c.touch(pid, None, |spec| (spec.insert("image_source".into(), kept), true));
            } else {
                c.changed(pid);
            }
            true
        })
    }
    /// The next picture of its source, not inspected: seconds with a camera,
    /// so not on the window's thread.
    pub fn grab(&self, pid: &str) -> Result<Mat, String> {
        let (mut src, need) = self.s.read(|c| c.st.job(pid).map(|j| (j.source.clone(), Need::of(&j.spec, j.reference.as_ref())))).ok_or("no such job")?;
        let got = src.grab(&need);
        let why = src.last_error.clone();
        self.s.with(|c| {
            if let Some(j) = c.st.job_mut(pid) {
                j.source.after(src);
            }
        });
        got.ok_or(why)
    }
    /// Keys of the recipe written at once, without marking the job unsaved
    /// (light level, exposure, colour from Picture settings); null removes one.
    pub fn write_keys(&self, pid: &str, keys: &Dict) -> bool {
        self.s.with(|c| c.write_keys(pid, keys))
    }

    // -------------------------------------------------------- examples
    /// Learned checks: (picture, good).
    pub fn examples(&self, pid: &str, tool: &str) -> Vec<(PathBuf, bool)> {
        self.folder_of(pid).map_or(vec![], |f| side::examples(&f, tool))
    }
    pub fn add_example(&self, pid: &str, tool: &str, image: &Mat, good: bool) -> Result<PathBuf, String> {
        side::add_example(&self.folder_of(pid).ok_or("no such job")?, tool, image, good).map_err(|e| e.msg)
    }
    fn folder_of(&self, pid: &str) -> Option<PathBuf> {
        self.s.read(|c| c.st.job(pid).map(|j| j.project.folder.clone()))
    }
    /// Scores of the examples, as `Project::evaluate`. Slow, as the two below:
    /// not on the window's thread.
    pub fn evaluate(&self, pid: &str, tool: &str) -> Result<Value, String> {
        self.live(pid)?.evaluate(tool).map_err(|e| e.msg)
    }
    /// The threshold that separates them, saved with the job as it is now.
    pub fn tune(&self, pid: &str, tool: &str) -> Result<Value, String> {
        let p = self.live(pid)?;
        let v = p.find_mark(tool).map_err(|e| e.msg)?;
        match v["separates"] == true {
            true => self.learned(p, pid, tool, "min_score", v["new"].clone(), None)?,
            false => self.reload_unless_edited(p, pid),
        }
        Ok(v)
    }
    pub fn train_check(&self, pid: &str, tool: &str) -> Result<Value, String> {
        let p = self.live(pid)?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let rel = side::model_of(tool);
        let at = p.folder.join(&rel);
        // under a name of its own until the check is found again: one renamed
        // meanwhile still uses the old file
        let new = p.folder.join(format!("{rel}.{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let done = p.learn_check(tool, &new).map_err(|e| e.msg).and_then(|v| self.learned(p, pid, tool, "model", rel.into(), Some((&new, &at))).map(|_| v));
        if done.is_err() {
            let _ = std::fs::remove_file(&new);
        }
        done
    }
    /// What training found goes into the recipe as it is now: the job may have
    /// been edited, or saved, since `p` was taken. Not in Python, where nothing
    /// can be edited meanwhile. `model`: the new file and its place.
    fn learned(&self, mut p: Project, pid: &str, tool: &str, key: &str, value: Value, model: Option<(&Path, &Path)>) -> Result<(), String> {
        self.s.with(|c| {
            let now = c.st.job(pid).ok_or("The job was closed while the check trained - nothing was changed.")?;
            if find(tools_of(&now.spec), tool).is_none() {
                return Err("The check was renamed or deleted while it trained - nothing was changed.".to_string());
            }
            if let Some((new, at)) = model {
                std::fs::rename(new, at).map_err(|e| crate::source::os_error(&e, at))?;
            }
            if recipe::same(&now.spec, &p.spec) {
                p.set_param(tool, key, value).map_err(|e| e.msg)?;
                c.reload_job(pid);
                return Ok(());
            }
            // the file gets this one setting; the edits stay unsaved
            let mut kept = Project::load(&p.folder).map_err(|e| e.msg)?;
            if find(tools_of(&kept.spec), tool).is_some() {
                kept.set_param(tool, key, value.clone()).map_err(|e| e.msg)?;
            }
            if !c.dirty.contains(pid) {
                c.reload_job(pid);
                return Ok(());
            }
            let kept = c.st.store.reload(pid).map_err(|e| e.msg)?;
            if let Some(j) = c.st.job_mut(pid) {
                j.project = kept;
                let mut spec = (*j.spec).clone();
                if let Some(t) = tool_mut(&mut spec, tool) {
                    params(t).insert(key.into(), value);
                }
                j.spec = Arc::new(spec);
            }
            c.mark_dirty(pid, None);
            c.changed(pid);
            Ok(())
        })
    }
    fn reload_unless_edited(&self, p: Project, pid: &str) {
        self.s.with(|c| if c.st.job(pid).is_some_and(|j| recipe::same(&j.spec, &p.spec)) {
            c.reload_job(pid);
        });
    }
    /// The job with its unsaved edits, ready to inspect: for previews of a window's own.
    pub fn live(&self, pid: &str) -> Result<Project, String> {
        let mut p = self.s.read(|c| c.st.job(pid).map(|j| j.live())).ok_or("no such job")?;
        p.tools = p.build(&p.spec).map_err(|e| e.msg)?;
        Ok(p)
    }
}
/// The shape becomes the check's region: whether it lies elsewhere now, and
/// whether the job is unsaved even so.
fn place(t: &mut Value, shape: &Shape) -> (bool, bool) {
    let p = params(t);
    // a word nobody knows is a rectangle, and stays
    let kind = p.get("shape").and_then(Value::as_str).filter(|s| matches!(*s, "ellipse" | "polygon")).unwrap_or("rect").to_string();
    match shape {
        Shape::Rect { roi, angle } | Shape::Ellipse { roi, angle } if kind == shape.kind() => {
            let roi = json!(roi.map(|v| v as i64));
            let moved = p.get("roi").is_none_or(|r| !vs_core::py::equal(r, &roi));
            p.insert("roi".into(), roi);
            // the angle it had stays as it was, however fine
            if *angle != recipe::num(p.get("angle")) {
                p.insert("angle".into(), json!(rf(*angle, 3)));
            }
            (moved, false) // a click that moved nothing
        }
        Shape::Polygon(q) if kind == "polygon" => {
            recipe::set_polygon(p, q);
            (false, true)
        }
        _ => {
            apply_region(t, shape);
            (true, true)
        }
    }
}
fn find_result<'a>(r: &'a RunResult, id: &str) -> Option<&'a Value> {
    r.tools().iter().rev().find(|t| text(t, "tool_id") == id)
}
fn beside(v: &Value) -> Value {
    v.as_i64().map_or_else(|| json!(float(v).unwrap_or(0.0) + 20.0), |n| json!(n + 20))
}
fn tool_mut<'a>(spec: &'a mut Dict, id: &str) -> Option<&'a mut Value> {
    tools_mut(spec).iter_mut().find(|t| text(t, "id") == id)
}
/// A check's name as shown; its id when it is gone, or when `ids` (Advanced
/// mode).
fn name_in(spec: &Dict, id: &str, ids: bool) -> String {
    find(tools_of(spec), id).filter(|_| !ids).map_or(id.into(), display_name)
}
/// What a check learns from: the teach picture.
struct Teacher {
    reference: Option<Mat>,
    lens: Option<vs_engine::calibration::Lens>,
    ids: bool,
}
impl Teacher {
    fn teach(&self, spec: &mut Dict, id: &str) -> Taught {
        let Some(mut t) = find(tools_of(spec), id).cloned() else { return Taught::default() };
        let taught = recipe::teach_check(&Good { spec, reference: self.reference.as_ref(), lens: self.lens.as_ref() }, &mut t, &name_in(spec, id, self.ids));
        if let Some(at) = tool_mut(spec, id) {
            *at = t;
        }
        taught
    }
}

impl Core {
    fn shown_name(&self, pid: &str, id: &str) -> String {
        self.st.job(pid).map_or(id.into(), |j| name_in(&j.spec, id, self.advanced()))
    }
    pub(super) fn changed(&mut self, pid: &str) {
        self.camera_mode(); // a check may read the part's code now
        self.tell(Event::JobChanged { pid: pid.into() });
    }
    fn edit<R>(&mut self, pid: &str, label: Option<&str>, change: impl FnOnce(&mut Dict) -> R) -> Option<R> {
        self.touch(pid, label, |s| (change(s), false))
    }
    /// As `edit`; true with the answer: the job counts as unsaved even when the
    /// change came to nothing (a setting typed again), as in Python.
    fn touch<R>(&mut self, pid: &str, label: Option<&str>, change: impl FnOnce(&mut Dict) -> (R, bool)) -> Option<R> {
        if self.st.job(pid).is_none() || self.locked_out() {
            return None;
        }
        let j = self.st.job_mut(pid)?;
        let mut spec = (*j.spec).clone();
        let (r, always) = change(&mut spec);
        if always || !recipe::same(&spec, &j.spec) {
            j.spec = Arc::new(spec);
            self.mark_dirty(pid, label);
            self.changed(pid);
        }
        Some(r)
    }
    fn edit_taught<R>(&mut self, pid: &str, change: impl FnOnce(&mut Dict, &Teacher) -> (R, bool)) -> Option<R> {
        let ids = self.advanced();
        let t = self.st.job(pid).map(|j| Teacher { reference: j.reference.clone(), lens: j.project.lens.clone(), ids })?;
        self.touch(pid, None, |spec| change(spec, &t))
    }
    /// The state before the edit goes on the undo stack, when it differs.
    fn record(&mut self, pid: &str, label: Option<&str>) {
        let (Some(j), Some(steps)) = (self.st.job(pid), self.steps.get_mut(pid)) else { return };
        let old = self.snap.get(pid).cloned().unwrap_or_default();
        if !recipe::same(&old, &j.spec) {
            steps.push(&label.map_or_else(|| describe_change(&old, &j.spec), String::from), old, now());
            self.snap.insert(pid.into(), j.spec.clone());
        }
    }
    fn mark_dirty(&mut self, pid: &str, label: Option<&str>) {
        self.record(pid, label);
        self.dirty.insert(pid.into());
        let Some(j) = self.st.job(pid) else { return };
        if let Err(e) = editor_drafts::write(&self.st.store.root, pid, &j.project.folder, &Value::Object((*j.spec).clone()), "") {
            self.say(format!("Recovery copy failed. Save your job now. {}", crate::source::strerror(&e)), 0);
        }
    }
    pub(super) fn clear_draft(&mut self, pid: &str) {
        if let Err(e) = editor_drafts::clear(&self.st.store.root, pid) {
            self.say(format!("Could not remove recovery copy. {}", crate::source::strerror(&e)), 0);
        }
    }
    pub(super) fn clear_drafts(&mut self) {
        for pid in self.dirty.clone() {
            self.clear_draft(&pid);
        }
    }
    fn offer_draft(&mut self, pid: &str, said: &Said) -> Asked<bool> {
        let Some(j) = self.st.job(pid) else { return Ok(false) };
        let usable = |v: &Value| v.as_object().is_some_and(|s| j.project.build(s).is_ok());
        let Some((spec, note)) = editor_drafts::read(&self.st.store.root, pid, &j.project.folder, &Value::Object((*j.spec).clone()), usable) else { return Ok(true) };
        match (said.get(Q::Draft), spec) {
            (Some(Answer::No), _) => self.clear_draft(pid),
            (Some(Answer::Yes), Value::Object(spec)) => {
                if let Some(j) = self.st.job_mut(pid) {
                    j.spec = Arc::new(spec);
                }
                self.mark_dirty(pid, None);
                self.changed(pid);
            }
            _ => {
                let note = if note.is_empty() { note } else { format!("{note}\n\n") };
                return Err(Ask::new(Q::Draft, AskKind::YesNoCancel, "Recover job edits", format!(
                    "Restore the draft of {} for review?\n\n{note}Yes opens the edits as unsaved changes. Save after reviewing them.\nNo deletes the draft \
                     and opens the saved job.\nCancel keeps the draft for later.", self.st.name(pid))));
            }
        }
        Ok(true)
    }
    fn step(&mut self, pid: &str, undo: bool) -> Option<String> {
        if self.locked_out() {
            return None;
        }
        let j = self.st.jobs.iter_mut().find(|j| j.pid == pid);
        let got = j.zip(self.steps.get_mut(pid)).and_then(|(j, s)| {
            let now = j.spec.clone();
            let (spec, label) = if undo { s.undo(now) } else { s.redo(now) }?;
            j.spec = spec.clone();
            Some((spec, label))
        });
        let Some((spec, label)) = got else {
            self.say(format!("Nothing to {}", if undo { "undo" } else { "redo" }), 2000);
            return None;
        };
        self.snap.insert(pid.into(), spec);
        self.mark_dirty(pid, None);
        self.changed(pid);
        self.say(format!("{} {label}", if undo { "Undid" } else { "Redid" }), 3000);
        Some(label)
    }
    /// The recipe as it is now on disk, and read again.
    pub(super) fn write_job(&mut self, pid: &str) -> Result<(), String> {
        let j = self.st.job(pid).ok_or("no such job")?;
        let path = j.file();
        vs_store::atomic::write_json(&path, &Value::Object((*j.spec).clone()), Some(2)).map_err(|e| crate::source::os_error(&e, &path))?;
        self.st.reload_job(pid)
    }
    pub(super) fn save_job(&mut self, pid: &str) -> bool {
        if self.st.job(pid).is_none() {
            return false;
        }
        let name = self.st.name(pid);
        if let Err(e) = self.write_job(pid) {
            self.warn("Save", format!("Could not save {name}:\n{e}")); // still unsaved
            return false;
        }
        self.dirty.remove(pid);
        self.clear_draft(pid);
        self.record(pid, None);
        self.changed(pid);
        self.say(format!("Saved {name}"), 3000);
        true
    }
    pub(super) fn save_all(&mut self) -> bool {
        let ok = self.dirty.clone().iter().fold(true, |ok, pid| self.save_job(pid) && ok);
        if ok && self.dirty.is_empty() {
            self.say("All changes saved", 3000);
        }
        ok
    }
    pub(super) fn reload_job(&mut self, pid: &str) {
        if let Err(e) = self.st.reload_job(pid) {
            let name = self.st.name(pid);
            return self.warn("Reload", format!("Could not read {name}:\n{e}"));
        }
        self.record(pid, None); // a training may have changed it
        self.changed(pid);
    }
    pub(super) fn discard_changes(&mut self) {
        for pid in std::mem::take(&mut self.dirty) {
            self.clear_draft(&pid);
            self.reload_job(&pid);
        }
    }
    pub(super) fn write_keys(&mut self, pid: &str, keys: &Dict) -> bool {
        let Some(j) = self.st.job_mut(pid) else { return false };
        let spec = Arc::make_mut(&mut j.spec);
        for (k, v) in keys {
            if v.is_null() {
                spec.shift_remove(k);
            } else {
                spec.insert(k.clone(), v.clone());
            }
        }
        if let Some(s) = keys.get("image_source") {
            let s = crate::ImageSource::from_spec(Some(s));
            (j.source.mono, j.source.colour) = (s.mono, s.colour);
        }
        let ok = write_recipe_keys(&j.file(), keys);
        self.changed(pid);
        ok
    }
    fn set_reference(&mut self, pid: &str, image: &Mat, moved: bool) -> bool {
        const TITLE: &str = "Good reference";
        if self.locked_out() {
            return false;
        }
        let Some(j) = self.st.job_mut(pid) else { return false };
        if let Some(old) = j.reference.as_ref().filter(|o| (o.rows(), o.cols()) != (image.rows(), image.cols())) {
            let why = format!("That picture is {} x {}; this inspection's regions were drawn on {} x {}. Use a picture from the same camera and position.",
                              image.cols(), image.rows(), old.cols(), old.rows());
            self.warn(TITLE, why);
            return false;
        }
        if !imio::imwrite(&j.project.folder.join("reference.png"), image, &[], None) {
            let why = format!("could not write the reference image in {}", j.project.folder.display());
            self.warn(TITLE, why);
            return false;
        }
        j.reference = Some(image.clone());
        // the part lies elsewhere on this picture: every region goes with it,
        // by the transform the fixture found
        let by = j.last.as_ref().filter(|_| moved).filter(|r| recipe::fixture_moved(&r.json))
            .and_then(|r| recipe::spaces_for(&r.json).first().and_then(|s| recipe::affine(&s.1)));
        if let Some(m) = by {
            recipe::move_regions(tools_mut(Arc::make_mut(&mut j.spec)), m);
            self.mark_dirty(pid, None);
        }
        self.changed(pid);
        let more = if by.is_some() { ", and every box moved with the part" } else { "" };
        self.say(format!("Teach picture replaced{more} - every check now compares with this picture"), 8000);
        true
    }
}
