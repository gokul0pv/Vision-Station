//! What goes in and out of a canvas.
use crate::geom::P;

pub type Roi = [i64; 4];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mods {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
}
impl std::ops::BitOr for Mods {
    type Output = Mods;
    fn bitor(self, o: Mods) -> Mods {
        Mods { shift: self.shift | o.shift, ctrl: self.ctrl | o.ctrl, alt: self.alt | o.alt }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

/// The keys a canvas knows. Everything else goes to the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Space,
    Left,
    Right,
    Up,
    Down,
    PageUp,
    PageDown,
    Return,
    Escape,
    Delete,
    Backspace,
    /// a letter (upper case), a digit or one of `[ ] = + -`
    Char(char),
}

/// What the pointer does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// select and edit areas; held on the picture it pans
    #[default]
    Select,
    Hand,
    DrawRect,
    DrawEllipse,
    DrawPolygon,
    /// a measuring line, from press to release
    DrawLine,
}
impl Mode {
    pub fn is_draw(self) -> bool {
        !matches!(self, Mode::Select | Mode::Hand)
    }
    /// Python's name
    pub fn name(self) -> &'static str {
        match self {
            Mode::Select => "select",
            Mode::Hand => "hand",
            Mode::DrawRect => "draw_rect",
            Mode::DrawEllipse => "draw_ellipse",
            Mode::DrawPolygon => "draw_polygon",
            Mode::DrawLine => "draw_line",
        }
    }
    pub fn from_name(s: &str) -> Option<Mode> {
        [Mode::Select, Mode::Hand, Mode::DrawRect, Mode::DrawEllipse, Mode::DrawPolygon, Mode::DrawLine]
            .into_iter().find(|m| m.name() == s)
    }
}

/// Which areas can be edited: the checks' or the training labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layer {
    #[default]
    Tools,
    Labels,
}

/// Which areas show their name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LabelPolicy {
    /// the selected ones and those that did not pass
    #[default]
    Smart,
    All,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cursor {
    #[default]
    Arrow,
    Cross,
    OpenHand,
    ClosedHand,
    SizeAll,
    SizeHor,
    SizeVer,
    /// top left to bottom right
    SizeFDiag,
    SizeBDiag,
    Rotate,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Drawn {
    Rect(Roi),
    Ellipse(Roi),
    Polygon(Vec<P>),
    Line(P, P),
}
impl Drawn {
    /// Python's (kind, geometry)
    pub fn to_json(&self) -> (&'static str, serde_json::Value) {
        let pts = |p: &[P]| serde_json::json!({ "points": p.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>() });
        match self {
            Drawn::Rect(r) => ("rect", serde_json::json!({ "roi": r })),
            Drawn::Ellipse(r) => ("ellipse", serde_json::json!({ "roi": r })),
            Drawn::Polygon(p) => ("polygon", pts(p)),
            Drawn::Line(a, b) => ("line", pts(&[*a, *b])),
        }
    }
}

/// The picture's pixel under the pointer.
#[derive(Debug, Clone, PartialEq)]
pub struct Pixel {
    pub x: i64,
    pub y: i64,
    /// "R 1  G 2  B 3", or one number for a grey picture
    pub value: String,
}

/// Python's signals, in the order they were sent.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// a drag, resize or turn starts: take the undo snapshot now ("move region"...)
    EditBegan(String),
    /// while dragging
    LiveGeometry(String, Roi),
    /// after it
    GeometryCommitted(String, Roi),
    AngleChanged(String, f64),
    PolygonCommitted(String, Vec<P>),
    SelectionChanged(Vec<String>),
    DuplicateRequested(Vec<String>),
    DeleteRequested(Vec<String>),
    /// Delete with nothing selected
    DeleteNothing,
    LockChanged(String, bool),
    /// align, distribute, match size, rotate: the command's name
    Arranged(String),
    ShapeDrawn(Drawn),
    LabelAdded(i64, Roi),
    LabelsEdited,
    /// chosen with a key
    ModeChanged(Mode),
    /// Esc with nothing being drawn
    Escaped,
    ZoomChanged(f64),
    PixelInfo(Option<Pixel>),
    StatusText(String),
    /// an extra box: clicked without a drag
    ExtraClicked(u64),
    /// an extra box: moved, resized or turned (box before its turn, degrees)
    ExtraChanged(u64, Roi, f64),
    /// VisionDisplay: another record was chosen
    RecordChanged(String),
    /// VisionDisplay: a tool was chosen on the rail or with its key
    ModeSet(Mode),
    /// VisionDisplay: a drawing tool is about to be used (Python's before_draw);
    /// the window switches to the teach picture now
    BeforeDraw,
    /// VisionDisplay: the note's button
    NoteAction,
    /// the left button pressed twice on the picture, where `canvas.double_click_opens` is set
    DoubleClicked,
}

/// One line of the right-click menu.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuItem {
    pub text: String,
    pub shortcut: String,
    pub icon: &'static str,
    pub enabled: bool,
    /// None: a separator, or the title of `children`
    pub command: Option<Command>,
    pub children: Vec<MenuItem>,
}
impl MenuItem {
    pub fn separator() -> MenuItem {
        MenuItem { text: String::new(), shortcut: String::new(), icon: "", enabled: false, command: None, children: vec![] }
    }
    pub fn is_separator(&self) -> bool {
        self.text.is_empty()
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Command {
    Duplicate,
    Delete,
    Rotate(f64),
    Straighten,
    Arrange(&'static str),
    Lock(bool),
    ZoomToSelection,
    SelectAll,
    Fit,
    ActualSize,
}
