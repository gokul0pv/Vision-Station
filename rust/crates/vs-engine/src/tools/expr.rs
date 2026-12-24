//! The small language of Results Analysis: numbers, comparisons, arithmetic,
//! and / or / not, abs / min / max / round, and `check.value`. Written the way
//! Python writes it, and nothing else of Python's is understood.
use crate::py::{self, quoted};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
}
use Val::*;
impl Val {
    pub fn from_json(v: &Value) -> Option<Val> {
        Some(match v {
            Value::Bool(b) => Bool(*b),
            Value::String(s) => Str(s.clone()),
            Value::Number(n) => n.as_i64().map_or_else(|| Float(n.as_f64().unwrap_or(f64::NAN)), Int),
            _ => return None,
        })
    }
    pub fn to_json(&self) -> Value {
        match self {
            Int(i) => (*i).into(),
            Float(f) => Value::from(*f),
            Str(s) => s.clone().into(),
            Bool(b) => (*b).into(),
        }
    }
    pub fn truthy(&self) -> bool {
        match self {
            Int(i) => *i != 0,
            Float(f) => *f != 0.0,
            Str(s) => !s.is_empty(),
            Bool(b) => *b,
        }
    }
    fn kind(&self) -> &'static str {
        match self {
            Int(_) => "int",
            Float(_) => "float",
            Str(_) => "str",
            Bool(_) => "bool",
        }
    }
    fn int(&self) -> Option<i64> {
        match self {
            Int(i) => Some(*i),
            Bool(b) => Some(*b as i64),
            _ => None,
        }
    }
    fn num(&self) -> Option<f64> {
        match self {
            Float(f) => Some(*f),
            Str(_) => None,
            _ => self.int().map(|i| i as f64),
        }
    }
}

#[derive(Debug, Clone)]
enum Node {
    Const(Val),
    Ref(String, String),
    Bools(bool, Vec<Node>),
    Not(Box<Node>),
    Sign(bool, Box<Node>),
    Bin(&'static str, Box<Node>, Box<Node>),
    Cmp(Box<Node>, Vec<(&'static str, Node)>),
    Call(String, Vec<Node>),
    /// understood, but not allowed
    Other(&'static str),
}
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(Val),
    Text(String),
    Name(String),
    Op(&'static str),
}

const BAD: &str = "not a valid expression: invalid syntax";
const OPS: &[&str] = &["**", "//", "<=", ">=", "==", "!=", "<", ">", "+", "-", "*", "/", "%", "(", ")", ",", ".", "[", "]"];

fn tokens(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let (mut i, mut out) = (0, vec![]);
    'next: while i < c.len() {
        if c[i].is_whitespace() {
            i += 1;
            continue;
        }
        let digit = |k: usize| c.get(k).is_some_and(char::is_ascii_digit);
        if digit(i) || (c[i] == '.' && digit(i + 1)) {
            let from = i;
            let mut float = false;
            while digit(i) || c.get(i) == Some(&'_') {
                i += 1;
            }
            if c.get(i) == Some(&'.') {
                float = true;
                i += 1;
                while digit(i) || c.get(i) == Some(&'_') {
                    i += 1;
                }
            }
            if matches!(c.get(i), Some('e' | 'E')) && (digit(i + 1) || (matches!(c.get(i + 1), Some('+' | '-')) && digit(i + 2))) {
                float = true;
                i += 2;
                while digit(i) {
                    i += 1;
                }
            }
            let t: String = c[from..i].iter().collect();
            if c.get(i).is_some_and(|x| x.is_alphanumeric()) || t.ends_with('_')
                || (!float && t.len() > 1 && t.starts_with('0') && t.chars().any(|x| !matches!(x, '0' | '_'))) {
                return Err(BAD.into());
            }
            let t = t.replace('_', "");
            out.push(Tok::Num(match t.parse::<i64>() {
                Ok(n) if !float => Int(n),
                _ => Float(t.parse().map_err(|_| BAD.to_string())?),
            }));
            continue;
        }
        if c[i].is_alphabetic() || c[i] == '_' {
            let from = i;
            while c.get(i).is_some_and(|x| x.is_alphanumeric() || *x == '_') {
                i += 1;
            }
            out.push(Tok::Name(c[from..i].iter().collect()));
            continue;
        }
        if matches!(c[i], '\'' | '"') {
            let (q, mut t) = (c[i], String::new());
            i += 1;
            while i < c.len() && c[i] != q {
                if c[i] == '\\' && i + 1 < c.len() {
                    i += 1;
                    t.push(match c[i] {
                        'n' => '\n',
                        't' => '\t',
                        x => x,
                    });
                } else {
                    t.push(c[i]);
                }
                i += 1;
            }
            if i >= c.len() {
                return Err(BAD.into());
            }
            i += 1;
            out.push(Tok::Text(t));
            continue;
        }
        for o in OPS {
            if o.chars().enumerate().all(|(k, x)| c.get(i + k) == Some(&x)) {
                out.push(Tok::Op(o));
                i += o.len();
                continue 'next;
            }
        }
        return Err(BAD.into());
    }
    Ok(out)
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
    depth: usize,
}
type Parsed = Result<Node, String>;
impl Parser {
    fn op(&mut self, o: &str) -> bool {
        let hit = matches!(self.t.get(self.i), Some(Tok::Op(x)) if *x == o);
        self.i += hit as usize;
        hit
    }
    fn word(&mut self, w: &str) -> bool {
        let hit = matches!(self.t.get(self.i), Some(Tok::Name(x)) if x == w);
        self.i += hit as usize;
        hit
    }
    fn whole(&mut self) -> Parsed {
        self.depth += 1;
        if self.depth > 90 {
            return Err("not a valid expression: too many nested parentheses".into());
        }
        let n = self.bools(true)?;
        self.depth -= 1;
        if self.word("if") {
            self.bools(true)?;
            if !self.word("else") {
                return Err("not a valid expression: expected 'else' after 'if' expression".into());
            }
            self.whole()?;
            return Ok(Node::Other("IfExp"));
        }
        Ok(n)
    }
    fn bools(&mut self, or: bool) -> Parsed {
        let sub = |s: &mut Self| if or { s.bools(false) } else { s.not() };
        let mut v = vec![sub(self)?];
        while self.word(if or { "or" } else { "and" }) {
            v.push(sub(self)?);
        }
        Ok(if v.len() == 1 { v.remove(0) } else { Node::Bools(!or, v) })
    }
    fn not(&mut self) -> Parsed {
        if self.word("not") {
            return Ok(Node::Not(Box::new(self.not()?)));
        }
        let left = self.sum()?;
        let mut rest = vec![];
        loop {
            let o = ["<=", ">=", "==", "!=", "<", ">"].into_iter().find(|o| self.op(o));
            let o = match o {
                Some(o) => o,
                None if self.word("in") => "in",
                None if self.word("is") => {
                    self.word("not");
                    "is"
                }
                None if matches!(self.t.get(self.i..self.i + 2), Some([Tok::Name(a), Tok::Name(b)]) if a == "not" && b == "in") => {
                    self.i += 2;
                    "in"
                }
                None => break,
            };
            rest.push((o, self.sum()?));
        }
        Ok(if rest.is_empty() { left } else { Node::Cmp(Box::new(left), rest) })
    }
    fn sum(&mut self) -> Parsed {
        let mut a = self.product()?;
        while let Some(o) = ["+", "-"].into_iter().find(|o| self.op(o)) {
            a = Node::Bin(o, Box::new(a), Box::new(self.product()?));
        }
        Ok(a)
    }
    fn product(&mut self) -> Parsed {
        let mut a = self.sign()?;
        while let Some(o) = ["*", "//", "/", "%"].into_iter().find(|o| self.op(o)) {
            a = Node::Bin(o, Box::new(a), Box::new(self.sign()?));
        }
        Ok(a)
    }
    fn sign(&mut self) -> Parsed {
        for (o, minus) in [("-", true), ("+", false)] {
            if self.op(o) {
                self.depth += 1;
                if self.depth > 90 {
                    return Err(BAD.into());
                }
                let n = self.sign()?;
                self.depth -= 1;
                return Ok(Node::Sign(minus, Box::new(n)));
            }
        }
        let a = self.atom()?;
        if self.op("**") {
            return Ok(Node::Bin("**", Box::new(a), Box::new(self.sign()?)));
        }
        Ok(a)
    }
    fn atom(&mut self) -> Parsed {
        let t = self.t.get(self.i).cloned().ok_or(BAD)?;
        self.i += 1;
        let mut name = None;
        let mut n = match t {
            Tok::Num(v) => Node::Const(v),
            Tok::Text(mut s) => {
                while let Some(Tok::Text(more)) = self.t.get(self.i) {
                    s += more;
                    self.i += 1;
                }
                Node::Const(Str(s))
            }
            Tok::Name(w) => match w.as_str() {
                "True" => Node::Const(Bool(true)),
                "False" => Node::Const(Bool(false)),
                "None" => Node::Other("Constant"),
                "and" | "or" | "not" | "if" | "else" | "in" | "is" | "for" | "import" | "return" | "def" | "class"
                | "while" | "with" | "as" | "pass" | "lambda" => return Err(BAD.into()),
                _ => {
                    name = Some(w);
                    Node::Other("Name")
                }
            },
            Tok::Op("(") => {
                if self.op(")") {
                    Node::Other("Tuple")
                } else {
                    let n = self.whole()?;
                    if self.op(",") {
                        while !self.op(")") {
                            self.whole()?;
                            if !self.op(",") && !matches!(self.t.get(self.i), Some(Tok::Op(")"))) {
                                return Err(BAD.into());
                            }
                        }
                        Node::Other("Tuple")
                    } else if self.op(")") {
                        n
                    } else {
                        return Err(BAD.into());
                    }
                }
            }
            Tok::Op("[") => {
                self.args("]")?;
                Node::Other("List")
            }
            _ => return Err(BAD.into()),
        };
        loop {
            if self.op(".") {
                let Some(Tok::Name(k)) = self.t.get(self.i).cloned() else { return Err(BAD.into()) };
                self.i += 1;
                n = match name.take() {
                    Some(w) => Node::Ref(w, k),
                    None => Node::Other("Attribute"),
                };
            } else if self.op("(") {
                let a = self.args(")")?;
                n = match name.take() {
                    Some(w) if ["abs", "min", "max", "round"].contains(&w.as_str()) => Node::Call(w, a),
                    _ => Node::Other("Call"),
                };
            } else if self.op("[") {
                self.args("]")?;
                name = None;
                n = Node::Other("Subscript");
            } else {
                return Ok(n);
            }
        }
    }
    fn args(&mut self, end: &str) -> Result<Vec<Node>, String> {
        let mut v = vec![];
        while !self.op(end) {
            v.push(self.whole()?);
            if !self.op(",") && !matches!(self.t.get(self.i), Some(Tok::Op(x)) if *x == end) {
                return Err(BAD.into());
            }
        }
        Ok(v)
    }
}
fn parse(s: &str) -> Parsed {
    let mut p = Parser { t: tokens(s)?, i: 0, depth: 0 };
    let n = p.whole()?;
    if p.op(",") {
        return Ok(Node::Other("Tuple"));
    }
    if p.i < p.t.len() { Err(BAD.into()) } else { Ok(n) }
}

/// The `check.value` names an expression reads, nearest the top first.
pub fn references(s: &str) -> Result<Vec<(String, String)>, String> {
    let mut queue = std::collections::VecDeque::from([parse(s)?]);
    let mut out = vec![];
    while let Some(n) = queue.pop_front() {
        match n {
            Node::Ref(a, b) => out.push((a, b)),
            Node::Bools(_, v) | Node::Call(_, v) => queue.extend(v),
            Node::Not(a) | Node::Sign(_, a) => queue.push_back(*a),
            Node::Bin(_, a, b) => queue.extend([*a, *b]),
            Node::Cmp(a, v) => {
                queue.push_back(*a);
                queue.extend(v.into_iter().map(|x| x.1));
            }
            Node::Const(_) | Node::Other(_) => {}
        }
    }
    Ok(out)
}

pub fn evaluate(s: &str, look: &dyn Fn(&str, &str) -> Option<Val>) -> Result<Val, String> {
    ev(&parse(s)?, look)
}
fn ev(n: &Node, look: &dyn Fn(&str, &str) -> Option<Val>) -> Result<Val, String> {
    Ok(match n {
        Node::Const(v) => v.clone(),
        Node::Ref(a, b) => look(a, b).ok_or_else(|| format!("{a}.{b} has no value"))?,
        Node::Bools(and, v) => {
            // every part is worked out, so a missing value always shows
            let v = v.iter().map(|x| ev(x, look).map(|x| x.truthy())).collect::<Result<Vec<_>, _>>()?;
            Bool(if *and { v.iter().all(|x| *x) } else { v.iter().any(|x| *x) })
        }
        Node::Not(a) => Bool(!ev(a, look)?.truthy()),
        Node::Sign(minus, a) => {
            let v = ev(a, look)?;
            match (v.int(), &v) {
                (Some(i), _) => if *minus { i.checked_neg().map_or(Float(-(i as f64)), Int) } else { Int(i) },
                (_, Float(f)) => Float(if *minus { -f } else { *f }),
                _ => return Err(format!("TypeError: bad operand type for unary {}: 'str'", if *minus { '-' } else { '+' })),
            }
        }
        Node::Bin(o, a, b) => bin(o, ev(a, look)?, ev(b, look)?)?,
        Node::Cmp(a, rest) => {
            let mut l = ev(a, look)?;
            for (o, b) in rest {
                if matches!(*o, "in" | "is") {
                    return Err("comparison not allowed".into());
                }
                let r = ev(b, look)?;
                if !cmp(o, &l, &r)? {
                    return Ok(Bool(false));
                }
                l = r;
            }
            Bool(true)
        }
        Node::Call(f, a) => {
            let v = a.iter().map(|x| ev(x, look)).collect::<Result<Vec<_>, _>>()?;
            call(f, v)?
        }
        Node::Other(k) => return Err(format!("not allowed in an expression: {k}")),
    })
}
fn cmp(o: &str, a: &Val, b: &Val) -> Result<bool, String> {
    use std::cmp::Ordering::*;
    let ord = match (a, b) {
        (Str(a), Str(b)) => Some(a.cmp(b)),
        _ => match (a.int(), b.int(), a.num(), b.num()) {
            (Some(x), Some(y), ..) => Some(x.cmp(&y)),
            (_, _, Some(x), Some(y)) => x.partial_cmp(&y),
            _ if o == "==" => return Ok(false),
            _ if o == "!=" => return Ok(true),
            _ => return Err(format!("TypeError: '{o}' not supported between instances of '{}' and '{}'", a.kind(), b.kind())),
        },
    };
    Ok(match o {
        "<" => ord == Some(Less),
        "<=" => matches!(ord, Some(Less | Equal)),
        ">" => ord == Some(Greater),
        ">=" => matches!(ord, Some(Greater | Equal)),
        "==" => ord == Some(Equal),
        _ => ord != Some(Equal),
    })
}
fn bin(o: &str, a: Val, b: Val) -> Result<Val, String> {
    if o == "//" {
        return Err("not allowed in an expression: BinOp".into());
    }
    if let (Str(x), Str(y), "+") = (&a, &b, o) {
        return Ok(Str(format!("{x}{y}")));
    }
    if let (Some(x), Some(y)) = (a.int(), b.int()) {
        let whole = match o {
            "+" => x.checked_add(y),
            "-" => x.checked_sub(y),
            "*" => x.checked_mul(y),
            "%" if y == 0 => return Err("ZeroDivisionError: integer modulo by zero".into()),
            "%" => Some(((x as i128 % y as i128 + y as i128) % y as i128) as i64),
            "**" if y >= 0 => x.checked_pow(y.min(u32::MAX as i64) as u32),
            _ => None,
        };
        if let Some(w) = whole {
            return Ok(Int(w));
        }
    }
    let (Some(x), Some(y)) = (a.num(), b.num()) else {
        let o = if o == "**" { "** or pow()" } else { o };
        return Err(format!("TypeError: unsupported operand type(s) for {o}: '{}' and '{}'", a.kind(), b.kind()));
    };
    let ints = a.int().is_some() && b.int().is_some();
    Ok(Float(match o {
        "+" => x + y,
        "-" => x - y,
        "*" => x * y,
        "/" if y == 0.0 => return Err(format!("ZeroDivisionError: {}division by zero", if ints { "" } else { "float " })),
        "/" => x / y,
        "%" if y == 0.0 => return Err("ZeroDivisionError: float modulo".into()),
        "%" => {
            let m = x % y;
            if m != 0.0 && (m < 0.0) != (y < 0.0) { m + y } else { m }
        }
        _ if x == 0.0 && y < 0.0 => return Err("ZeroDivisionError: 0.0 cannot be raised to a negative power".into()),
        _ => x.powf(y),
    }))
}
fn call(f: &str, v: Vec<Val>) -> Result<Val, String> {
    match (f, v.as_slice()) {
        ("abs", [a]) => Ok(match (a.int(), a.num()) {
            (Some(i), _) => i.checked_abs().map_or(Float((i as f64).abs()), Int),
            (_, Some(x)) => Float(x.abs()),
            _ => return Err("TypeError: bad operand type for abs(): 'str'".into()),
        }),
        ("min" | "max", [a, rest @ ..]) if !rest.is_empty() => {
            let mut best = a;
            for x in rest {
                if cmp(if f == "min" { "<" } else { ">" }, x, best)? {
                    best = x;
                }
            }
            Ok(best.clone())
        }
        ("min" | "max", [a]) if a.num().is_some() => Err(format!("TypeError: '{}' object is not iterable", a.kind())),
        ("round", [a]) => match (a.int(), a.num()) {
            (Some(i), _) => Ok(Int(i)),
            (_, Some(x)) => Ok(Int(py::ri(x))),
            _ => Err(format!("TypeError: type {} doesn't define __round__ method", a.kind())),
        },
        ("round", [a, d]) => match (a.num(), d.int()) {
            (Some(x), Some(n)) if n >= 0 => Ok(if a.int().is_some() { Int(x as i64) } else { Float(py::rf(x, n as usize)) }),
            _ => Err(format!("TypeError: {} object cannot be interpreted as an integer", quoted(d.kind()))),
        },
        _ => Err(format!("TypeError: {f} expected at least 1 argument, got {}", v.len())),
    }
}
