//! Which rows of a tree show: the Tree control is given a flat list, this
//! makes it from nodes with children.
use std::collections::HashSet;

pub struct Node<T> {
    pub id: String,
    pub data: T,
    pub children: Vec<Node<T>>,
}

pub struct Line<'a, T> {
    pub node: &'a Node<T>,
    pub depth: i32,
    pub open: bool,
}

/// The rows to show, top to bottom; `open` holds the ids that are unfolded.
pub fn lines<'a, T>(nodes: &'a [Node<T>], open: &HashSet<String>) -> Vec<Line<'a, T>> {
    fn add<'a, T>(nodes: &'a [Node<T>], open: &HashSet<String>, depth: i32, out: &mut Vec<Line<'a, T>>) {
        for n in nodes {
            let is_open = !n.children.is_empty() && open.contains(&n.id);
            out.push(Line { node: n, depth, open: is_open });
            if is_open {
                add(&n.children, open, depth + 1, out);
            }
        }
    }
    let mut out = Vec::new();
    add(nodes, open, 0, &mut out);
    out
}
