//! The part of Vision Station that needs no pictures: rules, recipes, reports.
//! Each module is a port of the Python module of the same name and is compared
//! with it case by case (`tests/agree.rs`).
pub mod barcode;
pub mod board_cycle;
pub mod history;
pub mod py;
pub mod pyjson;
pub mod pyrandom;
pub mod schema;
pub mod terminals;
pub mod xml_report;
