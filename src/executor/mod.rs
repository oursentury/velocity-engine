//! # `executor/mod.rs`
//!
//! The **Executor** is the order-execution and account-management layer of
//! the Velocity Engine.

pub mod account;
pub mod clientexec;
pub mod logger;
pub mod position;
pub mod risk;

pub use account::AccountState;
pub use clientexec::executor::{
    Executor, ExecutorConfig, ExecutorError, FillEvent, SyncEvent, TradeRecord,
};
pub use clientexec::{now_secs, TsSec};
pub use logger::TradeLogger;
pub use position::PositionManager;
pub use risk::{RiskConfig, RiskManager};
