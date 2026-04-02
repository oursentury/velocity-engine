mod engine;
mod executor;
mod observer;
mod provider;

use crate::provider::providerengine;
use std::path::Path;

#[tokio::main]
async fn main() {
    let handle = providerengine::initialize(configs, Path::new("outputs")).await;
    let mut engine_rx = handle.subscribe(); // engine/parser.rs reads this
    let mut executor_rx = handle.subscribe(); // executor/execbybit.rs reads this
}
