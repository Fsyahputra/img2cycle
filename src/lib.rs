use wasm_bindgen::prelude::*;

/// Sanity-check function to verify the WASM toolchain works end to end.
#[wasm_bindgen]
pub fn greet(name: &str) -> String {
    format!("Hello, {name}! from img2cycle (Rust -> WASM)")
}
