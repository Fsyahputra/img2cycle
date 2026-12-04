# img2cycle

Image processing pipeline written in Rust and compiled to WebAssembly (WASM).

## Toolchain

- Rust (stable) via `rustup`
- Target: `wasm32-unknown-unknown`
- Build tool: `wasm-pack`

## Build

```sh
# Native check
cargo check

# WASM package (outputs to ./pkg)
wasm-pack build --target web
```

## Develop

```sh
wasm-pack build --target web --dev
# serve the project root with any static server, e.g.:
python3 -m http.server 8000
```
