# chws

Hardware selector for local models: probes the machine, picks a back end and a device, and keeps the model files in one store.

One workspace, four crates:

- `chws`: the selector. Hardware probing, the back-end interface, device selection with fallback, the model store, conformance tests for back ends.
- `cnnx`: the ONNX back end.
- `cggf`: the GGUF back end.
- `cmlx`: the MLX back end.

Licensed under `LGPL-3.0-only WITH LGPL-3.0-linking-exception`; see `LICENSE.md`.
