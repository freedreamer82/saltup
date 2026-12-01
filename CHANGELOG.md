# Changelog

All notable changes to saltup are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [0.10.0] - 2026-12-01

### Added
- `class_agnostic_nms` option on every YOLO implementation (anchor-based, Ultralytics, DAMO, NAS), forwarded by `YoloFactory`. `False` (default) runs NMS per class; `True` runs one NMS over all classes.
- `class_ids` argument on `bbox.nms` and `class_agnostic` argument on `tiny_anchors_based_nms`.
- Post-process hooks: `BaseYolo.register_hook(YoloHookEvent.POSTPROCESS_END, hook)` returns a `HookHandle`. A hook receives `(model, raw_output, boxes, extras)` and may return a dict, merged into `YoloOutput.get_metadata()`. Generic `HookRegistry` and `HookHandle` in `saltup/ai/hooks.py`. See `docs/hooks.md`.
- A custom post-process may return `(boxes, extras)` to pass internal values to the hooks.
- `evaluate()` forwards `preprocess` and `postprocess` to `run()`, so a custom post-process can be evaluated.

### Changed
- **Behaviour change:** `YoloUltralytics`, `YoloDamo` and `YoloNas` now run per-class NMS by default, like the original libraries. They used to run a global NMS, so they may return more boxes where objects of different classes overlap. Pass `class_agnostic_nms=True` for the old behaviour. The anchor-based model is unchanged.
- `BaseYolo.postprocess` and `YoloOutput` are typed with the `(BBox, class_id, score)` tuples every implementation returns.
- Object detection, YOLO and training callback modules are fully typed (0 Pyright errors in basic mode on the touched modules) and use one signature style.
- `_KerasCallbackAdapter` builds its context in one helper, tolerates `params` being `None` and raises a clear error when it must clone a model Keras has not attached.

### Fixed
- `YoloAnchorsBased.preprocess` and `YoloNas.preprocess` read a non-square ndarray input as (width, height) instead of (height, width).
- `YoloFactory` failed with anchors given as a list or tuple.
- `BBox.get_data` ignored the requested format.
- Drawing helpers passed float coordinates to OpenCV.

[0.10.0]: https://github.com/freedreamer82/saltup/compare/v0.9.16...v0.10.0
