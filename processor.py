# pyright: reportMissingImports=false

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from unirig_ext import bootstrap, io, metadata, pipeline  # noqa: E402
from unirig_ext.generation_profile import normalize_generation_profile  # noqa: E402
from unirig_ext.metadata_mode import normalize_metadata_mode  # noqa: E402


def _send(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _progress(percent: int, label: str) -> None:
    _send({"type": "progress", "percent": int(percent), "label": label})


def _log(message: str) -> None:
    _send({"type": "log", "message": message})


def _read_payload() -> dict[str, object]:
    raw = sys.stdin.readline()
    if not raw:
        raise ValueError("Processor expected one JSON line on stdin.")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Processor stdin is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Processor payload must be a JSON object.")
    return payload


def _require_object(payload: dict, key: str) -> dict:
    value = payload.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise bootstrap.ProtocolError(f"'{key}' must be a JSON object.")
    return value


def _public_error_message(exc: Exception) -> str:
    if isinstance(exc, pipeline.PipelineError):
        return pipeline.public_error_message(exc)
    return str(exc)


def _resolve_workspace_dir(payload: dict[str, object]) -> Path | None:
    workspace_dir = payload.get("workspaceDir")
    if workspace_dir is None:
        return None
    if not isinstance(workspace_dir, str):
        raise bootstrap.ProtocolError("'workspaceDir' must be a string when provided.")

    candidate = workspace_dir.strip()
    if not candidate:
        return None

    resolved = Path(candidate).expanduser()
    if not resolved.is_absolute():
        raise bootstrap.ProtocolError("'workspaceDir' must be an absolute path when provided.")
    if resolved.exists() and not resolved.is_dir():
        raise bootstrap.ProtocolError("'workspaceDir' must point to a directory when provided.")
    if not resolved.exists():
        return None
    return resolved.resolve()


def _reserve_graphics_memory() -> None:
    """Use this workspace's optional broker without making the extension machine-specific."""

    try:
        workspace_root = ROOT.parents[2]
    except IndexError:
        return
    broker_path = workspace_root / "vram.py"
    if not broker_path.is_file():
        return

    try:
        spec = importlib.util.spec_from_file_location("modly_vram_broker", broker_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load {broker_path}")
        broker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(broker)
        ok, why = broker.free(need_gb=14.0, wait_s=180)
        if not ok:
            raise pipeline.PipelineError(
                "UniRig could not reserve enough graphics memory and did not start. "
                f"{why}"
            )
        _log("graphics memory: " + why)
    except pipeline.PipelineError:
        raise
    except Exception as exc:
        raise pipeline.PipelineError(
            "UniRig could not reserve enough graphics memory and did not start. "
            f"The workspace graphics-memory check failed: {exc}"
        ) from exc


def main() -> int:
    try:
        payload = _read_payload()
        input_payload = _require_object(payload, "input")
        params = _require_object(payload, "params")
        metadata_mode = normalize_metadata_mode(params)
        generation_profile = normalize_generation_profile(params)
        workspace_dir = _resolve_workspace_dir(payload)
        node_id = input_payload.get("nodeId") or payload.get("nodeId") or ""

        if node_id != "rig-mesh":
            raise bootstrap.ProtocolError(
                f"Unsupported nodeId '{node_id}'. This MVP only exposes 'rig-mesh'."
            )

        file_path = input_payload.get("filePath")
        if not file_path:
            raise bootstrap.ProtocolError("rig-mesh requires input.filePath.")

        mesh_path = io.validate_mesh_input(Path(file_path))
        output_path = io.resolve_output_path(mesh_path, workspace_dir)
        bootstrap.reject_private_contracts(payload, params)
        context = bootstrap.ensure_ready()

        _progress(5, "bootstrap ready")
        _log(f"Running {context.extension_id}/{node_id}")

        # UniRig swallows CUDA OOM during inference and otherwise looks like a
        # missing-output bug. A workspace may provide its broker at its root.
        _reserve_graphics_memory()

        validated_output = pipeline.run(
            mesh_path=mesh_path,
            params=params,
            context=context,
            progress=_progress,
            log=_log,
            workspace_dir=workspace_dir,
            generation_profile=generation_profile,
        )

        staged_output = validated_output.with_name(output_path.name)
        io.copy_file(validated_output, staged_output)
        staged_sidecar = metadata.write_sidecar(
            output_path=staged_output,
            input_path=mesh_path,
            seed=int(params.get("seed", 12345)),
            context=context,
            metadata_mode=metadata_mode,
            generation_profile=generation_profile,
        )
        io.publish_output_bundle(
            source_output=staged_output,
            source_sidecar=staged_sidecar,
            output_path=output_path,
        )
        _progress(98, "output published")
        _send({"type": "done", "result": {"filePath": str(output_path)}})
        return 0
    except Exception as exc:  # pragma: no cover - exercised through protocol tests
        _send({"type": "error", "message": _public_error_message(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
