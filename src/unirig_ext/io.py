from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .bootstrap import RuntimeContext, UniRigError, stage_environment
from .gltf_skin_analysis import GltfSkinAnalysisError, read_glb_container


DIRECT_INPUT_SUFFIXES = {".obj", ".glb", ".vrm"}
CONVERTIBLE_INPUT_SUFFIXES = {".gltf", ".stl", ".ply"}
SUPPORTED_SUFFIXES = DIRECT_INPUT_SUFFIXES | CONVERTIBLE_INPUT_SUFFIXES
UNVERIFIABLE_CLEAN_INPUT_SUFFIXES = {".fbx"}
WORKSPACE_GLB_NORMALIZE_SUFFIXES = {".glb", ".gltf"}


class InputValidationError(UniRigError):
    pass


class OutputPublicationError(UniRigError):
    pass


def validate_mesh_input(mesh_path: Path) -> Path:
    mesh_path = Path(mesh_path).expanduser().resolve()
    if not mesh_path.exists():
        raise InputValidationError(f"Input mesh does not exist: {mesh_path}")
    if not mesh_path.is_file():
        raise InputValidationError(f"Input mesh is not a file: {mesh_path}")
    suffix = mesh_path.suffix.lower()
    if suffix in UNVERIFIABLE_CLEAN_INPUT_SUFFIXES:
        raise InputValidationError(
            "FBX input is not accepted because this wrapper cannot yet prove that it contains clean geometry "
            "without an armature or animation. Export an unrigged GLB first."
        )
    if suffix not in SUPPORTED_SUFFIXES:
        raise InputValidationError(
            f"Unsupported mesh format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    _reject_existing_skin(mesh_path)
    return mesh_path


def _reject_existing_skin(mesh_path: Path) -> None:
    suffix = mesh_path.suffix.lower()
    if suffix not in {".glb", ".gltf", ".vrm"}:
        return
    try:
        if suffix in {".glb", ".vrm"}:
            gltf = read_glb_container(mesh_path).json
        else:
            gltf = json.loads(mesh_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, GltfSkinAnalysisError) as exc:
        raise InputValidationError(f"Input mesh container is invalid: {mesh_path}. {exc}") from exc
    skins = gltf.get("skins") if isinstance(gltf, dict) else None
    if isinstance(skins, list) and skins:
        raise InputValidationError(
            "Input mesh already contains a skin/rig. Remove the existing rig and animations before running UniRig; "
            "re-rigging a skinned file produces a wrong skeleton."
        )
    animations = gltf.get("animations") if isinstance(gltf, dict) else None
    if isinstance(animations, list) and animations:
        raise InputValidationError(
            "Input mesh contains animation data. Export clean geometry without rigs or animation clips before running UniRig."
        )
    _reject_multiple_renderable_meshes(gltf)


def _reject_multiple_renderable_meshes(gltf: dict) -> None:
    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    renderable_mesh_indices = {
        mesh_index
        for mesh_index, mesh in enumerate(meshes)
        if isinstance(mesh, dict)
        and any(
            isinstance(primitive, dict)
            and isinstance(primitive.get("attributes"), dict)
            and "POSITION" in primitive["attributes"]
            for primitive in mesh.get("primitives", [])
        )
    }
    nodes = gltf.get("nodes") if isinstance(gltf.get("nodes"), list) else []
    renderable_mesh_nodes = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("mesh"), int)
        and node["mesh"] in renderable_mesh_indices
    ]
    if len(renderable_mesh_indices) > 1 or len(renderable_mesh_nodes) > 1:
        raise InputValidationError(
            "Input contains multiple renderable mesh objects. UniRig upstream combines them, which can rig debug "
            "spheres or accessories as body geometry. Export only the largest clean model mesh before running UniRig."
        )


def create_run_dir(context: RuntimeContext) -> Path:
    base = context.runtime_root / "runs"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=base))


def stage_input(mesh_path: Path, run_dir: Path) -> Path:
    staged = run_dir / f"input{mesh_path.suffix.lower()}"
    shutil.copy2(mesh_path, staged)
    return staged


def prepare_input_mesh(mesh_path: Path, run_dir: Path, context: RuntimeContext) -> Path:
    suffix = mesh_path.suffix.lower()
    if _should_normalize_workspace_extract_input(suffix=suffix, context=context):
        return _export_prepared_glb(mesh_path=mesh_path, run_dir=run_dir, context=context)
    if suffix in DIRECT_INPUT_SUFFIXES:
        prepared = run_dir / f"prepared{suffix}"
        shutil.copy2(mesh_path, prepared)
        return prepared
    if suffix not in CONVERTIBLE_INPUT_SUFFIXES:
        raise InputValidationError(f"Unsupported input format: {suffix}")

    return _export_prepared_glb(mesh_path=mesh_path, run_dir=run_dir, context=context)


def _should_normalize_workspace_extract_input(*, suffix: str, context: RuntimeContext) -> bool:
    return _runtime_host_os(context) == "windows" and suffix in WORKSPACE_GLB_NORMALIZE_SUFFIXES


def _runtime_host_os(context: RuntimeContext) -> str:
    host = context.platform_policy.get("host") if isinstance(context.platform_policy, dict) else None
    return str((host or {}).get("os") or "").strip().lower()


def _export_prepared_glb(*, mesh_path: Path, run_dir: Path, context: RuntimeContext) -> Path:
    suffix = mesh_path.suffix.lower()
    if suffix not in CONVERTIBLE_INPUT_SUFFIXES and suffix not in WORKSPACE_GLB_NORMALIZE_SUFFIXES:
        raise InputValidationError(f"Unsupported input format: {suffix}")

    prepared = run_dir / "prepared.glb"
    code = (
        "from pathlib import Path\n"
        "import trimesh\n"
        "source = Path(__import__('sys').argv[1])\n"
        "destination = Path(__import__('sys').argv[2])\n"
        "load_as_scene = source.suffix.lower() in {'.glb', '.gltf'}\n"
        "loaded = trimesh.load(source, force='scene' if load_as_scene else None)\n"
        "scene = loaded.scene() if isinstance(loaded, trimesh.Trimesh) else loaded\n"
        "blob = scene.export(file_type='glb')\n"
        "destination.write_bytes(blob if isinstance(blob, (bytes, bytearray)) else bytes(blob))\n"
    )
    result = subprocess.run(
        [str(context.venv_python), "-c", code, str(mesh_path), str(prepared)],
        capture_output=True,
        text=True,
        check=False,
        cwd=context.unirig_dir,
        env=stage_environment(context=context),
    )
    if result.returncode != 0 or not prepared.exists():
        raise InputValidationError(
            "UniRig failed to prepare a convertible mesh input. "
            f"stderr: {result.stderr.strip() or '(empty)'}"
        )
    return prepared


def derive_output_path(mesh_path: Path) -> Path:
    return mesh_path.with_name(f"{mesh_path.stem}_unirig.glb")


def _derive_workspace_output_path(mesh_path: Path, workspace_dir: Path) -> Path:
    return workspace_dir / "Workflows" / derive_output_path(mesh_path).name


def resolve_output_path(mesh_path: Path, workspace_dir: Path | None = None) -> Path:
    if workspace_dir is None:
        return derive_output_path(mesh_path)
    return _derive_workspace_output_path(mesh_path, workspace_dir)


def publish_output(
    source_path: Path,
    mesh_path: Path,
    *,
    context: RuntimeContext | None = None,
    workspace_dir: Path | None = None,
) -> Path:
    output_path = resolve_output_path(mesh_path, workspace_dir)

    try:
        copy_file(source_path, output_path)
    except OSError as exc:
        if workspace_dir is not None:
            raise OutputPublicationError(
                "Failed to publish UniRig output into the workspace Workflows directory. "
                f"workspaceDir={workspace_dir}; target={output_path}; error: {exc}"
            ) from exc
        raise

    return output_path


def publish_output_bundle(
    source_output: Path,
    source_sidecar: Path,
    output_path: Path,
) -> tuple[Path, Path]:
    """Commit one run's GLB and sidecar without touching another run's files."""

    output_path = Path(output_path)
    sidecar_path = output_path.with_name(f"{output_path.stem}.rigmeta.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    staged_output = _copy_to_unique_sibling(source_output, output_path)
    staged_sidecar = _copy_to_unique_sibling(source_sidecar, sidecar_path)
    prior_sidecar = None
    try:
        with _output_target_lock(output_path):
            if sidecar_path.exists():
                prior_sidecar = _copy_to_unique_sibling(sidecar_path, sidecar_path)
            try:
                # The GLB is the final commit marker. If its replace fails, put
                # the prior sidecar back so the old published pair stays valid.
                os.replace(staged_sidecar, sidecar_path)
                os.replace(staged_output, output_path)
            except Exception:
                if prior_sidecar is not None:
                    os.replace(prior_sidecar, sidecar_path)
                    prior_sidecar = None
                else:
                    sidecar_path.unlink(missing_ok=True)
                raise
    finally:
        for temporary_path in (staged_output, staged_sidecar, prior_sidecar):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    return output_path, sidecar_path


def _copy_to_unique_sibling(source_path: Path, destination_path: Path) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.",
        suffix=".partial",
        dir=destination_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copy2(source_path, temporary_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


@contextmanager
def _output_target_lock(output_path: Path) -> Iterator[None]:
    lock_path = output_path.with_name(f".{output_path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def copy_file(source_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".partial",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copy2(source_path, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def write_json(file_path: Path, payload: dict) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.",
        suffix=".partial",
        dir=file_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary_path, file_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return file_path


def sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
