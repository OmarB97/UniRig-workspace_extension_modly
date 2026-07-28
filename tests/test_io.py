from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from unirig_ext import bootstrap, io
from unirig_ext.bootstrap import RuntimeContext
from tests.test_humanoid_quality_gate import write_embedded_skin_glb


def write_json_glb(target: Path, payload: dict) -> Path:
    json_chunk = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    while len(json_chunk) % 4:
        json_chunk += b" "
    blob = bytearray(b"glTF")
    blob += struct.pack("<I", 2)
    blob += struct.pack("<I", 12 + 8 + len(json_chunk))
    blob += struct.pack("<I", len(json_chunk))
    blob += b"JSON"
    blob += json_chunk
    target.write_bytes(blob)
    return target


class PrepareInputMeshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="unirig-io-"))
        self.run_dir = self.temp_dir / "run"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.context = self._context(host_os="linux")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _context(self, *, host_os: str) -> RuntimeContext:
        return RuntimeContext(
            extension_root=self.temp_dir,
            runtime_root=self.temp_dir / ".unirig-runtime",
            cache_dir=self.temp_dir / ".unirig-runtime" / "cache",
            assets_dir=self.temp_dir / ".unirig-runtime" / "assets",
            logs_dir=self.temp_dir / ".unirig-runtime" / "logs",
            state_path=self.temp_dir / ".unirig-runtime" / "bootstrap_state.json",
            venv_dir=self.temp_dir / "venv",
            venv_python=Path(sys.executable),
            runtime_vendor_dir=self.temp_dir / ".unirig-runtime" / "vendor",
            unirig_dir=self.temp_dir / ".unirig-runtime" / "vendor" / "unirig",
            hf_home=self.temp_dir / ".unirig-runtime" / "hf-home",
            extension_id="unirig-process-extension",
            runtime_mode="real",
            allow_local_stub_runtime=False,
            bootstrap_version=bootstrap.BOOTSTRAP_VERSION,
            vendor_source="fixture",
            source_ref="test-ref",
            host_python=sys.executable,
            platform_tag=f"{host_os}-x86_64",
            python_version="3.12.3",
            platform_policy=bootstrap.resolve_platform_policy(host_os, "x86_64"),
            source_build={"status": "ready", "mode": "prebuilt", "dependencies": {}},
        )

    def test_prepare_input_mesh_normalizes_windows_glb_before_extract(self) -> None:
        mesh_path = self.run_dir / "input.glb"
        mesh_path.write_bytes(b"source-glb")
        prepared_path = self.run_dir / "prepared.glb"

        def _fake_run(*args, **kwargs):
            prepared_path.write_bytes(b"normalized-glb")
            return subprocess.CompletedProcess(args=["python"], returncode=0, stdout="", stderr="")

        with mock.patch("unirig_ext.io.subprocess.run", side_effect=_fake_run) as run_mock, mock.patch(
            "unirig_ext.io.shutil.copy2"
        ) as copy_mock:
            result = io.prepare_input_mesh(mesh_path, self.run_dir, self._context(host_os="windows"))

        self.assertEqual(result, prepared_path)
        self.assertEqual(result.read_bytes(), b"normalized-glb")
        copy_mock.assert_not_called()
        run_mock.assert_called_once()

    def test_prepare_input_mesh_normalizes_windows_gltf_before_extract(self) -> None:
        mesh_path = self.run_dir / "input.gltf"
        mesh_path.write_text('{"asset":{"version":"2.0"}}', encoding="utf-8")
        prepared_path = self.run_dir / "prepared.glb"

        def _fake_run(*args, **kwargs):
            prepared_path.write_bytes(b"normalized-gltf")
            return subprocess.CompletedProcess(args=["python"], returncode=0, stdout="", stderr="")

        with mock.patch("unirig_ext.io.subprocess.run", side_effect=_fake_run) as run_mock:
            result = io.prepare_input_mesh(mesh_path, self.run_dir, self._context(host_os="windows"))

        self.assertEqual(result, prepared_path)
        self.assertEqual(result.read_bytes(), b"normalized-gltf")
        run_mock.assert_called_once()

    def test_prepare_input_mesh_keeps_linux_glb_direct_copy_path(self) -> None:
        mesh_path = self.run_dir / "input.glb"
        mesh_path.write_bytes(b"linux-direct")

        with mock.patch("unirig_ext.io.subprocess.run") as run_mock:
            result = io.prepare_input_mesh(mesh_path, self.run_dir, self.context)

        self.assertEqual(result, self.run_dir / "prepared.glb")
        self.assertEqual(result.read_bytes(), b"linux-direct")
        run_mock.assert_not_called()

    def test_validate_mesh_input_rejects_an_existing_skin(self) -> None:
        mesh_path = write_embedded_skin_glb(self.run_dir / "already-rigged.glb")

        with self.assertRaisesRegex(io.InputValidationError, "already contains a skin/rig"):
            io.validate_mesh_input(mesh_path)

    def test_validate_mesh_input_rejects_animation_without_a_skin(self) -> None:
        mesh_path = write_json_glb(
            self.run_dir / "animated-clean-looking.glb",
            {
                "asset": {"version": "2.0"},
                "nodes": [],
                "animations": [{"channels": [], "samplers": []}],
            },
        )

        with self.assertRaisesRegex(io.InputValidationError, "animation data"):
            io.validate_mesh_input(mesh_path)

    def test_validate_mesh_input_fails_closed_for_unverifiable_fbx(self) -> None:
        mesh_path = self.run_dir / "possibly-rigged.fbx"
        mesh_path.write_bytes(b"Kaydara FBX Binary")

        with self.assertRaisesRegex(io.InputValidationError, "cannot yet prove.*clean geometry"):
            io.validate_mesh_input(mesh_path)

    def test_validate_mesh_input_fails_closed_for_multiple_renderable_meshes(self) -> None:
        mesh_path = write_json_glb(
            self.run_dir / "model-plus-debug-sphere.glb",
            {
                "asset": {"version": "2.0"},
                "nodes": [{"mesh": 0}, {"mesh": 1}],
                "meshes": [
                    {"primitives": [{"attributes": {"POSITION": 0}}]},
                    {"primitives": [{"attributes": {"POSITION": 1}}]},
                ],
            },
        )

        with self.assertRaisesRegex(io.InputValidationError, "multiple renderable mesh objects"):
            io.validate_mesh_input(mesh_path)


class PublishOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="unirig-publish-"))
        self.source_path = self.temp_dir / "merged.glb"
        self.source_path.write_bytes(b"rigged-output")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _context(self, *, host_os: str, host_arch: str) -> RuntimeContext:
        return RuntimeContext(
            extension_root=self.temp_dir,
            runtime_root=self.temp_dir / ".unirig-runtime",
            cache_dir=self.temp_dir / ".unirig-runtime" / "cache",
            assets_dir=self.temp_dir / ".unirig-runtime" / "assets",
            logs_dir=self.temp_dir / ".unirig-runtime" / "logs",
            state_path=self.temp_dir / ".unirig-runtime" / "bootstrap_state.json",
            venv_dir=self.temp_dir / "venv",
            venv_python=Path(sys.executable),
            runtime_vendor_dir=self.temp_dir / ".unirig-runtime" / "vendor",
            unirig_dir=self.temp_dir / ".unirig-runtime" / "vendor" / "unirig",
            hf_home=self.temp_dir / ".unirig-runtime" / "hf-home",
            extension_id="unirig-process-extension",
            runtime_mode="real",
            allow_local_stub_runtime=False,
            bootstrap_version=bootstrap.BOOTSTRAP_VERSION,
            vendor_source="fixture",
            source_ref="test-ref",
            host_python=sys.executable,
            platform_tag=f"{host_os}-{host_arch}",
            python_version="3.12.3",
            platform_policy=bootstrap.resolve_platform_policy(host_os, host_arch),
            source_build={"status": "ready", "mode": "prebuilt", "dependencies": {}},
        )

    def test_publish_output_keeps_deterministic_unirig_path_by_default(self) -> None:
        mesh_path = self.temp_dir / "avatar.glb"
        mesh_path.write_bytes(b"original-input")

        published = io.publish_output(self.source_path, mesh_path, context=self._context(host_os="linux", host_arch="x86_64"))

        self.assertEqual(published, self.temp_dir / "avatar_unirig.glb")
        self.assertEqual(published.read_bytes(), b"rigged-output")
        self.assertEqual(mesh_path.read_bytes(), b"original-input")

    def test_publish_output_publishes_canonical_file_inside_workspace_workflows(self) -> None:
        mesh_path = self.temp_dir / "Descargas" / "avatar.glb"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_path.write_bytes(b"original-input")
        workspace_dir = self.temp_dir / "workspace"

        published = io.publish_output(
            self.source_path,
            mesh_path,
            context=self._context(host_os="linux", host_arch="x86_64"),
            workspace_dir=workspace_dir,
        )

        self.assertEqual(published, workspace_dir / "Workflows" / "avatar_unirig.glb")
        self.assertEqual(published.read_bytes(), b"rigged-output")
        self.assertFalse((mesh_path.parent / "avatar_unirig.glb").exists())

    def test_publish_output_keeps_legacy_fallback_when_no_explicit_destination_exists(self) -> None:
        mesh_path = self.temp_dir / "Descargas" / "avatar.glb"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_path.write_bytes(b"original-input")

        published = io.publish_output(
            self.source_path,
            mesh_path,
            context=self._context(host_os="linux", host_arch="x86_64"),
        )

        self.assertEqual(published, mesh_path.parent / "avatar_unirig.glb")
        self.assertEqual(published.read_bytes(), b"rigged-output")
        self.assertEqual(mesh_path.read_bytes(), b"original-input")

    def test_publish_output_preserves_linux_arm64_input_path(self) -> None:
        mesh_path = self.temp_dir / "avatar.glb"
        mesh_path.write_bytes(b"original-input")

        published = io.publish_output(self.source_path, mesh_path, context=self._context(host_os="linux", host_arch="aarch64"))

        self.assertEqual(published, self.temp_dir / "avatar_unirig.glb")
        self.assertEqual(published.read_bytes(), b"rigged-output")
        self.assertEqual(mesh_path.read_bytes(), b"original-input")

    def test_publish_output_raises_actionable_error_when_explicit_destination_copy_fails(self) -> None:
        mesh_path = self.temp_dir / "Descargas" / "avatar.glb"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_path.write_bytes(b"original-input")
        workspace_dir = self.temp_dir / "workspace"

        with mock.patch("unirig_ext.io.shutil.copy2", side_effect=PermissionError("handoff denied")):
            with self.assertRaisesRegex(Exception, "workspace"):
                io.publish_output(
                    self.source_path,
                    mesh_path,
                    context=self._context(host_os="linux", host_arch="x86_64"),
                    workspace_dir=workspace_dir,
                )

        self.assertFalse((mesh_path.parent / "avatar_unirig.glb").exists())

    def test_publish_output_keeps_workspace_canonical_on_linux_arm64(self) -> None:
        mesh_path = self.temp_dir / "Descargas" / "avatar.glb"
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        mesh_path.write_bytes(b"original-input")
        workspace_dir = self.temp_dir / "workspace"

        published = io.publish_output(
            self.source_path,
            mesh_path,
            context=self._context(host_os="linux", host_arch="aarch64"),
            workspace_dir=workspace_dir,
        )

        self.assertEqual(published, workspace_dir / "Workflows" / "avatar_unirig.glb")
        self.assertEqual(published.read_bytes(), b"rigged-output")
        self.assertEqual(mesh_path.read_bytes(), b"original-input")
        self.assertFalse((mesh_path.parent / "avatar_unirig.glb").exists())

    def test_publish_output_bundle_commits_matching_glb_and_sidecar(self) -> None:
        source_sidecar = self.temp_dir / "merged.rigmeta.json"
        source_sidecar.write_bytes(b'{"output_sha256":"new"}')
        output_path = self.temp_dir / "workspace" / "Workflows" / "avatar_unirig.glb"

        published_output, published_sidecar = io.publish_output_bundle(
            self.source_path,
            source_sidecar,
            output_path,
        )

        self.assertEqual(published_output, output_path)
        self.assertEqual(published_output.read_bytes(), b"rigged-output")
        self.assertEqual(published_sidecar.read_bytes(), b'{"output_sha256":"new"}')

    def test_publish_output_bundle_restores_prior_sidecar_when_glb_commit_fails(self) -> None:
        source_sidecar = self.temp_dir / "merged.rigmeta.json"
        source_sidecar.write_bytes(b'{"output_sha256":"new"}')
        output_path = self.temp_dir / "workspace" / "Workflows" / "avatar_unirig.glb"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"prior-output")
        sidecar_path = output_path.with_name(f"{output_path.stem}.rigmeta.json")
        sidecar_path.write_bytes(b'{"output_sha256":"prior"}')
        real_replace = os.replace

        def fail_output_commit(source: str | Path, destination: str | Path) -> None:
            if Path(destination) == output_path:
                raise OSError("simulated final GLB commit failure")
            real_replace(source, destination)

        with mock.patch("unirig_ext.io.os.replace", side_effect=fail_output_commit):
            with self.assertRaisesRegex(OSError, "final GLB commit"):
                io.publish_output_bundle(
                    self.source_path,
                    source_sidecar,
                    output_path,
                )

        self.assertEqual(output_path.read_bytes(), b"prior-output")
        self.assertEqual(sidecar_path.read_bytes(), b'{"output_sha256":"prior"}')


if __name__ == "__main__":
    unittest.main()
