"""Depth契約のCPUテスト。fixture decodeを実モデル推論として扱わない。"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from packages.generation_studio import video_depth as depth

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = os.environ.get("GENERATION_STUDIO_FFMPEG") or shutil.which("ffmpeg")
FFPROBE = os.environ.get("GENERATION_STUDIO_FFPROBE") or shutil.which("ffprobe")


# -Sの子でもAPI package __init__を実行しない、stdlib専用bootstrap。
OWNER_BOOTSTRAP = (
    "import importlib.util;from pathlib import Path;"
    "spec=importlib.util.spec_from_file_location('depth_owner_bootstrap',Path(sys.path[0])/'packages/generation_studio/video_depth.py');"
    "module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);"
    "activate_parent_ownership=module.activate_parent_ownership;_run_process=module._run_process;"
)


runner_spec = importlib.util.spec_from_file_location("video_depth_test_runner", ROOT / "scripts" / "run-video-depth.py")
runner = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)


def probe_payload(*, fps="24/1", count=3, rotation=0, audio=False):
    rate = depth.Fraction(fps)
    return {
        "streams": [{"index": 0, "codec_type": "video", "codec_name": "h264", "width": 64,
                     "height": 48, "avg_frame_rate": fps, "time_base": "1/24000",
                     "duration": str(float(count / rate)), "sample_aspect_ratio": "1:1",
                     "side_data_list": [{"rotation": rotation}]}] + (
                        [{"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2,
                          "sample_rate": "48000", "duration": "1"}] if audio else []),
        "frames": [{"stream_index": 0, "media_type": "video",
                    "best_effort_timestamp_time": str(float(index / rate))} for index in range(count)],
    }


class DepthTimingTests(unittest.TestCase):
    def test_rational_fps_keeps_frame_count_and_duration(self):
        value = depth.parse_probe(probe_payload(fps="30000/1001", count=300))
        self.assertEqual(value["fps_numerator"], 30000)
        self.assertEqual(value["fps_denominator"], 1001)
        self.assertEqual(value["duration_ms"], 10010)
        self.assertEqual(value["frame_count"], 300)

    def test_nonzero_timestamp_origin_is_retained(self):
        payload = probe_payload()
        for frame in payload["frames"]:
            frame["best_effort_timestamp_time"] = str(float(frame["best_effort_timestamp_time"]) + 5)
        value = depth.parse_probe(payload)
        self.assertEqual(value["source_start_seconds"], 5)
        self.assertEqual(value["duration_ms"], 125)

    def test_vfr_rejected_without_resampling(self):
        payload = probe_payload()
        payload["frames"][1]["best_effort_timestamp_time"] = "0.05"
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "vfr_requires_conversion")

    def test_duplicate_timestamps_rejected(self):
        payload = probe_payload()
        payload["frames"][1]["best_effort_timestamp_time"] = "0"
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "invalid_timing")

    def test_no_hidden_tail_padding(self):
        payload = probe_payload()
        payload["streams"][0]["duration"] = "0.5"
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "timing_mismatch")

    def test_last_frame_duration_cannot_be_padded(self):
        payload = probe_payload()
        del payload["streams"][0]["duration"]
        payload["frames"][-1]["duration_time"] = "0.5"
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "timing_mismatch")
        del payload["frames"][-1]["duration_time"]
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "invalid_timing")

    def test_rotation_audio_and_square_pixels_are_explicit(self):
        value = depth.parse_probe(probe_payload(rotation=-90, audio=True))
        self.assertEqual((value["width"], value["height"]), (48, 64))
        self.assertEqual(value["rotation_degrees"], 270)
        self.assertEqual(depth._rotation_filter(270), "transpose=clock")
        self.assertTrue(value["has_audio"])
        payload = probe_payload()
        payload["streams"][0]["sample_aspect_ratio"] = "4:3"
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "conversion_required")

    def test_odd_dimensions_rejected_without_stretch(self):
        payload = probe_payload()
        payload["streams"][0]["width"] = 63
        with self.assertRaises(depth.VideoDepthError) as error:
            depth.parse_probe(payload)
        self.assertEqual(error.exception.code, "conversion_required")

    def test_limits_and_invalid_fps_fail_closed(self):
        with self.assertRaises(depth.VideoDepthError):
            depth.parse_probe(probe_payload(), max_frames=2)
        payload = probe_payload()
        payload["streams"][0]["avg_frame_rate"] = "0/0"
        with self.assertRaises(depth.VideoDepthError):
            depth.parse_probe(payload)


class DepthNormalizationTests(unittest.TestCase):
    def test_global_normalization_does_not_stretch_each_frame(self):
        values = np.array([[[0., 1.], [2., 3.]], [[1., 2.], [3., 4.]]])
        gray, info = depth.normalize_depths(values)
        self.assertEqual(gray[0, 0, 1], gray[1, 0, 0])
        self.assertEqual(gray[0].max(), 191)
        self.assertEqual(gray[1].max(), 255)
        self.assertEqual(info["minimum"], 0)
        self.assertEqual(info["maximum"], 4)
        self.assertEqual(info["near"], "white")
        self.assertEqual(info["far"], "black")
        self.assertEqual(info["temporal_review"], "metric_only_visual_review_required")

    def test_invert_swaps_near_and_far(self):
        values = np.array([[[1., 2.]]])
        original, _ = depth.normalize_depths(values)
        flipped, info = depth.normalize_depths(values, invert=True)
        np.testing.assert_array_equal(flipped, 255 - original)
        self.assertEqual(info["near"], "black")

    def test_degenerate_nonfinite_empty_and_wrong_shape_fail(self):
        for value in (np.ones((3, 2, 2)), np.array([[[float("nan"), 1]]]),
                      np.array([[[float("inf"), 1]]]), np.zeros((0, 2, 2)), np.ones((2, 2))):
            with self.subTest(shape=value.shape), self.assertRaises(depth.VideoDepthError):
                depth.normalize_depths(value)

    def test_settings_are_strict(self):
        for values in ({"input_size": 517}, {"invert": "false"}, {"fp32": 1},
                       {"normalization": "per_frame"}, {"timing_policy": "stretch"}, {"unknown": 1}):
            with self.subTest(values=values), self.assertRaises(depth.VideoDepthError):
                depth.DepthSettings.from_mapping(values)

    def test_cache_changes_with_source_model_settings_runner_device(self):
        settings = depth.DepthSettings()
        args = ("a" * 64, settings, {"upstream_commit": "abc", "source_sha256": "def"}, "runner")
        initial = depth.depth_cache_key(*args, device="cpu")
        self.assertEqual(initial, depth.depth_cache_key(*args, device="cpu"))
        changed = [depth.depth_cache_key("b" * 64, *args[1:], device="cpu"),
                   depth.depth_cache_key(args[0], dataclasses.replace(settings, invert=True), *args[2:], device="cpu"),
                   depth.depth_cache_key(*args[:2], {"source_sha256": "new"}, args[3], device="cpu"),
                   depth.depth_cache_key(*args[:3], "runner2", device="cpu"),
                   depth.depth_cache_key(*args, device="cuda")]
        self.assertTrue(all(value != initial for value in changed))


class DepthReferenceFitTests(unittest.TestCase):
    def test_production_default_is_explicit_provider_fit(self):
        self.assertEqual(depth.DepthSettings().reference_fit, "seedance_reference")
        with self.assertRaises(depth.VideoDepthError):
            depth.DepthSettings(reference_fit="stretch")

    def test_boundary_and_already_compatible_dimensions_are_unchanged(self):
        for width, height in ((640, 640), (1112, 834), (1280, 720), (720, 1280), (1288, 720)):
            plan = depth.reference_fit_plan(width, height)
            self.assertFalse(plan["applied"])
            self.assertEqual((plan["width"], plan["height"]), (width, height))
            self.assertEqual(plan["uniform_scale"], 1)
            self.assertEqual(set(plan["padding_pixels"].values()), {0})

    def test_fal_low_high_and_portrait_dimensions_fit_without_stretch(self):
        for width, height in ((848, 480), (480, 848), (1376, 768), (768, 1376), (1920, 1080),
                              (1080, 1920), (1922, 1082), (638, 640), (1114, 834)):
            with self.subTest(size=(width, height)):
                plan = depth.reference_fit_plan(width, height)
                self.assertTrue(plan["applied"])
                self.assertGreaterEqual(plan["width"] * plan["height"], 409600)
                self.assertLessEqual(plan["width"] * plan["height"], 927408)
                self.assertEqual(plan["width"] % 2, 0)
                self.assertEqual(plan["height"] % 2, 0)
                self.assertAlmostEqual(plan["scaled_width"] / width, plan["scaled_height"] / height)
                self.assertTrue(all(0 <= value < 1.000000001 for value in plan["padding_pixels"].values()))
                self.assertEqual(plan["fps_conversion"], "none")
                self.assertEqual(plan["frame_count_change"], 0)

    def test_native_mode_keeps_provider_incompatible_dimensions(self):
        for width, height in ((848, 480), (1920, 1080)):
            plan = depth.reference_fit_plan(width, height, "native")
            self.assertFalse(plan["applied"])
            self.assertEqual((plan["width"], plan["height"]), (width, height))
            self.assertIsNone(plan["pixel_bounds"])

    def test_fit_mode_changes_depth_cache_identity(self):
        a = depth.depth_cache_key("a" * 64, depth.DepthSettings(), {}, "runner", device="cpu")
        b = depth.depth_cache_key("a" * 64, depth.DepthSettings(reference_fit="native"), {}, "runner", device="cpu")
        self.assertNotEqual(a, b)

    def test_resampler_receives_one_uniform_scale_and_far_padding(self):
        (ROOT / ".runtime").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
            path = Path(tmp) / "fitted.gray"
            frames = np.ones((2, 480, 848), dtype=np.uint8)
            plan = depth.reference_fit_plan(848, 480)
            calls = []
            def warp(frame, transform, size, **kwargs):
                calls.append((transform, size, kwargs))
                return np.zeros((size[1], size[0]), dtype=np.uint8)
            fake_cv2 = SimpleNamespace(warpAffine=warp, INTER_LINEAR=1, BORDER_CONSTANT=0)
            with patch.dict(sys.modules, {"cv2": fake_cv2}):
                depth.write_reference_grayscale(frames, path, plan, invert=True)
            self.assertEqual(len(calls), 2)
            self.assertEqual(path.stat().st_size, 2 * plan["width"] * plan["height"])
            for transform, size, kwargs in calls:
                self.assertEqual(transform[0, 0], transform[1, 1])
                self.assertEqual(transform[0, 1], 0)
                self.assertEqual(transform[1, 0], 0)
                self.assertEqual(size, (plan["width"], plan["height"]))
                self.assertEqual(kwargs["borderValue"], 255)

    def test_native_fit_writes_exact_original_grayscale_bytes(self):
        (ROOT / ".runtime").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
            path = Path(tmp) / "native.gray"
            frames = np.arange(2 * 48 * 64, dtype=np.uint8).reshape(2, 48, 64)
            depth.write_reference_grayscale(frames, path, depth.reference_fit_plan(64, 48, "native"))
            self.assertEqual(path.read_bytes(), frames.tobytes())

    @unittest.skipUnless(importlib.util.find_spec("cv2") and FFMPEG and FFPROBE, "実affine検証には専用runnerのopencvが必要")
    def test_real_affine_encode_preserves_time_audio_and_source(self):
        (ROOT / ".runtime").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as tmp:
            directory = Path(tmp)
            for width, height in ((848, 480), (480, 848), (1376, 768), (768, 1376)):
                plan = depth.reference_fit_plan(width, height)
                frames = np.broadcast_to(np.linspace(0, 255, width, dtype=np.uint8), (3, height, width))
                before = frames.tobytes()
                raw = directory / "reference.gray"
                depth.write_reference_grayscale(frames, raw, plan)
                media = depth.parse_probe(probe_payload(fps="30000/1001", count=3, audio=True))
                media.update(width=plan["width"], height=plan["height"])
                config = depth.DepthRunnerConfig(ROOT, ffmpeg=FFMPEG, ffprobe=FFPROBE)
                output = directory / "reference.mp4"
                runner.encode_grayscale(raw, output, media, config, directory)
                actual = depth.probe_video(output, config, directory)
                self.assertEqual((actual["width"], actual["height"]), (plan["width"], plan["height"]))
                self.assertEqual(actual["frame_count"], 3)
                self.assertEqual(actual["fps_numerator"], 30000)
                self.assertEqual(actual["fps_denominator"], 1001)
                self.assertFalse(actual["has_audio"])
                self.assertEqual(frames.tobytes(), before)


class DepthProcessTests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".runtime").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.work = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_subprocess_timeout_and_failure_are_not_success(self):
        with self.assertRaises(depth.VideoDepthError) as error:
            depth._run_process([sys.executable, "-c", "import time;time.sleep(20)"], work_dir=self.work, timeout=.1)
        self.assertEqual(error.exception.code, "timeout")
        with self.assertRaises(depth.VideoDepthError) as error:
            depth._run_process([sys.executable, "-c", "raise SystemExit(4)"], work_dir=self.work, timeout=5)
        self.assertEqual(error.exception.code, "process_failed")
        self.assertEqual(list(self.work.iterdir()), [])

    def test_cancellation_terminates_only_owned_process(self):
        started = time.monotonic()
        unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(20)"])
        try:
            with self.assertRaises(depth.VideoDepthCancelled):
                depth._run_process([sys.executable, "-c", "import time;time.sleep(20)"], work_dir=self.work,
                                   timeout=10, cancel_check=lambda: time.monotonic() - started > .15)
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait()

    def test_gpu_lock_is_exclusive_and_released(self):
        with runner._gpu_lock(self.work):
            with self.assertRaises(depth.VideoDepthError) as error, runner._gpu_lock(self.work):
                self.fail("GPU lockの同時取得を許可しました")
            self.assertEqual(error.exception.code, "gpu_busy")
        with runner._gpu_lock(self.work):
            pass

    def test_busy_gpu_is_not_stopped_or_silently_sent_to_cpu(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with patch.object(runner.shutil, "which", return_value="nvidia-smi"), \
                patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout="1234\n")), \
                self.assertRaises(depth.VideoDepthError) as error:
            runner._cuda_available(fake_torch, 7500)
        self.assertEqual(error.exception.code, "gpu_busy")

    def test_gpu_memory_check_and_unknown_probe_fail_closed(self):
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                          mem_get_info=lambda: (100, 1000)))
        for stdout, expected in (("", "gpu_memory_low"), ("N/A\n", "gpu_probe_unavailable")):
            with patch.object(runner.shutil, "which", return_value="nvidia-smi"), \
                    patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout=stdout)):
                with self.assertRaises(depth.VideoDepthError) as error:
                    runner._cuda_available(fake_torch, 7500)
                self.assertEqual(error.exception.code, expected)

    def test_cpu_attention_fallback_is_process_scoped(self):
        blocker = runner._NoCpuXformers()
        with self.assertRaises(ImportError):
            blocker.find_spec("xformers.ops")
        self.assertIsNone(blocker.find_spec("numpy"))

    def test_pinned_execution_identity_cannot_drift(self):
        source = self.work / "source.mp4"
        source.write_bytes(b"source")
        with patch.object(depth.DepthRunnerConfig, "validate"), \
                patch.object(depth, "depth_execution_identity", return_value={"runner_sha256": "new"}), \
                self.assertRaises(depth.VideoDepthError) as error:
            depth.run_video_depth(source, config=depth.DepthRunnerConfig(ROOT),
                                  expected_execution_identity={"runner_sha256": "old"})
        self.assertEqual(error.exception.code, "execution_identity_changed")

    def test_secrets_are_not_in_child_environment(self):
        with patch.dict(depth.os.environ, {"FAL_KEY": "private", "PYTHONPATH": "evil", "TOKEN": "secret"}):
            env = depth._safe_env(self.work)
        for name in ("FAL_KEY", "TOKEN", "PYTHONPATH"):
            self.assertNotIn(name, env)
        self.assertEqual(env["TMP"], str(self.work))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_ffmpeg_without_frame_sync_capability_is_unavailable(self):
        config = depth.DepthRunnerConfig(ROOT, python=Path(sys.executable), source=self.work,
                                        weights=self.work / "weights.pth", ffmpeg=sys.executable,
                                        ffprobe=sys.executable)
        def fake_run(command, **_kwargs):
            if "full" in command:
                return SimpleNamespace(stdout=b"-filter_complex filtergraph\n", stderr=b"")
            if "-encoders" in command:
                return SimpleNamespace(stdout=b"V....D libx264 H264 encoder\n", stderr=b"")
            return SimpleNamespace(stdout=b"ffmpeg version 4.2.3\n", stderr=b"")
        with patch.object(depth.DepthRunnerConfig, "validate"), \
                patch.object(depth, "hash_file", return_value=depth.VDA_WEIGHTS_SHA256), \
                patch.object(depth.subprocess, "run", side_effect=fake_run):
            capability = depth.depth_capability(config)
        self.assertFalse(capability["available"])
        self.assertEqual(capability["reason_code"], "ffmpeg_unsupported")
        self.assertIn("ffmpeg", capability["reason"])

    def test_frame_sync_mode_prefers_fps_mode_then_uses_vsync(self):
        config = depth.DepthRunnerConfig(ROOT, ffmpeg=sys.executable, ffprobe=sys.executable)

        def identity(options: bytes):
            def fake_run(command, **_kwargs):
                if "full" in command:
                    return SimpleNamespace(stdout=options, stderr=b"")
                if "-encoders" in command:
                    return SimpleNamespace(stdout=b"V....D libx264 H264 encoder\n", stderr=b"")
                return SimpleNamespace(stdout=b"ffmpeg version 4.2.3\n", stderr=b"")

            with patch.object(depth.subprocess, "run", side_effect=fake_run), \
                    patch.object(depth, "hash_file", return_value="a" * 64):
                return depth.media_tool_identity(config)["frame_sync_mode"]

        self.assertEqual(identity(b"-fps_mode[:stream_specifier] mode\n-vsync video_sync_method\n"), "fps_mode")
        self.assertEqual(identity(b"-vsync video_sync_method\n"), "vsync")
        with self.assertRaises(depth.VideoDepthError) as error:
            identity(b"-filter_complex filtergraph\n")
        self.assertEqual(error.exception.code, "ffmpeg_unsupported")

    def test_decode_and_encode_use_pinned_frame_sync_mode(self):
        media = depth.parse_probe(probe_payload(fps="30000/1001", count=3))
        raw = self.work / "gray.raw"
        raw.write_bytes(b"\x00" * (media["frame_count"] * media["width"] * media["height"]))
        input_path = self.work / "input.mp4"
        input_path.write_bytes(b"input")
        output_path = self.work / "depth.mp4"
        config = depth.DepthRunnerConfig(
            ROOT, ffmpeg=sys.executable, ffprobe=sys.executable, frame_sync_mode="fps_mode",
        )
        for mode, expected in (("fps_mode", ("-fps_mode", "passthrough")), ("vsync", ("-vsync", "0"))):
            decode_calls = []
            encode_calls = []

            def fake_decode_process(command, **_kwargs):
                decode_calls.append(command)
                Path(command[-1]).write_bytes(b"\x00" * (media["frame_count"] * media["width"] * media["height"] * 3))
                return b""

            def fake_encode_process(command, **_kwargs):
                encode_calls.append(command)
                return b""

            with patch.object(depth, "resolve_frame_sync_mode", return_value=mode), \
                    patch.object(depth, "_run_process", side_effect=fake_decode_process), \
                    patch.object(runner, "resolve_frame_sync_mode", return_value=mode), \
                    patch.object(runner, "_run_process", side_effect=fake_encode_process):
                depth.decode_video(input_path, raw, media, config, self.work)
                runner.encode_grayscale(raw, output_path, media, config, self.work)
            self.assertIn(expected[0], decode_calls[0])
            self.assertIn(expected[1], decode_calls[0])
            self.assertIn(expected[0], encode_calls[0])
            self.assertIn(expected[1], encode_calls[0])

    def test_missing_h264_encoder_is_explicitly_unavailable(self):
        config = depth.DepthRunnerConfig(ROOT, ffmpeg=sys.executable, ffprobe=sys.executable)
        def fake_run(command, **_kwargs):
            if "full" in command:
                return SimpleNamespace(stdout=b"-fps_mode[:stream_specifier] mode\n", stderr=b"")
            return SimpleNamespace(stdout=b"ffmpeg modern build\n", stderr=b"")
        with patch.object(depth.subprocess, "run", side_effect=fake_run), \
                self.assertRaises(depth.VideoDepthError) as error:
            depth.media_tool_identity(config)
        self.assertEqual(error.exception.code, "ffmpeg_encoder_missing")

    def test_child_cpu_threads_are_bounded_without_modifying_parent(self):
        with patch.dict(depth.os.environ, {"OMP_NUM_THREADS": "256", "MKL_NUM_THREADS": "256"}):
            default = depth._safe_env(self.work)
            configured = depth._safe_env(self.work, cpu_threads=2)
            self.assertEqual(depth.os.environ["OMP_NUM_THREADS"], "256")
            self.assertEqual(depth.os.environ["MKL_NUM_THREADS"], "256")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
            self.assertEqual(default[key], "4")
            self.assertEqual(configured[key], "2")

    def test_config_cpu_thread_limits_are_strict(self):
        with self.assertRaises(depth.VideoDepthError):
            depth.DepthRunnerConfig.from_environment(ROOT, {"GENERATION_STUDIO_VIDEO_DEPTH_CPU_THREADS": "many"})
        for limit in (0, 17, True):
            with self.assertRaises(depth.VideoDepthError) as error:
                depth.DepthRunnerConfig(ROOT, cpu_threads=limit).validate()
            self.assertEqual(error.exception.code, "invalid_settings")
        config = depth.DepthRunnerConfig.from_environment(ROOT, {"GENERATION_STUDIO_VIDEO_DEPTH_CPU_THREADS": "2"})
        self.assertEqual(config.cpu_threads, 2)

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobeが必要")
    def test_installed_ffmpeg_features_and_binary_identity(self):
        value = depth.media_tool_identity(depth.DepthRunnerConfig(ROOT, ffmpeg=FFMPEG, ffprobe=FFPROBE))
        self.assertIn("ffmpeg_binary_sha256", value)
        self.assertIn("ffprobe_binary_sha256", value)
        self.assertIn(value["frame_sync_mode"], depth.FRAME_SYNC_MODES)
        self.assertTrue(all(len(item) == 64 for key, item in value.items() if key.endswith("_sha256")))

    def test_windows_system_environment_is_preserved_case_insensitively(self):
        with patch.dict(depth.os.environ, {"SYSTEMROOT": r"C:\Windows", "SystemDrive": "C:",
                                           "windir": r"C:\Windows", "Path": r"C:\tools",
                                           "FAL_KEY": "secret", "PYTHONPATH": "untrusted"}, clear=True):
            env = {key.upper(): value for key, value in depth._safe_env(self.work).items()}
        self.assertEqual(env["SYSTEMROOT"], r"C:\Windows")
        self.assertEqual(env["SYSTEMDRIVE"], "C:")
        self.assertEqual(env["WINDIR"], r"C:\Windows")
        self.assertEqual(env["PATH"], r"C:\tools")
        self.assertNotIn("FAL_KEY", env)
        self.assertNotIn("PYTHONPATH", env)

    def test_git_source_probe_preserves_windows_systemroot(self):
        (self.work / "test.py").write_text("pass", encoding="utf-8")
        (self.work / "LICENSE").write_text("license", encoding="utf-8")
        (self.work / "requirements.txt").write_text("", encoding="utf-8")
        captured = []
        def fake_run(command, **kwargs):
            captured.append(kwargs["env"])
            return SimpleNamespace(stdout=(depth.VDA_COMMIT.encode() if "rev-parse" in command else b""))
        with patch.dict(depth.os.environ, {"SYSTEMROOT": r"C:\Windows", "PATH": r"C:\tools"}, clear=True), \
                patch.object(depth.shutil, "which", return_value="git"), \
                patch.object(depth.subprocess, "run", side_effect=fake_run):
            depth.source_identity(self.work)
        self.assertTrue(all({key.upper(): value for key, value in env.items()}["SYSTEMROOT"] == r"C:\Windows" for env in captured))

    def test_failed_process_private_diagnostic_is_bounded_and_not_public(self):
        with self.assertRaises(depth.VideoDepthError) as error:
            depth._run_process([sys.executable, "-c", "import sys;sys.stderr.write('s'*20000+'private-sentinel');sys.exit(9)"],
                               work_dir=self.work, timeout=10)
        self.assertEqual(error.exception.private_diagnostic["exit_code"], 9)
        self.assertLessEqual(len(error.exception.private_diagnostic["stderr_tail"]), 8192)
        self.assertIn("private-sentinel", error.exception.private_diagnostic["stderr_tail"])
        self.assertNotIn("private-sentinel", str(error.exception))
        self.assertEqual(list(self.work.iterdir()), [])

    def test_native_initialization_failure_has_classified_private_diagnostic(self):
        error = depth._process_failure({"exit_code": -1073741502, "stderr_tail": "private-sentinel"})
        self.assertEqual(error.code, "native_process_failed")
        self.assertNotIn("private-sentinel", str(error))
        config = depth.DepthRunnerConfig(self.work)
        for _ in range(22):
            depth._save_private_diagnostic(error, config, self.work)
        self.assertTrue(error.private_diagnostic_path.is_file())
        records = list((config.owned_root / "diagnostics").glob("*.json"))
        self.assertEqual(len(records), 20)
        record = json.loads(error.private_diagnostic_path.read_text(encoding="utf-8"))
        self.assertEqual(record["diagnostic"]["stderr_tail"], "private-sentinel")

    def test_pre_main_failure_diagnostic_survives_job_cleanup(self):
        source = self.work / "source.mp4"
        source.write_bytes(b"source")
        config = depth.DepthRunnerConfig(self.work, python=Path(sys.executable), source=self.work,
                                        weights=source, ffmpeg=FFMPEG, ffprobe=FFPROBE)
        failure = depth.VideoDepthError("process_failed", "process failed", private_diagnostic={"exit_code": 1, "stderr_tail": "private-startup-error"})
        identity = {"upstream_commit": "a", "source_sha256": "b", "runner_sha256": "c", "runtime": {}}
        with patch.object(depth.DepthRunnerConfig, "validate"), \
                patch.object(depth, "depth_execution_identity", return_value=identity), \
                patch.object(depth, "hash_file", return_value=depth.VDA_WEIGHTS_SHA256), \
                patch.object(depth, "_run_process", side_effect=failure), \
                self.assertRaises(depth.VideoDepthError) as error:
            depth.run_video_depth(source, config=config)
        self.assertTrue(error.exception.private_diagnostic_path.is_file())
        self.assertEqual([item.name for item in config.owned_root.iterdir()], ["diagnostics"])
        self.assertEqual(source.read_bytes(), b"source")

    def test_dependency_import_failure_keeps_only_private_exception_details(self):
        (self.work / ".depth-owned").write_text(depth.RUNNER_SCHEMA, encoding="utf-8")
        request = {"schema": depth.RUNNER_SCHEMA, "source_path": str(self.work / "source.mp4"),
                   "source_checksum": depth.VDA_WEIGHTS_SHA256, "weights": str(self.work / "weights.pth"),
                   "source_root": str(self.work), "output_path": str(self.work / "depth.mp4"),
                   "identity": {}, "expected_runtime": {}, "settings": {}, "ffmpeg": FFMPEG,
                   "ffprobe": FFPROBE, "device": "cpu", "timeout_seconds": 60,
                   "minimum_free_gpu_mb": 7500, "max_frames": 1800, "max_decoded_bytes": 1024 ** 3}
        previous_meta_path = list(sys.meta_path)
        try:
            with patch.object(runner, "hash_file", return_value=depth.VDA_WEIGHTS_SHA256), \
                    patch.object(runner, "source_identity", return_value={}), \
                    patch.object(runner, "_runtime_versions", return_value={}), \
                    patch.object(depth.DepthRunnerConfig, "validate"), \
                    patch.dict(sys.modules, {"torch": None}), \
                    self.assertRaises(depth.VideoDepthError) as error:
                runner.execute(request, self.work)
            self.assertEqual(error.exception.code, "dependencies_missing")
            self.assertEqual(error.exception.private_diagnostic["exception_type"], "ModuleNotFoundError")
            self.assertIn("torch", error.exception.private_diagnostic["traceback_tail"])
            self.assertLessEqual(len(error.exception.private_diagnostic["traceback_tail"]), 8192)
            self.assertNotIn("ModuleNotFoundError", str(error.exception))
            self.assertNotIn(str(self.work), str(error.exception))
        finally:
            sys.meta_path[:] = previous_meta_path

    def test_easydict_version_is_required_and_pinned_by_parent_and_child(self):
        runtime = {name: "1" for name in ("python", "torch", "torchvision", "numpy", "opencv-python", "einops", "xformers", "tqdm")}
        runtime["easydict"] = "1.13"
        config = depth.DepthRunnerConfig(ROOT, python=Path(sys.executable), source=self.work,
                                        weights=self.work / "weights.pth", ffmpeg=FFMPEG, ffprobe=FFPROBE)
        commands = []
        def fake_run(command, **_kwargs):
            commands.append(command)
            return SimpleNamespace(stdout=json.dumps(runtime).encode())
        with patch.object(depth.DepthRunnerConfig, "validate"), \
                patch.object(depth, "media_tool_identity", return_value={"frame_sync_mode": "fps_mode"}), \
                patch.object(depth, "source_identity", return_value={"upstream_commit": depth.VDA_COMMIT, "source_sha256": "a" * 64}), \
                patch.object(depth, "hash_file", return_value=depth.VDA_WEIGHTS_SHA256), \
                patch.object(depth.subprocess, "run", side_effect=fake_run):
            identity = depth.depth_execution_identity(config)
            self.assertEqual(identity["runtime"]["easydict"], "1.13")
            self.assertIn("easydict", commands[-1][-1])
            runtime["easydict"] = "not_installed"
            with self.assertRaises(depth.VideoDepthError) as error:
                depth.depth_execution_identity(config)
            self.assertEqual(error.exception.code, "dependencies_missing")
        with patch.object(runner.importlib.metadata, "version", side_effect=lambda name: "1.13" if name == "easydict" else "1"):
            child_runtime = runner._runtime_versions()
        self.assertEqual(child_runtime["easydict"], "1.13")

    def test_owner_protocol_is_required_before_runner_work(self):
        import io
        fake_stdin = SimpleNamespace(buffer=io.BytesIO(b""))
        with patch.object(sys, "stdin", fake_stdin), self.assertRaises(depth.VideoDepthError) as error:
            depth.activate_parent_ownership()
        self.assertEqual(error.exception.code, "process_ownership_unavailable")

    def test_invalid_windows_job_name_is_rejected_without_opening_a_job(self):
        for value in (None, 123, "unrelated-job", "Local\\GenerationStudioVideoDepth-not-a-uuid"):
            with self.assertRaises(depth.VideoDepthError) as error:
                depth._join_windows_depth_job(value)
            self.assertEqual(error.exception.code, "process_ownership_unavailable")

    @unittest.skipUnless(os.name == "nt", "Windows Job登録拒否のfail-closed検証")
    def test_windows_job_assignment_failure_starts_no_model_work(self):
        code = (
            "import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();Path(sys.argv[2]).write_text('unsafe')"
        )
        marker = self.work / "model-started"
        failure = depth.VideoDepthError("process_ownership_unavailable", "job assignment denied")
        with patch.object(depth._WindowsDepthJob, "assign", side_effect=failure), \
                self.assertRaises(depth.VideoDepthError) as error:
            depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT), str(marker)],
                               work_dir=self.work, timeout=10, parent_watchdog=True)
        self.assertEqual(error.exception.code, "process_ownership_unavailable")
        self.assertFalse(marker.exists())

    def test_parent_hard_exit_during_startup_never_reaches_model_work(self):
        child_code = (
            "import sys,time;from pathlib import Path;sys.path.insert(0,sys.argv[2]);root=Path(sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "(root/'startup').write_text('before guard');time.sleep(.3);"
            "guard=activate_parent_ownership();(root/'model-started').write_text('unsafe');guard.close()"
        )
        command = [sys.executable, "-I", "-S", "-B", "-c", child_code, str(self.work), str(ROOT)]
        worker_code = (
            "import sys,os,time,threading,json;from pathlib import Path;sys.path.insert(0,sys.argv[2]);"
            + OWNER_BOOTSTRAP + "root=Path(sys.argv[1])\n"
            "def die():\n"
            " while not (root/'startup').exists():time.sleep(.01)\n"
            " os._exit(24)\n"
            "threading.Thread(target=die,daemon=True).start()\n"
            "_run_process(json.loads(sys.argv[3]),work_dir=root,timeout=10,parent_watchdog=True)\n"
        )
        worker = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", worker_code, str(self.work),
                                   str(ROOT), json.dumps(command)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertEqual(worker.wait(timeout=15), 24)
            time.sleep(1)
            self.assertFalse((self.work / "model-started").exists())
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=5)

    def test_isolated_bootstrap_bypasses_application_package_initializers(self):
        isolated = self.work / "isolated-repo"
        package = isolated / "packages" / "generation_studio"
        package.mkdir(parents=True)
        (isolated / "scripts").mkdir()
        for initializer in (package.parent / "__init__.py", package / "__init__.py"):
            initializer.write_text("raise RuntimeError('application package must not load before owner guard')", encoding="utf-8")
        shutil.copy2(ROOT / "packages/generation_studio/video_depth.py", package / "video_depth.py")
        entry = isolated / "scripts/run-video-depth.py"
        shutil.copy2(ROOT / "scripts/run-video-depth.py", entry)
        result = subprocess.run([sys.executable, "-I", "-S", "-B", str(entry), "--help"],
                                capture_output=True, timeout=10, check=True)
        self.assertIn(b"--parent-watchdog", result.stdout)
        code = (
            "import sys;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();print('isolated');guard.close()"
        )
        output = depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(isolated)],
                                    work_dir=self.work, timeout=10, parent_watchdog=True)
        self.assertEqual(output.strip(), b"isolated")

    def test_owned_subprocess_normal_completion_releases_guard(self):
        code = (
            "import sys;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();print('owned');guard.close()"
        )
        output = depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)],
                                    work_dir=self.work, timeout=10, parent_watchdog=True)
        self.assertEqual(output.strip(), b"owned")
        self.assertEqual(list(self.work.iterdir()), [])

    def test_guarded_deferred_site_restores_interpreter_metadata(self):
        baseline = subprocess.run([sys.executable, "-I", "-B", "-c", "import sys,json,importlib.metadata as m;print(json.dumps({'prefix':sys.prefix,'numpy':m.version('numpy')}))"],
                                  capture_output=True, check=True)
        code = (
            "import sys,json;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();import site;site.main();import importlib.metadata as m;"
            "print(json.dumps({'prefix':sys.prefix,'numpy':m.version('numpy')}));guard.close()"
        )
        actual = depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)],
                                    work_dir=self.work, timeout=10, parent_watchdog=True)
        self.assertEqual(json.loads(actual), json.loads(baseline.stdout))

    def test_owned_subprocess_cancellation_preserves_unrelated_process(self):
        code = (
            "import sys,time;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();time.sleep(30)"
        )
        unrelated = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time;time.sleep(30)"])
        started = time.monotonic()
        try:
            with self.assertRaises(depth.VideoDepthCancelled):
                depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)],
                                   work_dir=self.work, timeout=10, parent_watchdog=True,
                                   cancel_check=lambda: time.monotonic() - started > .5)
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_owner_guard_remains_active_during_interpreter_teardown(self):
        code = (
            "import sys,atexit,time;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP + "root=Path(sys.argv[2])\n"
            "def teardown():\n"
            " end=time.monotonic()+20\n"
            " while not (root/'cleanup').exists() and time.monotonic()<end:\n"
            "  (root/'teardown-heartbeat').write_text(str(time.monotonic()));time.sleep(.03)\n"
            "atexit.register(teardown);guard=activate_parent_ownership();guard.close()\n"
        )
        command = [sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT), str(self.work)]
        worker_code = (
            "import sys,os,time,threading,json;from pathlib import Path;sys.path.insert(0,sys.argv[2]);"
            + OWNER_BOOTSTRAP + "root=Path(sys.argv[1])\n"
            "def die():\n"
            " while not (root/'teardown-heartbeat').exists():time.sleep(.02)\n"
            " os._exit(25)\n"
            "threading.Thread(target=die,daemon=True).start()\n"
            "_run_process(json.loads(sys.argv[3]),work_dir=root,timeout=25,parent_watchdog=True)\n"
        )
        worker = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", worker_code, str(self.work),
                                   str(ROOT), json.dumps(command)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertEqual(worker.wait(timeout=15), 25)
            time.sleep(.3)
            previous = (self.work / "teardown-heartbeat").read_text()
            time.sleep(.3)
            self.assertEqual(previous, (self.work / "teardown-heartbeat").read_text())
        finally:
            (self.work / "cleanup").write_text("stop own teardown test")
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=5)
            time.sleep(.1)

    @unittest.skipIf(os.name == "nt", "Windowsはkernel Jobで子孫を終了する")
    def test_cancellation_stops_descendant_ignoring_sigterm(self):
        heartbeat = self.work / "resistant-heartbeat"
        child_code = (
            "import sys,signal,time;from pathlib import Path;root=Path(sys.argv[1]);"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN);end=time.monotonic()+20\n"
            "while not (root/'cleanup').exists() and time.monotonic()<end:\n"
            " (root/'resistant-heartbeat').write_text(str(time.monotonic()));time.sleep(.03)\n"
        )
        code = (
            "import sys,subprocess,time;sys.path.insert(0,sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();"
            "subprocess.Popen([sys.executable,'-I','-S','-c',sys.argv[3],sys.argv[2]]);time.sleep(20)"
        )
        try:
            with self.assertRaises(depth.VideoDepthCancelled):
                depth._run_process([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT), str(self.work), child_code],
                                   work_dir=self.work, timeout=10, parent_watchdog=True,
                                   cancel_check=heartbeat.exists)
            time.sleep(.3)
            previous = heartbeat.read_text()
            time.sleep(.3)
            self.assertEqual(previous, heartbeat.read_text())
        finally:
            (self.work / "cleanup").write_text("stop own test child")
            time.sleep(.1)

    @unittest.skipUnless(FFMPEG, "実子孫processの検証にはffmpegが必要")
    def test_hard_worker_exit_stops_runner_and_ffmpeg_tree(self):
        """Windows/Linux smoke。os._exitで親finallyを迂回し、所有子孫だけの停止を確認する。"""
        descendant_code = (
            "import sys,time;from pathlib import Path;root=Path(sys.argv[1]);"
            "end=time.monotonic()+30\n"
            "while not (root/'cleanup').exists() and time.monotonic()<end:\n"
            " (root/'descendant-heartbeat').write_text(str(time.monotonic()));time.sleep(.05)\n"
        )
        runner_code = (
            "import sys,os,time,json,subprocess;from pathlib import Path;"
            "sys.path.insert(0,sys.argv[2]);root=Path(sys.argv[1]);"
            + OWNER_BOOTSTRAP +
            "guard=activate_parent_ownership();"
            "child=subprocess.Popen([sys.executable,'-I','-S','-c',sys.argv[4],str(root)]);"
            "ffmpeg=subprocess.Popen([sys.argv[3],'-v','error','-re','-f','lavfi','-i',"
            "'testsrc2=size=16x16:rate=1','-threads','1','-f','null','-'],"
            "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
            "(root/'pids.json').write_text(json.dumps({'runner':os.getpid(),'ffmpeg':ffmpeg.pid}));"
            "end=time.monotonic()+30\n"
            "try:\n"
            " while not (root/'cleanup').exists() and time.monotonic()<end:\n"
            "  (root/'runner-heartbeat').write_text(str(time.monotonic()));time.sleep(.05)\n"
            "finally:\n"
            " if ffmpeg.poll() is None:ffmpeg.terminate()\n"
            " ffmpeg.wait(timeout=5);child.wait(timeout=5);guard.close()\n"
        )
        command = [sys.executable, "-I", "-S", "-B", "-c", runner_code, str(self.work), str(ROOT), str(FFMPEG), descendant_code]
        worker_code = (
            "import sys,os,time,threading,json;from pathlib import Path;sys.path.insert(0,sys.argv[2]);"
            + OWNER_BOOTSTRAP + "root=Path(sys.argv[1])\n"
            "def hard_exit():\n"
            " while not (root/'hard-exit').exists():time.sleep(.02)\n"
            " os._exit(23)\n"
            "threading.Thread(target=hard_exit,daemon=True).start()\n"
            "_run_process(json.loads(sys.argv[3]),work_dir=root,timeout=40,parent_watchdog=True)\n"
        )
        worker = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", worker_code,
                                   str(self.work), str(ROOT), json.dumps(command)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        unrelated = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time;time.sleep(30)"])
        handles = []
        windows_api = None
        try:
            deadline = time.monotonic() + 15
            while not all((self.work / name).exists() for name in ("runner-heartbeat", "descendant-heartbeat", "pids.json")):
                if worker.poll() is not None or time.monotonic() > deadline:
                    self.fail("所有guard起動前にworkerが終了したか、startup上限を超えました")
                time.sleep(.05)
            pids = json.loads((self.work / "pids.json").read_text())
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                windows_api = ctypes.WinDLL("kernel32", use_last_error=True)
                windows_api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
                windows_api.OpenProcess.restype = wintypes.HANDLE
                windows_api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
                windows_api.WaitForSingleObject.restype = wintypes.DWORD
                windows_api.CloseHandle.argtypes = (wintypes.HANDLE,)
                for pid in pids.values():
                    handle = windows_api.OpenProcess(0x100000, False, pid)
                    self.assertTrue(handle)
                    handles.append(handle)
            time.sleep(.2)
            (self.work / "hard-exit").write_text("exit own worker")
            self.assertEqual(worker.wait(timeout=10), 23)
            deadline = time.monotonic() + 5
            while True:
                if windows_api is not None:
                    stopped = all(windows_api.WaitForSingleObject(handle, 0) == 0 for handle in handles)
                elif Path("/proc").is_dir():
                    stopped = True
                    for pid in pids.values():
                        status = Path(f"/proc/{pid}/stat")
                        try:
                            if status.read_text().rsplit(")", 1)[1].strip().split()[0] != "Z":
                                stopped = False
                        except (FileNotFoundError, ProcessLookupError):
                            pass
                else:
                    stopped = time.monotonic() > deadline - 1
                if stopped:
                    break
                if time.monotonic() > deadline:
                    self.fail("親hard-exit後5秒以内に所有runner/ffmpegが停止しませんでした")
                time.sleep(.05)
            heartbeat_paths = [self.work / name for name in ("runner-heartbeat", "descendant-heartbeat")]
            previous = [path.read_text() for path in heartbeat_paths]
            time.sleep(.3)
            self.assertEqual(previous, [path.read_text() for path in heartbeat_paths])
            self.assertIsNone(unrelated.poll())
        finally:
            # 失敗時も自作processだけを終了できるcleanup signal。PID探索で他processを止めない。
            (self.work / "cleanup").write_text("stop own smoke processes")
            (self.work / "hard-exit").write_text("exit own worker")
            if worker.poll() is None:
                worker.wait(timeout=10)
            unrelated.terminate()
            unrelated.wait(timeout=5)
            if windows_api is not None:
                for handle in handles:
                    windows_api.CloseHandle(handle)
            time.sleep(.15)

    def test_unconfigured_runner_is_explicitly_unavailable(self):
        value = depth.depth_capability(depth.DepthRunnerConfig(ROOT))
        self.assertFalse(value["available"])
        self.assertEqual(value["reason_code"], "python_missing")
        self.assertEqual(value["verification"], "configuration_only")

    def test_workdir_cannot_escape_or_reuse(self):
        config = depth.DepthRunnerConfig(ROOT)
        with self.assertRaises(depth.VideoDepthError):
            depth._owned_directory(config, self.work / "outside")
        owned = depth._owned_directory(config, None)
        try:
            with self.assertRaises(FileExistsError):
                depth._owned_directory(config, owned)
        finally:
            shutil.rmtree(owned)

    def test_mock_completion_cannot_claim_real_inference(self):
        source = self.work / "source.mp4"
        source.write_bytes(b"not-a-video")
        config = depth.DepthRunnerConfig(ROOT, python=Path(sys.executable), source=self.work, weights=source,
                                        ffmpeg=FFMPEG, ffprobe=FFPROBE, device="cpu")
        def fake_process(*_args, **kwargs):
            (kwargs["work_dir"] / "result.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            return b""
        with patch.object(depth.DepthRunnerConfig, "validate"), patch.object(depth, "depth_execution_identity", return_value={"upstream_commit": "a", "source_sha256": "b", "runner_sha256": "c", "runtime": {}}), \
                patch.object(depth, "hash_file", return_value=depth.VDA_WEIGHTS_SHA256), \
                patch.object(depth, "_run_process", side_effect=fake_process), \
                self.assertRaises(depth.VideoDepthError) as error:
            depth.run_video_depth(source, config=config)
        self.assertEqual(error.exception.code, "inference_unverified")
        self.assertEqual(source.read_bytes(), b"not-a-video")

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobeが必要")
    def test_real_probe_and_decode_are_only_media_verification(self):
        video = self.work / "source.mp4"
        subprocess.run([str(FFMPEG), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30000/1001",
                        "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000", "-t", "0.5",
                        "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p", "-y", str(video)], check=True)
        before = depth.hash_file(video)
        config = depth.DepthRunnerConfig(ROOT, ffmpeg=FFMPEG, ffprobe=FFPROBE)
        media = depth.probe_video(video, config, self.work)
        self.assertTrue(media["has_audio"])
        self.assertEqual(media["frame_count"], 15)
        self.assertEqual(media["fps_numerator"], 30000)
        raw = self.work / "decoded.rgb"
        depth.decode_video(video, raw, media, config, self.work)
        self.assertEqual(raw.stat().st_size, 15 * 64 * 48 * 3)
        self.assertEqual(depth.hash_file(video), before)
        self.assertNotIn("inference_completed", media)

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobeが必要")
    def test_grayscale_encode_is_silent_same_dimensions_and_fps(self):
        media = depth.parse_probe(probe_payload(fps="30000/1001", count=15, audio=True))
        raw = self.work / "gray.raw"
        np.broadcast_to(np.linspace(0, 255, 64, dtype=np.uint8), (15, 48, 64)).tofile(raw)
        output = self.work / "depth.mp4"
        config = depth.DepthRunnerConfig(ROOT, ffmpeg=FFMPEG, ffprobe=FFPROBE)
        runner.encode_grayscale(raw, output, media, config, self.work)
        actual = depth.probe_video(output, config, self.work)
        self.assertFalse(actual["has_audio"])
        for name in ("width", "height", "frame_count", "fps_numerator", "fps_denominator"):
            self.assertEqual(actual[name], media[name])
        decoded = self.work / "gray.rgb"
        depth.decode_video(output, decoded, actual, config, self.work)
        pixels = np.fromfile(decoded, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
        self.assertLessEqual(int(np.max(np.abs(pixels[:, 0] - pixels[:, 1]))), 1)
        self.assertLessEqual(int(np.max(np.abs(pixels[:, 1] - pixels[:, 2]))), 1)
        self.assertNotIn("inference_completed", actual)

    @unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobeが必要")
    def test_invalid_bytes_do_not_pass_media_validation(self):
        video = self.work / "fake.mp4"
        video.write_bytes(b"0000ftypisomnotreal")
        config = depth.DepthRunnerConfig(ROOT, ffmpeg=FFMPEG, ffprobe=FFPROBE)
        with self.assertRaises(depth.VideoDepthError):
            depth.probe_video(video, config, self.work)


if __name__ == "__main__":
    unittest.main()
