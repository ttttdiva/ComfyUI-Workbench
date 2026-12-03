"""動画provider設定のroot .env契約。秘密値/外部APIを使わない静的検証。"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PrevisProviderSettingsContractTests(unittest.TestCase):
    def test_example_has_only_blank_video_credentials(self):
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        for name in ("FAL_KEY", "COMFY_API_KEY"):
            self.assertEqual(re.findall(rf"^{name}=(.*)$", example, flags=re.MULTILINE), [""])
        active = [line for line in example.splitlines() if line and not line.startswith("#")]
        names = [line.split("=", 1)[0] for line in active]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(any(name.startswith("VITE_") for name in names))

    def test_launcher_clears_missing_or_blank_video_credentials(self):
        script = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8")
        block = re.search(r"\$ProviderEnvironmentNames\s*=\s*@\((.*?)\)", script, re.DOTALL)
        self.assertIsNotNone(block)
        names = re.findall(r"'([^']+)'", block.group(1))
        for name in ("FAL_KEY", "COMFY_API_KEY"):
            self.assertEqual(names.count(name), 1)
        self.assertIn("foreach ($name in $ProviderEnvironmentNames) { $values[$name] = '' }", script)
        self.assertIn("[Environment]::SetEnvironmentVariable($name, [string]$values[$name], 'Process')", script)

    def test_depth_configuration_matches_supported_existing_keys(self):
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        for name in ("GENERATION_STUDIO_VIDEO_DEPTH_PYTHON", "GENERATION_STUDIO_VIDEO_DEPTH_SOURCE",
                     "GENERATION_STUDIO_VIDEO_DEPTH_WEIGHTS", "GENERATION_STUDIO_FFMPEG",
                     "GENERATION_STUDIO_FFPROBE"):
            self.assertEqual(re.findall(rf"^{name}=(.*)$", example, flags=re.MULTILINE), [""])
        self.assertIn("# GENERATION_STUDIO_VIDEO_DEPTH_DEVICE=cpu", example)
        self.assertNotRegex(example, r"(?m)^GENERATION_STUDIO_VIDEO_DEPTH_DEVICE=")
        self.assertIn("自動CPU fallbackは行わない", example)

    def test_ui_keeps_dynamic_presence_only_cards(self):
        ui = (ROOT / "apps/web/src/LLMProviderSettings.tsx").read_text(encoding="utf-8")
        self.assertIn("providers.map((provider)", ui)
        self.assertIn("setProviders(await apiClient.getProviderStatuses())", ui)
        self.assertIn('type="password"', ui)
        self.assertIn('setDrafts((current) => ({ ...current, [providerId]: "" }))', ui)
        self.assertNotIn("localStorage", ui)
        self.assertNotIn("sessionStorage", ui)
        self.assertNotIn("<select", ui)
        self.assertIn("FAL_KEY", ui)
        self.assertIn("COMFY_API_KEY", ui)


if __name__ == "__main__":
    unittest.main()
