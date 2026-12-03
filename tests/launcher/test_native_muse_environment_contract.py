from pathlib import Path


def test_native_muse_auth_refs_only_reach_provider_enabled_children():
    source = (Path(__file__).resolve().parents[2] / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    local = source.split("function Get-LocalApiEnvironment", 1)[1].split("function Get-ChildEnvironment", 1)[0]
    child = source.split("function Get-ChildEnvironment", 1)[1].split("function Get-ProcessIdentity", 1)[0]
    for suffix in ("COOKIE_FILE", "NODE_ID", "VM_ID"):
        key = f"GENERATION_STUDIO_MUSE_NATIVE_{suffix}"
        assert key not in local
        line = next(line for line in child.splitlines() if f"$map['{key}']" in line)
        assert "if ($IncludeProviderCredentials)" in line
        assert "else { '' }" in line
