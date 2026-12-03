"""Routing contract: the authenticated entry can never reach the direct API.

The entry boundary is the accepting listener.  These checks pin the Caddy
site → API upstream mapping and the launcher process wiring so a request on
the authenticated public site (:6003) cannot be forwarded to the
credential-free direct API (127.0.0.1:8001), and the direct API process never
receives credential-issuing configuration.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CADDYFILE = ROOT / "infra" / "caddy" / "Caddyfile"
LAUNCHER = ROOT / "scripts" / "generation-studio.ps1"


def _site_blocks() -> dict[str, str]:
    text = CADDYFILE.read_text(encoding="utf-8")
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    blocks: dict[str, str] = {}
    depth = 0
    header = ""
    body: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if depth == 0 and stripped.endswith("{"):
            header = stripped[:-1].strip()
            body = []
        elif depth > 0:
            body.append(line)
        depth += line.count("{") - line.count("}")
        # ``{$VAR}`` placeholders are balanced on one line and do not change depth.
        if depth == 0 and header:
            blocks[header] = "\n".join(body)
            header = ""
    return {key: value for key, value in blocks.items() if key.startswith("https://")}


def _api_upstreams(block: str) -> set[str]:
    handle = re.search(r"handle @studio_api \{(.*?)\n\s*\}", block, re.DOTALL)
    assert handle, "site must route /api/v1/* through @studio_api"
    return set(re.findall(r"reverse_proxy\s+(\S+)", handle.group(1)))


def _block_for(port: int) -> str:
    matches = [body for header, body in _site_blocks().items() if f":{port}" in header]
    assert len(matches) == 1, f"exactly one site must listen on :{port}"
    return matches[0]


def test_public_site_proxies_api_only_to_the_authenticated_public_api() -> None:
    public = _block_for(6003)
    assert _api_upstreams(public) == {"127.0.0.1:8000"}
    assert "8001" not in public


def test_direct_site_proxies_api_only_to_the_direct_api() -> None:
    direct = _block_for(6013)
    assert _api_upstreams(direct) == {"127.0.0.1:8001"}
    assert "8000" not in direct


def test_direct_site_restricts_the_socket_peer_to_private_ranges() -> None:
    direct = _block_for(6013)
    public = _block_for(6003)

    matcher = "@direct_non_private not remote_ip private_ranges"
    deny = 'respond @direct_non_private "Forbidden" 403'
    assert matcher in direct
    assert deny in direct
    assert direct.index("route {") < direct.index(matcher) < direct.index(deny)
    assert direct.index(deny) < direct.index("handle @studio_api {")
    # Keep the peer allowlist on the no-auth direct listener only.
    assert "direct_non_private" not in public
    assert "remote_ip private_ranges" not in public
    # The matcher uses the socket peer; client-controlled forwarding headers
    # are not consulted to decide whether the direct entry is reachable.
    assert "X-Forwarded-For" not in direct
    assert "Forwarded" not in direct


def test_every_reverse_proxy_to_the_direct_api_is_inside_the_direct_site() -> None:
    for header, body in _site_blocks().items():
        if "127.0.0.1:8001" in body:
            assert ":6013" in header and ":6003" not in header


def test_launcher_ports_match_the_caddy_mapping() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8-sig")
    assert "$DirectApiHost = '127.0.0.1'" in launcher
    assert "$DirectApiPort = 8001" in launcher
    assert "$DirectSitePort = 6013" in launcher
    ensure_api = launcher.split("function Ensure-Api(", 1)[1].split("\nfunction ", 1)[0]
    assert "'apps.api.launcher'" in ensure_api and "direct_main" not in ensure_api
    assert "apps.api.main:app" not in ensure_api


def test_direct_api_process_is_marked_and_never_receives_credential_issuing_inputs() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8-sig")
    env_fn = launcher.split("function Get-DirectApiEnvironment(", 1)[1].split("\nfunction ", 1)[0]
    assert "Get-ChildEnvironment $Config $true $false" in env_fn  # no AoiTalk receiver map
    assert "$env['GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS'] = (Get-WorkerPollSettings $Config).max_poll_seconds" in env_fn
    assert "$env['GENERATION_STUDIO_BOOTSTRAP_TOKEN'] = ''" in env_fn
    assert "$env['GENERATION_STUDIO_PROCESS_ENTRYPOINT'] = 'direct'" in env_fn
    assert "$env['GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP'] = 'false'" in env_fn
    ensure_direct = launcher.split("function Ensure-DirectApi(", 1)[1].split("\nfunction ", 1)[0]
    assert "'apps.api.direct_main:app', '--host', $DirectApiHost, '--port', [string]$DirectApiPort" in ensure_direct


def test_normal_start_and_api_recovery_bring_up_the_direct_entry() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8-sig")
    start = launcher.split("function Start-All", 1)[1].split("function Show-Status", 1)[0]
    assert start.index("Ensure-Api $config $python $state") < start.index("Ensure-DirectApi $config $python $state")
    assert start.index("Ensure-DirectApi $config $python $state") < start.index("Ensure-Caddy $config $caddy $dist $state")
    assert "$browserUrl = Get-DirectEntryUrl $config" in start
    recovery = launcher.split("function Start-ApiExisting", 1)[1].split("\nfunction ", 1)[0]
    assert recovery.index("Ensure-Api $config $python $state -ExistingApiOnly") < recovery.index(
        "Ensure-DirectApi $config $python $state -ExistingApiOnly"
    )
