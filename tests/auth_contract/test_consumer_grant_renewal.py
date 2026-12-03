from datetime import UTC, datetime

import httpx
import pytest

from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig, AoiTalkAuthProviderError, HttpAoiTalkProviderClient,
    PrivateConsumerGrant,
)


@pytest.mark.asyncio
async def test_renewal_preserves_original_binding_and_bounds():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    epoch = int(now.timestamp())
    config = AoiTalkAuthConfig(client_id="synthetic-client")
    grant = PrivateConsumerGrant("old", epoch - 1, "synthetic-proof", epoch + 120,
                                 config.client_id, "73", "synthetic-subject")
    responses = [{"ticket": "new", "expires_at": epoch + 60}]

    def handler(request):
        assert request.url.path == "/at/api/auth/handoff/consumer-renew"
        assert request.read() == b'{"consumer_app":"73","renewal_proof":"synthetic-proof"}'
        return httpx.Response(200, json=responses[0])

    client = HttpAoiTalkProviderClient(transport=httpx.MockTransport(handler))
    renewed = await client.renew_consumer_grant(config, grant, clock=lambda: now)
    assert renewed.ticket == "new"
    assert renewed.source_expires_at == grant.source_expires_at
    assert renewed.subject == grant.subject
    responses[0] = {"ticket": "new", "expires_at": epoch + 61}
    with pytest.raises(AoiTalkAuthProviderError):
        await client.renew_consumer_grant(config, grant, clock=lambda: now)
    responses[0] = {"ticket": "new", "expires_at": epoch + 121}
    with pytest.raises(AoiTalkAuthProviderError):
        await client.renew_consumer_grant(config, grant, clock=lambda: now)
    with pytest.raises(AoiTalkAuthProviderError):
        await client.renew_consumer_grant(config, grant, clock=lambda: datetime.fromtimestamp(epoch + 120, UTC))
