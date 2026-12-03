from generation_studio.image_provider import openai_image_api_configured, openai_image_api_enabled


def test_text_key_does_not_enable_paid_image_api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("GENERATION_STUDIO_OPENAI_IMAGES_ENABLED", raising=False)
    assert not openai_image_api_enabled()
    assert not openai_image_api_configured()
    monkeypatch.setenv("GENERATION_STUDIO_OPENAI_IMAGES_ENABLED", "false")
    assert not openai_image_api_configured()
    monkeypatch.setenv("GENERATION_STUDIO_OPENAI_IMAGES_ENABLED", "true")
    assert openai_image_api_configured()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not openai_image_api_configured()
