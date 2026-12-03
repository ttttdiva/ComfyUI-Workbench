from generation_studio.shared_local_config import SharedLocalConfig


def test_shared_local_config_is_opt_in_and_fail_closed():
    assert not SharedLocalConfig.from_env({}).enabled
    assert not SharedLocalConfig.from_env({"GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED": "1"}).enabled
    assert not SharedLocalConfig.from_env({"GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED": "1", "GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID": "../bad"}).enabled
    assert not SharedLocalConfig.from_env({"GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED": "1", "GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID": "qwen", "GENERATION_STUDIO_SHARED_LOCAL_LLM_ORIGIN": "http://example.com"}).enabled


def test_shared_local_config_projects_explicit_profile():
    config = SharedLocalConfig.from_env({"GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED": "true", "GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID": "qwen"})
    assert config.enabled
    assert config.profiles[0].model_id == "shared:qwen"
