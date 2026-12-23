"""Checks on the Docker files. They cannot build or run anything (Docker is not needed to run
these tests); they only guard the rules that matter: no secrets in the files, ports kept local,
the one-time setup runs before the API, and nothing stray is copied into the image."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_compose_has_the_four_services(compose):
    assert set(compose["services"]) == {"gateway", "init", "api", "ui"}


def test_published_ports_are_bound_to_this_machine_only(compose):
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} to every network"


def test_no_secret_value_is_written_in_the_compose_file(compose):
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "sk-" not in text
    # Keys are only read by name from the user's .env, never written as a literal value.
    assert "${OPENAI_API_KEY" in text
    assert "${LITELLM_MASTER_KEY" in text


def test_the_one_time_setup_finishes_before_the_api_starts(compose):
    api = compose["services"]["api"]["depends_on"]
    assert api["init"]["condition"] == "service_completed_successfully"
    assert api["gateway"]["condition"] == "service_healthy"


def test_the_screen_waits_for_a_healthy_api(compose):
    assert compose["services"]["ui"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_containers_listen_on_all_container_addresses_and_find_the_gateway_by_name(compose):
    for name in ("api", "ui"):
        env = compose["services"][name]["environment"]
        assert env["RM_HOST"] == "0.0.0.0"
    assert compose["services"]["api"]["environment"]["LLM_PROVIDER"] == "gateway"
    assert compose["services"]["api"]["environment"]["LLM_BASE_URL"] == "http://gateway:4000/v1"
    assert compose["services"]["ui"]["environment"]["RM_API_URL"] == "http://api:8000"


def test_the_image_does_not_run_as_root():
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    assert any(line.strip().startswith("USER ") and "root" not in line for line in lines)


def test_dockerignore_keeps_secrets_and_local_data_out_of_the_image():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".env", ".git", ".venv*", "chroma_db", "data", "clients.csv"):
        assert entry in ignored, f"{entry} would be copied into the image"


def test_gateway_config_takes_keys_from_the_environment():
    config = yaml.safe_load((ROOT / "docker" / "litellm_config.yaml").read_text(encoding="utf-8"))
    assert config["model_list"][0]["model_name"] == "rm-openai"
    assert config["general_settings"]["master_key"] == "os.environ/LITELLM_MASTER_KEY"
    assert "api_key" not in config["model_list"][0]["litellm_params"]


def test_env_example_lists_the_new_key_names_without_values():
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    assert values["OPENAI_API_KEY"] == ""
    assert values["LITELLM_MASTER_KEY"] == ""


def test_gateway_has_a_backup_model_limits_and_a_log(compose):
    config = yaml.safe_load((ROOT / "docker" / "litellm_config.yaml").read_text(encoding="utf-8"))
    models = {m["model_name"]: m["litellm_params"]["model"] for m in config["model_list"]}
    assert config["router_settings"]["fallbacks"] == [{"rm-openai": ["rm-backup", "rm-local"]}]
    assert models["rm-backup"] != models["rm-openai"]
    assert models["rm-local"].startswith("ollama_chat/")  # the last backup must not depend on OpenAI
    assert config["litellm_settings"]["callbacks"] == "gateway_hooks.handler"
    gateway = compose["services"]["gateway"]
    assert any("gateway_hooks.py:/app/gateway_hooks.py:ro" in v for v in gateway["volumes"])
    assert any(v.startswith("gateway_logs:") for v in gateway["volumes"]) and "gateway_logs" in compose["volumes"]
    for name in ("OLLAMA_API_BASE", "GATEWAY_DAILY_BUDGET_USD", "GATEWAY_MAX_CALLS_PER_MINUTE", "GATEWAY_LOG_DIR"):
        assert name in gateway["environment"]
