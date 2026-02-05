from __future__ import annotations

from co_scientist.config.settings import get_settings
from co_scientist.infra.lambda_api import LambdaAPIClient


def main() -> None:
    settings = get_settings()
    if not settings.lambda_api_key:
        raise RuntimeError("LAMBDA_API_KEY is required")
    api = LambdaAPIClient(api_key=settings.lambda_api_key, base_url=settings.lambda_api_base)
    data = api.list_instances()
    items = data.get("instances", []) if isinstance(data, dict) else []
    ids = [ins.get("id") for ins in items if isinstance(ins, dict) and ins.get("id")]
    print("Termination is disabled by policy. No instances were terminated.")
    print(f"Found {len(ids)} Lambda instance(s): {', '.join(str(x) for x in ids) if ids else '<none>'}")


if __name__ == "__main__":
    main()
