from __future__ import annotations

from co_scientist.config.settings import get_settings
from co_scientist.infra.lambda_api import LambdaAPIClient


def main() -> None:
    settings = get_settings()
    if not settings.lambda_api_key:
        raise RuntimeError("LAMBDA_API_KEY is required")
    api = LambdaAPIClient(api_key=settings.lambda_api_key, base_url=settings.lambda_api_base)
    api.terminate_all_instances()
    print("Terminated all active Lambda instances")


if __name__ == "__main__":
    main()
