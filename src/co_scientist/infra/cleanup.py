from __future__ import annotations

from typing import Optional

from co_scientist.config.settings import get_settings
from co_scientist.infra.lambda_api import LambdaAPIClient


def main(terminate: bool = False, instance_ids: Optional[list[str]] = None) -> None:
    settings = get_settings()
    if not settings.lambda_api_key:
        raise RuntimeError("LAMBDA_API_KEY is required")
    api = LambdaAPIClient(
        api_key=settings.lambda_api_key,
        base_url=settings.lambda_api_base,
        allow_termination=terminate,
    )
    data = api.list_instances()
    items = data.get("instances", []) if isinstance(data, dict) else []
    ids = [ins.get("id") for ins in items if isinstance(ins, dict) and ins.get("id")]
    print(f"Found {len(ids)} Lambda instance(s): {', '.join(str(x) for x in ids) if ids else '<none>'}")
    if not terminate:
        print("Dry-run only. Re-run with --terminate to actually terminate instances.")
        return

    target = [str(x) for x in (instance_ids or []) if str(x).strip()] or [str(x) for x in ids if x]
    if not target:
        print("No instances to terminate.")
        return
    api.terminate_instances(target)
    print(f"Terminate requested for {len(target)} instance(s).")


if __name__ == "__main__":
    main()
