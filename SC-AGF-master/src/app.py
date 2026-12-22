"""Compatibility entrypoint forwarding to the unified ifg.api.main service."""
from ifg.api.main import MessageRequest as Req, app, create_app, run
from ifg.ml.features import spans_for

__all__ = ["Req", "app", "create_app", "run", "spans_for"]

if __name__ == "__main__":
    run()
