"""Compatibility entrypoint forwarding to the unified ifg.api.main service."""
from ifg.api.main import MessageRequest as Msg, app as web, run

__all__ = ["Msg", "run", "web"]

if __name__ == "__main__":
    run()
