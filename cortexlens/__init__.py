"""cortexlens: watch an LLM think, in 3D."""

from .adapters import Adapter, load_adapter
from .events import LayerRecord, ModelInfo, Step

__all__ = ["Adapter", "load_adapter", "LayerRecord", "ModelInfo", "Step", "serve"]
__version__ = "0.1.0"


def serve(adapter: Adapter, host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True):
    """Serve the viewer for an adapter you built yourself (e.g. from a notebook)."""
    import threading
    import webbrowser

    import uvicorn

    from .server import create_app

    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run(create_app(adapter), host=host, port=port, log_level="warning")
