"""Abre la página: python -m mantenimiento"""

import argparse
import threading
import webbrowser

import uvicorn

from .api import crear_app


def principal() -> None:
    """Levanta la API en esta computadora y abre el navegador."""
    opciones = argparse.ArgumentParser(prog="python -m mantenimiento")
    opciones.add_argument("--host", default="127.0.0.1")
    opciones.add_argument("--puerto", type=int, default=8765)
    opciones.add_argument("--sin-navegador", action="store_true")
    o = opciones.parse_args()
    app = crear_app()
    if not o.sin_navegador:
        abrir = threading.Timer(1, webbrowser.open, [f"http://127.0.0.1:{o.puerto}"])
        abrir.daemon = True  # si el puerto está ocupado, el programa termina sin abrir nada
        abrir.start()
    uvicorn.run(app, host=o.host, port=o.puerto)


if __name__ == "__main__":
    principal()
