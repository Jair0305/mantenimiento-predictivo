"""Cambia la versión que usa la API. Sirve para regresar a una anterior.

python -m mantenimiento.publicar v1
"""

import sys

from .modelo import publicar


def principal() -> None:
    """Revisa que la versión abra bien y la deja publicada."""
    if len(sys.argv) != 2:
        sys.exit("Di qué versión: python -m mantenimiento.publicar v1")
    try:
        modelo = publicar(sys.argv[1])
    except ValueError as error:
        sys.exit(f"No se publicó: {error}")
    r = modelo.ficha["prueba"]
    print(f"Publicada: {modelo.version}. En su prueba avisó de {r['avisadas']} de {r['fallas']}.")


if __name__ == "__main__":
    principal()
