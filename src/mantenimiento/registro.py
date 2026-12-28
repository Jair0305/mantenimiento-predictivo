"""Guarda cada lectura que llega y lo que encontró la persona que la revisó."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from .datos import RAIZ
from .modelo import LIMITE_FUERA

BASE = Path(os.environ.get("MANTENIMIENTO_BASE", RAIZ / "estado" / "lecturas.db"))

TABLA = """
CREATE TABLE IF NOT EXISTS lecturas (
  id INTEGER PRIMARY KEY,
  cuando TEXT NOT NULL,
  version TEXT NOT NULL,
  datos TEXT NOT NULL,
  riesgo REAL NOT NULL,
  aviso INTEGER NOT NULL,
  fuera INTEGER NOT NULL,
  fallo INTEGER -- vacío hasta que alguien revisa la máquina
)
"""


class Registro:
    """Un archivo de SQLite con las lecturas y sus revisiones."""

    def __init__(self, archivo: Path) -> None:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        self.archivo = archivo
        with closing(self.abrir()) as base, base:
            base.execute(TABLA)

    def abrir(self) -> sqlite3.Connection:
        """Una conexión nueva por operación: SQLite no las comparte entre hilos."""
        return sqlite3.connect(self.archivo)

    def anotar(self, version: str, datos: dict, riesgo: float, aviso: bool, fuera: bool) -> int:
        """Guarda una lectura y regresa su número."""
        fila = (
            datetime.now(UTC).isoformat(timespec="seconds"),
            version,
            json.dumps(datos),
            riesgo,
            aviso,
            fuera,
        )
        with closing(self.abrir()) as base, base:
            cursor = base.execute(
                "INSERT INTO lecturas (cuando, version, datos, riesgo, aviso, fuera) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                fila,
            )
            return cursor.lastrowid

    def revisar(self, numero: int, fallo: bool) -> bool:
        """Anota si la máquina sí tenía falla. Falso si esa lectura no existe."""
        with closing(self.abrir()) as base, base:
            cursor = base.execute("UPDATE lecturas SET fallo = ? WHERE id = ?", (fallo, numero))
            return cursor.rowcount == 1

    def revisadas(self) -> list[dict]:
        """Las lecturas que alguien ya revisó, con lo que encontró."""
        with closing(self.abrir()) as base:
            filas = base.execute(
                "SELECT id, datos, fallo FROM lecturas WHERE fallo IS NOT NULL ORDER BY id"
            ).fetchall()
        return [{"id": id_, **json.loads(datos), "falla": fallo} for id_, datos, fallo in filas]

    def resumen(self, version: str, ultimas: int = 200) -> dict:
        """Cuántas lecturas hay y si esa versión del modelo ya se quedó atrás."""
        with closing(self.abrir()) as base:
            lecturas, avisos, revisadas, con_falla = base.execute(
                "SELECT COUNT(*), COALESCE(SUM(aviso), 0), COUNT(fallo), COALESCE(SUM(fallo), 0) "
                "FROM lecturas"
            ).fetchone()
            recientes, fuera = base.execute(
                "SELECT COUNT(*), COALESCE(SUM(fuera), 0) FROM "
                "(SELECT fuera FROM lecturas WHERE version = ? ORDER BY id DESC LIMIT ?)",
                (version, ultimas),
            ).fetchone()
        return {
            "lecturas": lecturas,
            "avisos": avisos,
            "revisadas": revisadas,
            "con_falla": con_falla,
            "recientes": recientes,
            "recientes_fuera_de_lo_visto": fuera,
            # Con menos de 20 lecturas, una sola ya movería demasiado el porcentaje.
            "reentrenar": recientes >= 20 and fuera / recientes > LIMITE_FUERA,
        }
