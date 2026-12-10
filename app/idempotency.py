"""Recuerda los IDs de mensajes ya recibidos para no procesarlos dos veces.

Meta puede reenviar el mismo webhook (reintenta hasta por 36 horas). Por ahora los IDs
viven en memoria y se pierden al reiniciar el servidor; en la Fase 6 pasarán a la base de datos.
"""

from collections import OrderedDict


class SeenMessageIds:
    """Conjunto con tamaño máximo: al llenarse, olvida los IDs más antiguos."""

    def __init__(self, max_size: int = 10_000) -> None:
        self._ids: OrderedDict[str, None] = OrderedDict()
        self._max_size = max_size

    def check_and_add(self, message_id: str) -> bool:
        """Devuelve True si el ID es nuevo (y lo guarda); False si ya se había visto."""
        if message_id in self._ids:
            return False
        self._ids[message_id] = None
        if len(self._ids) > self._max_size:
            self._ids.popitem(last=False)
        return True
