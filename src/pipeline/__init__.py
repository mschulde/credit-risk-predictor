"""
Pipeline de producción del sistema de riesgo crediticio.

Orquesta, sin modificar los módulos existentes de ``src``, el flujo decidido en
los Cuadernos 01–04: higienización → partición maestra → Champion y Runner-Up de
cada tarea → regla de decisión calibrada sobre predicciones Out-of-Fold →
evaluación única en Test → artefactos → inferencia sobre solicitudes nuevas.
"""

from .inference import CreditRiskPredictor, load_manifest, validate_applications
from .training import CreditRiskTrainingPipeline

__all__ = ["CreditRiskTrainingPipeline", "CreditRiskPredictor", "load_manifest", "validate_applications"]
