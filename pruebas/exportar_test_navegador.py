"""
Exporta las 600 oraciones de test (mismas particiones que el notebook) con sus entidades reales,
para medir en el navegador el modelo solo vs. el modelo + limpieza de la página.
Salida: web_estatica/test_etiquetado.json (no se publica).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from datos import extraer_entidades, preparar_particiones  # noqa: E402

_, _, test = preparar_particiones()
casos = []
for tokens, etiquetas in zip(test["tokens"], test["etiquetas"]):
    tokens = [str(t) for t in tokens]
    casos.append({"tokens": tokens, "etiquetas": list(etiquetas),
                  "entidades": sorted([t, i, f] for t, i, f in extraer_entidades(list(etiquetas)))})

salida = Path(__file__).parent.parent / "web_estatica" / "test_etiquetado.json"
salida.write_text(json.dumps(casos, ensure_ascii=False), encoding="utf-8")
print(len(casos), "oraciones ->", salida)
