"""Entrena (o re-entrena) el modelo de segmentación de hojas.

Uso:
    python entrenamiento/entrenar.py
    python entrenamiento/entrenar.py --modelo yolov8s-seg.pt --epocas 150 --batch 8

Los resultados quedan en entrenamiento/runs/. El mejor modelo es
entrenamiento/runs/<nombre>/weights/best.pt; cópialo a modelos/hojas/ para usarlo.
Las configuraciones de los entrenamientos anteriores están en entrenamiento/configuraciones/.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="yolov8n-seg.pt", help="modelo base de Ultralytics")
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--nombre", default="hojas")
    a = p.parse_args()

    YOLO(a.modelo).train(
        data=str(RAIZ / "dataset" / "hojas" / "dataset.yaml"),
        epochs=a.epocas,
        imgsz=a.imgsz,
        batch=a.batch,
        project=str(RAIZ / "entrenamiento" / "runs"),
        name=a.nombre,
    )


if __name__ == "__main__":
    main()
