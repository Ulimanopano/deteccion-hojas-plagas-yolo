"""Compara varios modelos sobre el mismo video: confianza promedio y velocidad.

Uso:
    python pruebas/comparar_modelos.py
    python pruebas/comparar_modelos.py --video videos/plaga.mp4 --modelos modelos/hojas/n.pt modelos/hojas/x.pt

Sirve para elegir el modelo y el imgsz más adecuados para la Raspberry Pi.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="videos/matriz.mp4")
    p.add_argument("--modelos", nargs="+",
                   default=[f"modelos/hojas/{t}.pt" for t in ("n", "s", "m", "l", "x")])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--frames", type=int, default=200, help="frames a procesar por modelo")
    a = p.parse_args()

    print(f"{'modelo':12s} {'confianza':>10s} {'detecciones':>12s} {'FPS':>6s}")
    for ruta in a.modelos:
        modelo = YOLO(str(RAIZ / ruta))
        cap = cv2.VideoCapture(str(RAIZ / a.video))
        confs, n, inicio = [], 0, time.time()
        while n < a.frames:
            ok, frame = cap.read()
            if not ok:
                break
            r = modelo.predict(frame, imgsz=a.imgsz, verbose=False)[0]
            confs += [b.conf.item() for b in r.boxes]
            n += 1
        cap.release()
        fps = n / (time.time() - inicio)
        prom = sum(confs) / len(confs) if confs else 0
        print(f"{Path(ruta).stem:12s} {prom:10.3f} {len(confs):12d} {fps:6.1f}")


if __name__ == "__main__":
    main()
