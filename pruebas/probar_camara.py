"""Prueba un modelo en tiempo real con la cámara y muestra los FPS.

Uso:
    python pruebas/probar_camara.py
    python pruebas/probar_camara.py --modelo modelos/plantas/Planta.pt --camara 1

Si existe la versión NCNN del modelo (ver pruebas/exportar_ncnn.py) se usa sola,
porque es la más rápida en Raspberry Pi.
Teclas: ESPACIO = activar/desactivar la red, Q = salir.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def cargar(modelo_rel):
    pt = RAIZ / modelo_rel
    ncnn = pt.with_name(pt.stem + "_ncnn_model")
    if ncnn.is_dir():
        print(f"Usando {ncnn.name} (NCNN)")
        return YOLO(str(ncnn), task="segment")
    print(f"Usando {pt.name}")
    return YOLO(str(pt))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="modelos/hojas/n.pt")
    p.add_argument("--camara", type=int, default=0)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--ancho", type=int, default=640)
    p.add_argument("--alto", type=int, default=480)
    a = p.parse_args()

    modelo = cargar(a.modelo)
    cap = cv2.VideoCapture(a.camara)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.alto)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {a.camara}")

    usar_red = True
    fps = 0.0
    print("ESPACIO = activar/desactivar la red, Q = salir")
    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer la cámara")
            break
        if usar_red:
            frame = modelo.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0].plot()
        fps = 0.9 * fps + 0.1 * (1 / max(time.time() - t0, 1e-6))
        cv2.putText(frame, f"{fps:.1f} FPS {'' if usar_red else '(red apagada)'}", (10, 25),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1)
        cv2.imshow("Prueba en tiempo real - ESPACIO=red Q=salir", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord(" "):
            usar_red = not usar_red
        elif tecla == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
