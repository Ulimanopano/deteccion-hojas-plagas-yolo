"""Exporta modelos a NCNN, el formato más rápido para Raspberry Pi.

Uso (ejecútalo en la propia Raspberry):
    python pruebas/exportar_ncnn.py
    python pruebas/exportar_ncnn.py --modelos modelos/hojas/s.pt --imgsz 416

Crea una carpeta junto a cada modelo, por ejemplo modelos/hojas/n_ncnn_model/.
probar_camara.py (y la app Botanic-G) la detectan y la usan automáticamente.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", default=["modelos/hojas/n.pt", "modelos/plantas/Planta.pt"])
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()

    for ruta in a.modelos:
        print(f"Exportando {ruta} (imgsz={a.imgsz})...")
        YOLO(str(RAIZ / ruta)).export(format="ncnn", imgsz=a.imgsz)
    print("Listo.")


if __name__ == "__main__":
    main()
