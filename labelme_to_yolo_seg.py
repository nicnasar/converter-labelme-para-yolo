import json
import argparse
from pathlib import Path

# COMANDO PARA RODAR: python labelme_to_yolo_seg.py --input dataset_labelme --output dataset_yolo

def load_classes(classes_path: Path):
    if classes_path.exists():
        names = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        name_to_id = {n: i for i, n in enumerate(names)}
        return names, name_to_id
    return [], {}

def save_classes(classes_path: Path, names):
    classes_path.write_text("\n".join(names) + "\n", encoding="utf-8")

def rect_to_polygon(points):
    # Labelme rectangle: two points (x1,y1) (x2,y2) -> 4-point polygon clockwise
    (x1, y1), (x2, y2) = points
    x_min, x_max = sorted([x1, x2])
    y_min, y_max = sorted([y1, y2])
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]

def normalize_polygon(poly, w, h):
    return [(max(0.0, min(1.0, x / w)), max(0.0, min(1.0, y / h))) for x, y in poly]

def valid_polygon(poly):
    # precisa de pelo menos 3 pontos e não pode ter None
    return poly is not None and len(poly) >= 3 and all(p is not None and len(p) == 2 for p in poly)

def convert_one(json_path: Path, labels_dir: Path, classes, name_to_id, ignore_unknown=False):
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # Tenta obter dimensões
    w = data.get("imageWidth", None)
    h = data.get("imageHeight", None)
    if w is None or h is None:
        # Como fallback, tenta abrir a imagem (opcional). Aqui vamos exigir que JSON tenha width/height.
        raise ValueError(f"{json_path.name}: faltam imageWidth/imageHeight no JSON.")

    shapes = data.get("shapes", [])
    lines = []
    for s in shapes:
        label = s.get("label", "").strip()
        stype = s.get("shape_type", "polygon")
        pts = s.get("points", [])

        if stype == "rectangle":
            poly = rect_to_polygon(pts)
        elif stype == "polygon":
            poly = [(float(x), float(y)) for x, y in pts]
        else:
            # Ignora outros tipos (line, circle, point etc.)
            continue

        if not valid_polygon(poly):
            continue

        if label not in name_to_id:
            if ignore_unknown:
                # pula objetos cuja classe não está no classes.txt quando ignorar é desejado
                continue
            # adiciona nova classe dinamicamente
            classes.append(label)
            name_to_id[label] = len(classes) - 1

        cid = name_to_id[label]
        poly_norm = normalize_polygon(poly, w, h)
        # Gera a linha: class_id seguido por pares x y
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly_norm)
        lines.append(f"{cid} {coords}")

    # Escreve .txt apenas se existirem objetos
    if lines:
        # nome do .txt: igual ao da imagem (sem extensão) se possível; caso contrário, usa o do json
        img_name = Path(data.get("imagePath", json_path.stem)).stem
        out_txt = labels_dir / f"{img_name}.txt"
        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description="Converter Labelme JSON -> YOLO Segmentation .txt")
    ap.add_argument("--input", required=True, help="Pasta com .json do Labelme")
    ap.add_argument("--output", required=True, help="Pasta de saída base (criamos ./labels dentro)")
    ap.add_argument("--classes", default="", help="Arquivo classes.txt (opcional). Se não existir, será criado.")
    ap.add_argument("--ignore-unknown", action="store_true",
                    help="Ignorar shapes com rótulos não listados em classes.txt (em vez de criar novas classes).")
    args = ap.parse_args()

    input_dir = Path(args.input)
    out_base = Path(args.output)
    labels_dir = out_base / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    classes_path = Path(args.classes) if args.classes else (out_base / "classes.txt")
    classes, name_to_id = load_classes(classes_path)

    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        print(f"Nenhum .json encontrado em: {input_dir}")
        return

    n_ok, n_err = 0, 0
    for jp in json_files:
        try:
            convert_one(jp, labels_dir, classes, name_to_id, ignore_unknown=args.ignore_unknown)
            n_ok += 1
        except Exception as e:
            print(f"[ERRO] {jp.name}: {e}")
            n_err += 1

    # salva (ou atualiza) classes.txt
    save_classes(classes_path, classes)

    print(f"Finalizado. Convertidos: {n_ok}, Erros: {n_err}")
    print(f"Labels em: {labels_dir}")
    print(f"Classes em: {classes_path}")

if __name__ == "__main__":
    main()
