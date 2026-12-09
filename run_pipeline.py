"""
Punto de entrada del pipeline de riesgo crediticio.

Ejemplos (desde la raíz del repositorio)::

    # Entrenar Champion y Runner-Up de las tres tareas (≈ 15 min; dominado por los dos stacking)
    python run_pipeline.py train

    # Solo los Runner-Up (modelos individuales, pocos minutos)
    python run_pipeline.py train --roles runner_up

    # Una tarea concreta
    python run_pipeline.py train --tasks classification_default --roles champion

    # Puntuar solicitudes nuevas con los Champion
    python run_pipeline.py predict --input nuevas_solicitudes.csv --output predicciones.csv

    # Resumen de los modelos entrenados
    python run_pipeline.py info
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.pipeline import CreditRiskPredictor, CreditRiskTrainingPipeline, load_manifest  # noqa: E402
from src.pipeline import config as C  # noqa: E402


def _setup_logging(log_file=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S", handlers=handlers, force=True)
    import warnings
    warnings.filterwarnings("ignore")  # mismo criterio que los cuadernos


def cmd_train(args):
    _setup_logging(args.output / "train.log")
    pipeline = CreditRiskTrainingPipeline(data_path=args.data, output_dir=args.output,
                                          tasks=args.tasks, roles=args.roles)
    _, results = pipeline.run()
    print("\nResumen (métrica principal en CV y en Test; entre paréntesis, la cifra del cuaderno):")
    for (task, role), rep in results.items():
        cmp_ = rep["comparacion_cuaderno"]
        cv_ref = cmp_.get("cv", {}).get("cuaderno")
        test_key = f"test.{rep['metrica_principal']}"
        test_ref = cmp_.get(test_key, {}).get("cuaderno")
        test_val = rep["test"]["regla_calibrada"][rep["metrica_principal"]]
        print(f"  {task:<24s} {role:<10s} {rep['modelo']:<32s} "
              f"{rep['metrica_principal']} CV {rep['cv']['media']:.4f} ({cv_ref}) | "
              f"Test {test_val:.4f} ({test_ref}) | {rep['regla_descripcion']}")
    return 0


def cmd_predict(args):
    _setup_logging()
    import pandas as pd
    df = pd.read_csv(args.input)
    predictor = CreditRiskPredictor.load(args.artifacts, role=args.role, tasks=args.tasks)
    result = predictor.predict(df, keep_input=not args.only_predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    logging.info("%d solicitudes puntuadas -> %s", len(result), args.output)
    return 0


def cmd_info(args):
    _setup_logging()
    manifest = load_manifest(args.artifacts)
    if manifest is None:
        print(f"No hay manifiesto en {args.artifacts}. Ejecute primero: python run_pipeline.py train")
        return 1
    d = manifest["datos"]
    print(f"Dataset: {d['dataset']}  (sha256 {d['sha256'][:12]}...)")
    print(f"Filas higienizadas {d['filas_higienizadas']:,} | Train {d['train']:,} | Test {d['test']:,}")
    print(f"Versiones: {manifest['versiones']}")
    for task, roles in manifest["modelos"].items():
        for role, m in roles.items():
            print(f"\n[{task} | {role}] {m['modelo']}  ->  {m['artefacto']}")
            print(f"   CV:    {m['cv']}")
            print(f"   Regla: {m['regla_decision']}")
            print("   Test:  " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in m["test"].items()))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Pipeline de riesgo crediticio (entrenamiento e inferencia).")
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="Entrena, calibra, evalúa en Test y guarda los artefactos.")
    tr.add_argument("--data", type=Path, default=C.DEFAULT_DATA_PATH, help="CSV original del dataset.")
    tr.add_argument("--output", type=Path, default=C.DEFAULT_ARTIFACTS_DIR, help="Carpeta de artefactos.")
    tr.add_argument("--tasks", nargs="+", choices=C.TASKS, default=list(C.TASKS))
    tr.add_argument("--roles", nargs="+", choices=C.ROLES, default=list(C.ROLES))
    tr.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="Puntúa solicitudes nuevas (CSV con los 9 predictores).")
    pr.add_argument("--input", type=Path, required=True)
    pr.add_argument("--output", type=Path, required=True)
    pr.add_argument("--artifacts", type=Path, default=C.DEFAULT_ARTIFACTS_DIR)
    pr.add_argument("--role", choices=C.ROLES, default="champion")
    pr.add_argument("--tasks", nargs="+", choices=C.TASKS, default=list(C.TASKS))
    pr.add_argument("--only-predictions", action="store_true",
                    help="Devuelve solo los 9 predictores y las predicciones, sin el resto de columnas.")
    pr.set_defaults(func=cmd_predict)

    info = sub.add_parser("info", help="Muestra el manifiesto de los modelos entrenados.")
    info.add_argument("--artifacts", type=Path, default=C.DEFAULT_ARTIFACTS_DIR)
    info.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
