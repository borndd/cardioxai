"""One entry point for everything (works the same on Windows, macOS and Linux).

    python manage.py train [--tune 50]   train the model (optionally tune XGBoost first)
    python manage.py serve [--port 8000] start the REST API
    python manage.py ui                  start the Streamlit web page (needs the API running)
    python manage.py test                run the unit and integration tests
    python manage.py bench [--quick]     run ALL experiments -> results/ (CSV, figures, LaTeX tables)
    python manage.py stress-live         live stress test with a console dashboard (for the demo)
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def setup_logging():
    from cardioxai import config
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(config.LOG_DIR / "cardioxai.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )


def main():
    p = argparse.ArgumentParser(description="CardioXAI")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tune", type=int, default=0, help="number of Optuna trials (0 = no tuning)")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    sub.add_parser("ui")
    sub.add_parser("test")
    b = sub.add_parser("bench")
    b.add_argument("--quick", action="store_true", help="fewer repetitions (smoke test, NOT for the paper)")
    b.add_argument("--only", nargs="*", help="run only some experiments, e.g. --only e1 e3")
    sl = sub.add_parser("stress-live")
    sl.add_argument("--max-concurrency", type=int, default=64)
    args = p.parse_args()

    if args.cmd == "train":
        setup_logging()
        from cardioxai.training import train
        card = train(tune_trials=args.tune)
        m = card["test_metrics"]
        print(f"\nModel {card['version']} saved to models/")
        print(f"Decision threshold (recall >= 0.90 on CV): {card['threshold']:.3f}")
        print(f"Test: AUC {m['auc']:.3f} | sensitivity {m['sensitivity']:.3f} | "
              f"specificity {m['specificity']:.3f} | accuracy {m['accuracy']:.3f}")
    elif args.cmd == "serve":
        setup_logging()
        logging.getLogger("werkzeug").setLevel(logging.WARNING)
        from cardioxai.api import create_app
        app = create_app()
        print(f"CardioXAI API on http://{args.host}:{args.port}/api/v1/health  (Ctrl+C to stop)")
        app.run(host=args.host, port=args.port, threaded=True)
    elif args.cmd == "ui":
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py")]))
    elif args.cmd == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")]))
    elif args.cmd == "bench":
        sys.path.insert(0, str(ROOT))
        from benchmarks.run_all import run_all
        run_all(quick=args.quick, only=args.only)
    elif args.cmd == "stress-live":
        sys.path.insert(0, str(ROOT))
        from benchmarks.live_stress import main as live
        live(max_concurrency=args.max_concurrency)


if __name__ == "__main__":
    main()
