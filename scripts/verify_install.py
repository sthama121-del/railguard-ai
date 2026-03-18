"""
scripts/verify_install.py
RailGuard AI — Environment Verification

Run this after pip install -r requirements.txt to confirm
everything is installed and Ollama is reachable.

Usage:
    python scripts/verify_install.py
"""

import sys


def check(name: str, fn):
    try:
        fn()
        print(f"✅ {name}")
        return True
    except Exception as e:
        print(f"❌ {name}: {e}")
        return False


def main():
    print("\n═══════════════════════════════════")
    print("RailGuard AI — Install Verification")
    print("═══════════════════════════════════\n")

    results = []

    # Python version
    results.append(check("Python 3.11+", lambda: (
        None if sys.version_info >= (3, 11)
        else (_ for _ in ()).throw(RuntimeError(f"Need 3.11+, got {sys.version}"))
    )))

    results.append(check("DuckDB", lambda: __import__("duckdb")))
    results.append(check("Polars", lambda: __import__("polars")))
    results.append(check("Pandas", lambda: __import__("pandas")))
    results.append(check("XGBoost", lambda: __import__("xgboost")))
    results.append(check("LightGBM", lambda: __import__("lightgbm")))
    results.append(check("scikit-learn", lambda: __import__("sklearn")))
    results.append(check("SHAP", lambda: __import__("shap")))
    results.append(check("ChromaDB", lambda: __import__("chromadb")))
    results.append(check("sentence-transformers", lambda: __import__("sentence_transformers")))
    results.append(check("LangChain", lambda: __import__("langchain")))
    results.append(check("LangGraph", lambda: __import__("langgraph")))
    results.append(check("langchain-ollama", lambda: __import__("langchain_ollama")))
    results.append(check("MLflow", lambda: __import__("mlflow")))
    results.append(check("Streamlit", lambda: __import__("streamlit")))
    results.append(check("FastAPI", lambda: __import__("fastapi")))
    results.append(check("Rich", lambda: __import__("rich")))
    results.append(check("PyYAML", lambda: __import__("yaml")))
    results.append(check("Loguru", lambda: __import__("loguru")))

    # Ollama connectivity
    def check_ollama():
        import urllib.request
        resp = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5)
        data = resp.read()
        import json
        tags = json.loads(data)
        models = [m["name"] for m in tags.get("models", [])]
        if not models:
            raise RuntimeError("Ollama running but no models pulled. Run: ollama pull mistral:7b-instruct-q4_K_M")
        print(f"   Available models: {', '.join(models[:3])}", end="")

    results.append(check("Ollama reachable at localhost:11434", check_ollama))

    # Config files
    def check_configs():
        from pathlib import Path
        required = ["configs/pipeline_config.yaml", "configs/model_config.yaml", "configs/agent_config.yaml"]
        missing = [f for f in required if not Path(f).exists()]
        if missing:
            raise RuntimeError(f"Missing config files: {missing}")

    results.append(check("Config files", check_configs))

    print()
    passed = sum(results)
    total = len(results)

    if passed == total:
        print(f"✅ All {total} checks passed. RailGuard AI is ready to run!")
        print("\nNext: python scripts/run_pipeline.py --full")
    else:
        print(f"⚠️  {passed}/{total} checks passed. Fix issues above before running.")
        print("\nSee RUNBOOK.md Section 12 for troubleshooting.")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
