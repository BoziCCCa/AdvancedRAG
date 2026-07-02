import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, request, jsonify
from flask_cors import CORS
from config import INDEX_FLAT

app = Flask(__name__)
CORS(app)


@app.route("/ask-question", methods=["POST"])
def ask_question():
    from graph import run_graph

    data = request.get_json(force=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    technique = data.get("technique", "ragfusion")
    use_crag = data.get("use_crag", True)
    index_name = data.get("index_name", INDEX_FLAT)

    result = run_graph(question, technique=technique, use_crag=use_crag, index_name=index_name)
    return jsonify({
        "answer": result["answer"],
        "grade": result.get("grade") or None,
        "game": result.get("game"),
        "num_docs": len(result.get("documents", [])),
    })


if __name__ == "__main__":
    app.run(debug=True)
