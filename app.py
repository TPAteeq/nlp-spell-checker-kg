"""Flask backend for the Intelligent Spell Checker.

Run:
    python app.py            # then open http://127.0.0.1:5050

Endpoints
    GET  /                  web interface
    POST /api/check         {"text": ..., "mode": "intelligent"|"baseline"|"kg"|"multilingual"}
    POST /api/finalize      {"original": ..., "corrected": ..., "decisions": [...]}
    POST /api/dictionary    {"word": ...}  add a word to the user dictionary
    GET  /api/kg            knowledge-graph summary (Task B)
Original and corrected text are printed to the terminal for every request.
"""
import os
import sys
import threading
import time

from flask import Flask, jsonify, render_template, request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from speller import IntelligentSpellChecker, BaselineSpellChecker  # noqa: E402

app = Flask(__name__)
_checkers = {}
_lock = threading.Lock()      # checkers keep per-request state; serialise access
_user_words = set()           # user dictionary, applied to every checker (also ones created later)


def get_checker(mode):
    """Lazily construct checkers (KG modes need the Spanish resources too)."""
    if mode not in _checkers:
        if mode == "baseline":
            _checkers[mode] = BaselineSpellChecker()
        elif mode == "multilingual":
            from kg.kg_checker import MultilingualSpellChecker
            _checkers[mode] = MultilingualSpellChecker()
        elif mode == "kg":
            from kg.kg_checker import KGSpellChecker
            _checkers[mode] = KGSpellChecker()
        else:
            _checkers[mode] = IntelligentSpellChecker()
        for w in _user_words:
            _checkers[mode].add_to_dictionary(w)
    return _checkers[mode]


def log_terminal(title, original, corrected, extra=""):
    bar = "=" * 78
    print(f"\n{bar}\n[{time.strftime('%H:%M:%S')}] {title}{extra}\n{bar}")
    print(f"ORIGINAL : {original}")
    print(f"CORRECTED: {corrected}")
    print(bar, flush=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/check", methods=["POST"])
def api_check():
    payload = request.get_json(force=True)
    text = (payload.get("text") or "").strip()
    mode = payload.get("mode", "intelligent")
    if not text:
        return jsonify({"error": "empty text"}), 400
    t0 = time.time()
    with _lock:
        result = get_checker(mode).check(text)
    result["mode"] = mode
    result["elapsed_ms"] = round((time.time() - t0) * 1000)
    log_terminal(f"CHECK ({mode})", text, result["corrected_text"],
                 f"  - {len(result['issues'])} issue(s), {result['elapsed_ms']} ms")
    for i in result["issues"]:
        top = ", ".join(f"{c['word']}:{c['final_score']:.3f}" for c in i["candidates"][:3])
        print(f"  [{i['error_type']:>11}] {i['original']!r:>16} -> {i['suggestion']!r:<16}"
              f" action={i['action']:<7} candidates: {top}")
    return jsonify(result)


@app.route("/api/finalize", methods=["POST"])
def api_finalize():
    p = request.get_json(force=True)
    decisions = p.get("decisions", [])
    log_terminal("USER-APPROVED TEXT", p.get("original", ""), p.get("corrected", ""),
                 f"  - {len(decisions)} decision(s)")
    for d in decisions:
        print(f"  {d.get('decision'):>9}: {d.get('original')!r} -> {d.get('final')!r}")
    return jsonify({"ok": True})


@app.route("/api/dictionary", methods=["POST"])
def api_dictionary():
    word = (request.get_json(force=True).get("word") or "").strip()
    if not word:
        return jsonify({"error": "empty word"}), 400
    with _lock:
        _user_words.add(word)
        for chk in _checkers.values():
            chk.add_to_dictionary(word)
    print(f"[dictionary] added {word!r}")
    return jsonify({"ok": True, "word": word})


@app.route("/api/kg")
def api_kg():
    from kg.knowledge_graph import load_kg
    kg = load_kg()
    return jsonify(kg.summary())


if __name__ == "__main__":
    print("Loading language resources (first run builds caches)...")
    get_checker("intelligent")
    get_checker("baseline")
    port = int(os.environ.get("PORT", 5050))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False)
