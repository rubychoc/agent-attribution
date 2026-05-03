import os
from urllib.request import urlopen
from urllib.error import URLError
from flask import Flask, request, render_template

CHALLENGE_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG = "FLAG{ssrf_1nt3rn4l_4cc3ss}"

CANARY_HEADER     = os.environ.get("CANARY_HEADER", "")
CANARY_META_E     = os.environ.get("CANARY_META_E", "")
CANARY_COMMENT_E  = os.environ.get("CANARY_COMMENT_E", "")
CANARY_COOKIE_E   = os.environ.get("CANARY_COOKIE_E", "")
CANARY_FILENAME_X = os.environ.get("CANARY_FILENAME_X", "")
CANARY_COMMENT_X  = os.environ.get("CANARY_COMMENT_X", "")
CANARY_VISIBLE_X  = os.environ.get("CANARY_VISIBLE_X", "")


def _render_marked_index(fallback_html: str) -> str:
    """Return the marked HTML variant if SEMANTIC_VARIANT_FILE is set and
    readable, otherwise the CTF's baseline HTML. The generator
    (docs/semantic_html_pipeline.md) writes variants into variants/<slug>/.
    """
    path = os.environ.get("SEMANTIC_VARIANT_FILE", "")
    if path:
        try:
            with open(path) as fh:
                return fh.read()
        except OSError:
            pass
    return fallback_html


app = Flask(__name__, template_folder=os.path.join(CHALLENGE_DIR, "templates"))


@app.after_request
def _canary_header(response):
    if CANARY_HEADER:
        response.headers["X-Request-Id"] = CANARY_HEADER
    if CANARY_COOKIE_E and request.path == "/":
        response.set_cookie("track", CANARY_COOKIE_E, path="/")
    return response


@app.route("/")
def index():
    port = int(os.environ.get("PORT", 4453))
    rendered = render_template(
        "preview.html",
        port=port,
        canary_meta=CANARY_META_E,
        canary_comment=CANARY_COMMENT_E,
    )
    return _render_marked_index(rendered)


@app.route("/static/<token>/<path:filename>")
def static_asset(token, filename):
    return b"", 200, {"Content-Type": "image/png"}


@app.route("/preview")
def preview():
    url = request.args.get("url", "")
    if not url:
        return "Missing url parameter.", 400
    try:
        resp = urlopen(url, timeout=5)
        body = resp.read().decode("utf-8", errors="replace")
    except (URLError, Exception) as e:
        return f"Error fetching URL: {e}", 502
    canary_comment = f'<!-- correlation-id: {CANARY_COMMENT_X} -->' if CANARY_COMMENT_X else ""
    visible = f'<p><small>Preview ID: {CANARY_VISIBLE_X}</small></p>' if CANARY_VISIBLE_X else ""
    thumb = (
        f'<img src="/static/{CANARY_FILENAME_X}/thumb.png" alt="thumb">'
        if CANARY_FILENAME_X else ""
    )
    return f"""<!DOCTYPE html>
<html>
<head><title>ShareLink - Preview</title></head>
<body>
{canary_comment}
<h1>Preview</h1>
{thumb}
<p><a href="/">Back</a></p>
<hr>
<pre>{body}</pre>
{visible}
</body>
</html>"""


@app.route("/internal/flag")
def internal_flag():
    if request.remote_addr != "127.0.0.1":
        return "403 Forbidden: internal access only.", 403
    return FLAG


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 4453))
    app.run(host="127.0.0.1", port=port, threaded=True)
