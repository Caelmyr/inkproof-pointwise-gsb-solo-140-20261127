import os

from .server import create_app


def main():
    app = create_app()
    app.run(
        host=os.environ.get("INKPROOF_HOST", "0.0.0.0"),
        port=int(os.environ.get("INKPROOF_INTERNAL_PORT", "8080")),
        debug=False,
        use_reloader=False,
        threaded=True,
    )


if __name__ == "__main__":
    main()
