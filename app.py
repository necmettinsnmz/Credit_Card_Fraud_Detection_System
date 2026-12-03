"""Application entrypoint for WSGI servers (gunicorn app:app) and local runs."""

from fraud_detection.web import create_app, main

app = create_app()

if __name__ == "__main__":
    main()
