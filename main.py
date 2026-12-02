import uvicorn

from config import APP_HOST, APP_PORT


def main():
    """Start the SOP QA RAG API service."""
    uvicorn.run("app:app", host=APP_HOST, port=APP_PORT, reload=False)


if __name__ == "__main__":
    main()
