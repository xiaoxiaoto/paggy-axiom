import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.apps.https.health import router as health_router
from src.apps.https.v1.pipeline import router as pipeline_router
from src.commons.logging import LogManager
from src.configs.settings import settings

app = FastAPI(title=settings.name, debug=settings.debug)

if settings.allowed_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins)

app.include_router(health_router)
app.include_router(pipeline_router)

if __name__ == "__main__":
    LogManager.configure(level="DEBUG" if settings.debug else "INFO")
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=settings.debug)
