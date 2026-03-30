import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

app = FastAPI(title="AutoML Engine", description="Phase 1 Production-Style AutoML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For dev purposes allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")

@app.get("/")
def read_root():
    return {"message": "AutoML Engine API is running. Check /docs for API documentation."}
