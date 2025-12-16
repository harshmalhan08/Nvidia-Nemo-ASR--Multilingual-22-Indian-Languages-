# -*- coding: utf-8 -*-
"""
NO-GEMMA ASR - Pure ASR Pipeline (No Gemma 3 Validation)
FastAPI server with FastConformer + IndicConformer + SpeechBrain LID
Port: 8005
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict
import nemo.collections.asr as nemo_asr
import os
import time
import uuid
import shutil
import logging
from datetime import datetime

from config import Config
from pure_asr_pipeline import PureASRPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="NO-GEMMA ASR API",
    description="Pure ASR with FastConformer + IndicConformer + SpeechBrain LID (No Gemma 3)",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
fastconformer_model = None
indic_model = None
asr_pipeline = None


# Response Models
class ProcessResponse(BaseModel):
    request_id: str
    status: str
    transcription: str
    detected_language: str
    model_used: str
    processing_time: float
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: Dict[str, bool]
    config: Dict
    uptime: float


# Startup
startup_time = time.time()


@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global fastconformer_model, indic_model, asr_pipeline
    
    logger.info("=" * 80)
    logger.info("🚀 Starting NO-GEMMA ASR API (Pure ASR)")
    logger.info("=" * 80)
    
    try:
        # Validate configuration
        Config.validate()
        logger.info(f"✅ Configuration validated")
        
        # Load FastConformer (English - faster)
        logger.info(f"📥 Loading FastConformer (English) from: {Config.FASTCONFORMER_MODEL_PATH}")
        fastconformer_model = nemo_asr.models.ASRModel.restore_from(
            Config.FASTCONFORMER_MODEL_PATH
        )
        fastconformer_model.eval()
        logger.info(f"✅ FastConformer loaded")
        
        # Load IndicConformer (Indian languages)
        logger.info(f"📥 Loading IndicConformer (22 languages) from: {Config.INDIC_MODEL_PATH}")
        indic_model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
            Config.INDIC_MODEL_PATH
        )
        indic_model.eval()
        logger.info(f"✅ IndicConformer loaded")
        
        # Initialize Pure ASR Pipeline
        logger.info(f"📥 Initializing Pure ASR Pipeline...")
        asr_pipeline = PureASRPipeline(indic_model, fastconformer_model)
        logger.info(f"✅ Pure ASR Pipeline ready")
        
        logger.info("=" * 80)
        logger.info("✅ ALL SYSTEMS READY!")
        logger.info(f"   ⚡ FastConformer: English (~200ms)")
        logger.info(f"   🌍 IndicConformer: 22 Indian languages (~450ms)")
        logger.info(f"   🔍 SpeechBrain LID: 107 languages")
        logger.info(f"   ❌ NO Gemma 3 (pure ASR only - fastest mode)")
        logger.info(f"   🚀 Server running on port {Config.PORT}")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"❌ Failed to load models: {e}")
        raise


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint"""
    return {
        "message": "NO-GEMMA ASR API - Pure ASR Output",
        "version": "1.0.0",
        "status": "running",
        "features": {
            "gemma3_validation": False,
            "code_switching": "Native ASR (IndicConformer handles it)",
            "languages": "23 (English + 22 Indian)"
        },
        "endpoints": {
            "process": "/process (POST)",
            "health": "/health (GET)",
            "docs": "/docs (GET)"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if indic_model and fastconformer_model else "unhealthy",
        models_loaded={
            "fastconformer": fastconformer_model is not None,
            "indicconformer": indic_model is not None,
            "asr_pipeline": asr_pipeline is not None
        },
        config=Config.get_info(),
        uptime=time.time() - startup_time
    )


@app.post("/process", response_model=ProcessResponse)
async def process_audio(
    file: UploadFile = File(..., description="Audio file (WAV, MP3, FLAC, etc.)"),
    language: Optional[str] = Query("auto", description="Language code or 'auto'")
):
    """
    Process audio with pure ASR (no Gemma 3 validation)
    
    Args:
        file: Audio file to process
        language: Language code or 'auto' for detection
        
    Returns:
        Pure ASR transcription
    """
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    logger.info(f"[{request_id}] 🎵 New request: {file.filename}")
    
    # Check if models loaded
    if not indic_model or not asr_pipeline:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Validate file type
    allowed_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}"
        )
    
    # Save uploaded file
    temp_file_path = os.path.join(Config.UPLOAD_DIR, f"{request_id}_{file.filename}")
    
    try:
        # Save file
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"[{request_id}] 💾 File saved: {temp_file_path}")
        
        # Process with pure ASR pipeline
        logger.info(f"[{request_id}] ⚡ Starting pure ASR processing...")
        
        # Use 'auto' for automatic language detection if not specified
        lang_code = language if language and language != "auto" else "auto"
        
        result = await asr_pipeline.process(
            temp_file_path,
            language=lang_code
        )
        
        processing_time = time.time() - start_time
        
        logger.info(f"[{request_id}] ✅ Processing complete in {processing_time:.2f}s")
        
        return ProcessResponse(
            request_id=request_id,
            status="success",
            transcription=result["transcription"],
            detected_language=result["detected_language"],
            model_used=result["model_used"],
            processing_time=processing_time,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"[{request_id}] ❌ Processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Cleanup
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            logger.info(f"[{request_id}] 🗑️  Cleaned up temp file")


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"🚀 Starting server on {Config.HOST}:{Config.PORT}")
    
    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        log_level="info"
    )
