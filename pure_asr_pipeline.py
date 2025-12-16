# -*- coding: utf-8 -*-
"""
Pure ASR Pipeline - No Gemma 3 Validation
FastConformer (English) + IndicConformer (Indian) + SpeechBrain LID
"""

import asyncio
import time
import logging
from typing import Dict, Tuple
from concurrent.futures import ThreadPoolExecutor
import nemo.collections.asr as nemo_asr
from config import Config

logger = logging.getLogger(__name__)


class PureASRPipeline:
    """
    Pure ASR pipeline without Gemma 3 validation
    """
    
    def __init__(self, indic_model, fastconformer_model=None):
        """
        Initialize pure ASR pipeline
        
        Args:
            indic_model: Loaded IndicConformer model
            fastconformer_model: Loaded FastConformer model (for English)
        """
        self.indic_model = indic_model
        self.fastconformer_model = fastconformer_model
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # Initialize SpeechBrain language detector
        from speechbrain_lid import get_speechbrain_lid
        lid_model_path = Config.SPEECHBRAIN_LID_MODEL_PATH
        self.language_detector = get_speechbrain_lid(lid_model_path)
        
        logger.info("✅ Pure ASR Pipeline initialized")
        logger.info(f"   FastConformer (English): {'Loaded' if fastconformer_model else 'Not loaded'}")
        logger.info(f"   IndicConformer (Indian): Loaded")
        logger.info(f"   Gemma 3: DISABLED (pure ASR only)")
    
    def run_asr(self, audio_path: str, language: str = "auto") -> Tuple[str, str, str]:
        """
        Run ASR transcription with automatic language detection and model routing
        
        Args:
            audio_path: Path to audio file
            language: Language code or "auto" for automatic detection
            
        Returns:
            Tuple of (transcription, detected_language, model_used)
        """
        try:
            start = time.time()
            
            # Automatic language detection if needed
            if language == "auto" or not language:
                logger.info(f"🔍 Auto-detecting language for: {audio_path}")
                language = self.language_detector.detect_language(audio_path)
                logger.info(f"✅ Detected language: {language}")
            
            # Route to appropriate model based on language
            if language == "en" and self.fastconformer_model:
                # Use FastConformer for English (faster)
                logger.info(f"⚡ Transcribing with FastConformer (English): {audio_path}")
                transcription_result = self.fastconformer_model.transcribe([audio_path])
                model_used = "FastConformer"
            else:
                # Use IndicConformer for Indian languages
                logger.info(f"🎤 Transcribing with IndicConformer ({language}): {audio_path}")
                
                # Validate language for IndicConformer
                if hasattr(self.indic_model.tokenizer, 'tokenizers_dict'):
                    available_langs = list(self.indic_model.tokenizer.tokenizers_dict.keys())
                    if language not in available_langs:
                        logger.warning(f"⚠️  Language '{language}' not in available languages, using 'hi'")
                        language = "hi"
                
                transcription_result = self.indic_model.transcribe(
                    [audio_path],
                    batch_size=1,
                    language_id=language
                )
                model_used = "IndicConformer"
            
            # Extract transcription from result
            first_element = transcription_result[0]
            
            # If it's a list, get the first element
            if isinstance(first_element, list):
                if len(first_element) == 0:
                    logger.error("❌ ASR returned empty nested list")
                    return "", language, model_used
                transcription = first_element[0]
            else:
                transcription = first_element
            
            # Convert to string if needed
            if not isinstance(transcription, str):
                transcription = str(transcription)
            
            if not transcription or transcription.strip() == "":
                logger.warning("⚠️  ASR returned empty transcription")
                return "", language, model_used
            
            elapsed = time.time() - start
            logger.info(f"✅ {model_used} complete in {elapsed:.2f}s: {transcription[:50]}...")
            
            return transcription, language, model_used
            
        except Exception as e:
            logger.error(f"❌ ASR failed: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return "", language if 'language' in locals() else "unknown", "error"
    
    async def process(
        self,
        audio_path: str,
        language: str = "auto"
    ) -> Dict:
        """
        Process audio with pure ASR (no Gemma 3 validation)
        
        Args:
            audio_path: Path to audio file
            language: Language code or "auto" for automatic detection
            
        Returns:
            Dictionary with pure ASR results
        """
        pipeline_start = time.time()
        
        logger.info(f"🚀 Starting pure ASR processing: {audio_path} (language: {language})")
        
        # Run ASR
        loop = asyncio.get_event_loop()
        transcription, detected_lang, model_used = await loop.run_in_executor(
            self.executor,
            self.run_asr,
            audio_path,
            language
        )
        
        pipeline_time = time.time() - pipeline_start
        
        result = {
            "transcription": transcription if transcription else "[Empty]",
            "detected_language": detected_lang,
            "model_used": model_used,
            "processing_time": pipeline_time,
            "status": "success" if transcription else "asr_failed"
        }
        
        logger.info(f"✅ Pure ASR processing complete in {pipeline_time:.2f}s")
        
        return result
