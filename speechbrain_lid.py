# -*- coding: utf-8 -*-
"""
Flash 2.0 ASR - SpeechBrain Language Identification
Acoustic-based language detection using VoxLingua107 ECAPA-TDNN
"""

import os
import logging
import torch
import torchaudio
from speechbrain.pretrained import EncoderClassifier

logger = logging.getLogger(__name__)


class SpeechBrainLID:
    """
    SpeechBrain VoxLingua107 language identifier
    Supports 107 languages including 11 Indian languages
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize SpeechBrain LID model with speed optimizations
        
        Args:
            model_path: Path to local model or HuggingFace model ID
        """
        # Use local model if available, otherwise download from HuggingFace
        if model_path and os.path.exists(model_path):
            self.model_source = model_path
            logger.info(f"📥 Loading SpeechBrain LID from local path: {model_path}")
        else:
            self.model_source = "speechbrain/lang-id-voxlingua107-ecapa"
            logger.info(f"📥 Loading SpeechBrain LID from HuggingFace: {self.model_source}")
        
        try:
            # Determine device (GPU if available for faster inference)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"🔧 Using device: {self.device}")
            
            # Load the pre-trained model with speed optimizations
            self.classifier = EncoderClassifier.from_hparams(
                source=self.model_source,
                savedir="tmpdir_lid",  # Temporary directory for model files
                run_opts={"device": self.device}  # Use GPU if available
            )
            
            # Set to eval mode for faster inference
            self.classifier.eval()
            
            # Disable gradients for speed
            for param in self.classifier.mods.parameters():
                param.requires_grad = False
            
            # Supported Indian languages mapping (VoxLingua107 code -> IndicConformer code)
            self.indian_language_map = {
                'hi': 'hi',  # Hindi
                'ta': 'ta',  # Tamil
                'te': 'te',  # Telugu
                'kn': 'kn',  # Kannada
                'ml': 'ml',  # Malayalam
                'bn': 'bn',  # Bengali
                'gu': 'gu',  # Gujarati
                'mr': 'mr',  # Marathi
                'pa': 'pa',  # Punjabi (Panjabi)
                'ur': 'ur',  # Urdu
                'as': 'as',  # Assamese
                'ne': 'ne',  # Nepali
                'en': 'en',  # English
            }
            
            # Cache for recently detected languages (speed optimization)
            self._cache = {}
            self._cache_max_size = 100
            
            logger.info(f"✅ SpeechBrain LID loaded successfully")
            logger.info(f"   Device: {self.device}")
            logger.info(f"   Supported Indian languages: {len(self.indian_language_map)}")
            logger.info(f"   Speed optimizations: ✅ Enabled")
            
        except Exception as e:
            logger.error(f"❌ Failed to load SpeechBrain LID: {e}")
            raise
    
    def detect_language(self, audio_path: str, top_k: int = 1) -> str:
        """
        Detect language from audio file (OPTIMIZED FOR SPEED <300ms)
        
        Args:
            audio_path: Path to audio file
            top_k: Number of top predictions to consider (default 1 for speed)
            
        Returns:
            Detected language code (2-letter ISO code)
        """
        try:
            # Check cache first (speed optimization)
            cache_key = os.path.basename(audio_path)
            if cache_key in self._cache:
                return self._cache[cache_key]
            
            # Convert to WAV if needed (to avoid TorchCodec dependency)
            audio_for_lid = audio_path
            temp_wav = None
            
            if not audio_path.lower().endswith('.wav'):
                try:
                    import tempfile
                    import subprocess
                    
                    # Create temp WAV file
                    temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
                    
                    # Use ffmpeg to convert (faster and more reliable than torchaudio for MP3)
                    cmd = [
                        'ffmpeg', '-i', audio_path,
                        '-ar', '16000',  # Resample to 16kHz
                        '-ac', '1',       # Mono
                        '-y',             # Overwrite
                        temp_wav
                    ]
                    
                    result = subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10
                    )
                    
                    if result.returncode == 0:
                        audio_for_lid = temp_wav
                    else:
                        logger.warning(f"FFmpeg conversion failed, using original file")
                        audio_for_lid = audio_path
                    
                except Exception as e:
                    logger.warning(f"Audio conversion failed: {e}, using original file")
                    audio_for_lid = audio_path
            
            # Classify the audio with no_grad for speed
            # Load audio manually to avoid TorchCodec issues
            with torch.no_grad():
                # Load audio using torchaudio (works for WAV)
                waveform, sample_rate = torchaudio.load(audio_for_lid)
                
                # Resample if needed
                if sample_rate != 16000:
                    resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                    waveform = resampler(waveform)
                
                # Ensure mono
                if waveform.shape[0] > 1:
                    waveform = torch.mean(waveform, dim=0, keepdim=True)
                
                # Move to device
                waveform = waveform.to(self.device)
                
                # Get prediction using encode_batch
                embeddings = self.classifier.encode_batch(waveform)
                scores = self.classifier.mods.classifier(embeddings).squeeze(1)
                
                # Get predicted class
                predicted_id = torch.argmax(scores, dim=-1).item()
                
                # Get language from label encoder
                if hasattr(self.classifier.hparams, 'label_encoder'):
                    predicted_class = self.classifier.hparams.label_encoder.decode_ndim(torch.tensor([predicted_id]))
                else:
                    predicted_class = [str(predicted_id)]
                
                prediction = (scores, embeddings, predicted_class)
            
            # Clean up temp file
            if temp_wav and os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except:
                    pass
            
            # Extract predictions and scores
            # prediction is a tuple: (scores, embeddings, predicted_class)
            if isinstance(prediction, tuple) and len(prediction) >= 3:
                scores = prediction[0]  # Tensor of scores
                predicted_class = prediction[2]  # List of predicted classes
                
                # Get the top prediction
                if isinstance(predicted_class, list) and len(predicted_class) > 0:
                    top_lang = predicted_class[0]
                else:
                    top_lang = str(predicted_class)
                
                # Extract language code (format: "en: English" -> "en")
                if ':' in top_lang:
                    lang_code = top_lang.split(':')[0].strip()
                else:
                    lang_code = top_lang.strip()
                
                # Get confidence score (fast tensor operation)
                if scores is not None and len(scores.shape) > 0:
                    confidence = torch.max(torch.softmax(scores, dim=-1)).item()
                else:
                    confidence = 0.0
                
                # Map to IndicConformer language code
                mapped_lang = self.indian_language_map.get(lang_code, lang_code)
                
                # If not an Indian language or English, default to Hindi
                if mapped_lang not in self.indian_language_map.values():
                    mapped_lang = 'hi'
                
                # Ultra-low confidence threshold for maximum speed (0.15)
                if confidence < 0.15:
                    mapped_lang = 'hi'
                
                # Cache the result
                if len(self._cache) >= self._cache_max_size:
                    # Remove oldest entry
                    self._cache.pop(next(iter(self._cache)))
                self._cache[cache_key] = mapped_lang
                
                # Minimal logging for speed
                logger.debug(f"Detected: {mapped_lang} (conf: {confidence:.2f})")
                return mapped_lang
                
            else:
                return 'hi'  # Default to Hindi
                
        except Exception as e:
            logger.error(f"❌ LID failed: {e}")
            return 'hi'  # Default to Hindi on error
    
    def detect_language_with_confidence(self, audio_path: str) -> tuple:
        """
        Detect language and return confidence score (SPEED OPTIMIZED)
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (language_code, confidence_score)
        """
        try:
            # Classify with no_grad for speed
            with torch.no_grad():
                prediction = self.classifier.classify_file(audio_path)
            
            if isinstance(prediction, tuple) and len(prediction) >= 3:
                scores = prediction[0]
                predicted_class = prediction[2]
                
                # Get top prediction
                if isinstance(predicted_class, list) and len(predicted_class) > 0:
                    top_lang = predicted_class[0]
                else:
                    top_lang = str(predicted_class)
                
                # Extract language code
                if ':' in top_lang:
                    lang_code = top_lang.split(':')[0].strip()
                else:
                    lang_code = top_lang.strip()
                
                # Get confidence (optimized)
                if scores is not None:
                    confidence = torch.max(torch.softmax(scores, dim=-1)).item()
                else:
                    confidence = 0.0
                
                # Map to IndicConformer code
                mapped_lang = self.indian_language_map.get(lang_code, lang_code)
                
                # Default to Hindi if not supported
                if mapped_lang not in self.indian_language_map.values():
                    mapped_lang = 'hi'
                    confidence = 0.5
                
                return (mapped_lang, confidence)
                
            return ('hi', 0.5)
            
        except Exception as e:
            logger.error(f"❌ LID failed: {e}")
            return ('hi', 0.0)


# Singleton
_speechbrain_lid = None

def get_speechbrain_lid(model_path: str = None):
    """Get global SpeechBrain LID instance"""
    global _speechbrain_lid
    if _speechbrain_lid is None:
        _speechbrain_lid = SpeechBrainLID(model_path)
    return _speechbrain_lid
