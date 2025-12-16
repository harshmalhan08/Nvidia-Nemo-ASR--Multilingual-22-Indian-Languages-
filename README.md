# NO-GEMMA ASR - Pure ASR System

## Overview

Pure ASR system with **NO Gemma 3 validation**. Uses only:
- **FastConformer** for English (~200ms)
- **IndicConformer** for 22 Indian languages (~450ms)
- **SpeechBrain LID** for language detection (~100ms)

**Total Speed**: ~300ms for English, ~550ms for Indian languages

## Features

✅ **Pure ASR Output** - No post-processing, no validation
✅ **Native Code-Switching** - IndicConformer handles it naturally
✅ **Lightning Fast** - No Gemma 3 delay
✅ **23 Languages** - English + 22 Indian languages
✅ **Simple & Reliable** - Fewer moving parts

## Setup

### 1. Install Dependencies

```bash
cd NO-GEMMA_ASR
pip install -r requirements.txt

# Install FFmpeg (for MP3 support)
sudo apt install ffmpeg
```

### 2. Configure Environment

Create `.env` file:

```bash
cp .env.template .env
# Edit .env with your model paths
```

### 3. Start Server

```bash
python asr_api.py
```

Server runs on `http://0.0.0.0:8005`

## API Usage

### Health Check

```bash
curl http://localhost:8005/health
```

### Transcribe Audio

```bash
curl -X POST "http://localhost:8005/process?language=auto" \
  -F "file=@audio.mp3"
```

### Response

```json
{
  "request_id": "uuid",
  "status": "success",
  "transcription": "मैं office जा रहा हूं",
  "detected_language": "hi",
  "model_used": "IndicConformer",
  "processing_time": 0.55,
  "timestamp": "2025-12-15T18:50:00"
}
```

## Code-Switching

**IndicConformer handles code-switching natively**:

```
Input Audio: "मैं office जा रहा हूं"
Output: "मैं office जा रहा हूं"
```

- Hindi words → Devanagari script
- English words → Latin script
- **No post-processing needed!**

## Performance

| Language | Speed | Model |
|----------|-------|-------|
| English | ~200ms | FastConformer |
| Hindi | ~450ms | IndicConformer |
| Tamil | ~450ms | IndicConformer |
| Telugu | ~450ms | IndicConformer |
| All 22 Indian | ~450ms | IndicConformer |

## File Structure

```
NO-GEMMA_ASR/
├── asr_api.py              # FastAPI server
├── pure_asr_pipeline.py    # Pure ASR pipeline
├── speechbrain_lid.py      # Language detection
├── config.py               # Configuration
├── requirements.txt        # Dependencies
├── .env.template           # Environment template
└── README.md              # This file
```

## Advantages Over G312B-ASR

| Feature | NO-GEMMA ASR | G312B-ASR |
|---------|--------------|-----------|
| **Speed** | ⚡ ~300-550ms | 🐌 ~600-900ms |
| **Accuracy** | ✅ Pure ASR | ⚠️ Gemma can mess up |
| **Simplicity** | ✅ 3 components | ❌ 4 components |
| **Reliability** | ✅ No API calls | ⚠️ Gemma API can fail |
| **Code-switching** | ✅ Native | ⚠️ Post-processed |

## When to Use

**Use NO-GEMMA ASR when**:
- You want **pure ASR output**
- You need **maximum speed**
- You trust **IndicConformer's native code-switching**
- You want **simplicity and reliability**

**Use G312B-ASR when**:
- You need **heavy post-processing**
- You want to **force specific formatting**
- You're okay with **slower speed**
- You can handle **Gemma API failures**

## Troubleshooting

### Issue: LID TorchCodec Error
**Solution**: Install FFmpeg: `sudo apt install ffmpeg`

### Issue: Slow Performance
**Check**:
- GPU available? (`nvidia-smi`)
- Models on GPU? (check logs for "Using device: cuda")
- FFmpeg installed? (for fast MP3 conversion)

### Issue: Wrong Language Detection
**Check**:
- Audio quality (clear speech, >3 seconds)
- Background noise (minimal)
- SpeechBrain model loaded correctly

## Production Deployment

```bash
# Start with nohup
nohup python asr_api.py > server.log 2>&1 &

# Or use systemd service
sudo systemctl start no-gemma-asr
```

## License

Same as parent project
