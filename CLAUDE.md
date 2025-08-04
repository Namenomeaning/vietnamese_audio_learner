# Vietnamese Audio Learning Tool

## Overview
AI-powered tool for analyzing Vietnamese audio files with automatic transcription, text correction, and content summarization. Uses GPU acceleration and LLM-based text correction for optimal performance.

## How to Run
```bash
source .venv/bin/activate && uv run main.py
```

## Key Features
- 🚀 **GPU Acceleration**: Fast processing with CUDA support
- ⚡ **Gemini 2.5 Flash-Lite**: Optimized batch processing with rate limiting
- 🤖 **LLM-First Text Correction**: Let AI handle all intelligent processing
- 📝 **Multiple Export Formats**: Markdown, Text, and JSON export options
- 🎯 **Simplified Architecture**: Minimal preprocessing, maximum LLM power

## Architecture

### Core Components
1. **Audio Preprocessor** (`audio/preprocessor.py`)
   - Handles various audio formats (WAV, MP3, FLAC, M4A, OGG)
   - GPU-accelerated loading with CPU fallback
   - Simple normalization (no complex preprocessing)

2. **Speech Recognition** (`models/speech_recognition.py`)
   - Vietnamese wav2vec2 model with GPU optimization
   - Batch processing for efficiency
   - FP16 precision for faster inference
   - Simplified quality assessment

3. **Text Correction** (`models/text_corrector.py`)
   - Gemini 2.5 Flash-Lite for batch text correction
   - Rate limiting (15 requests/min, 250k tokens/min)
   - LLM-driven processing (no hardcoded rules)

4. **Content Summarization** (`models/summarization.py`)
   - AI-powered outline and timeline generation
   - Vietnamese-optimized prompts
   - Structured content analysis

5. **Batch Processor** (`models/batch_processor.py`)
   - Async processing with concurrency limits
   - Smart rate limiting and token management
   - Error handling and fallback mechanisms

### Web Interface (`interface/gradio_app.py`)
- Modern Gradio interface with custom styling
- Real-time progress tracking
- Export functionality with multiple formats
- Quality indicators in transcript display

## Configuration

### Environment Variables
```bash
GOOGLE_API_KEY=your_gemini_api_key_here
```

### Key Parameters
- **Batch Size**: 8 segments per API call
- **Max Concurrent Batches**: 3
- **Rate Limits**: 15 requests/min, 250k tokens/min
- **Audio Chunk Duration**: 10 seconds
- **Max File Size**: 500MB

## Quality Indicators
- ✨ **LLM Corrected**: Segment was improved by AI
- **[Empty segment]**: No speech detected (shown in transcript)

## Performance Optimizations
1. **CUDA Graphs**: Stable GPU processing with model warmup
2. **Batch Processing**: Process 8 segments simultaneously
3. **Rate Limiting**: Intelligent API quota management  
4. **Simplified Pipeline**: Minimal preprocessing for faster processing
5. **Concurrent Processing**: Up to 3 parallel API calls
6. **LLM-First Approach**: Let AI do the heavy lifting, not hardcoded rules

## Testing
```bash
# Test batch processor
source .venv/bin/activate && uv run test_batch_processor.py

# Test interface fixes
source .venv/bin/activate && uv run test_interface_fixes.py

# Test audio quality improvements
source .venv/bin/activate && uv run test_audio_quality_fixes.py
```

## Common Issues & Solutions

### CUDA Graph Warnings
```
skipping cudagraphs due to cpu device
```
**Solution**: Model warmup implemented to stabilize CUDA graphs

### MP3 Metadata Errors
```
[src/libmpg123/id3.c:process_comment():587] error
```
**Solution**: Multiple fallback loading strategies (torchaudio → librosa → pydub)

### Empty Transcripts After Specific Time
**Cause**: Poor audio quality or processing issues
**Solution**: Audio quality validation and visual indicators

### LLM Text Correction Issues
**Problem**: LLM returning nonsensical corrections like:
```
"đây ta bích" → "data lake", "bê ta hoi hou" → "data warehouse"
```
**Cause**: LLM hallucinating examples instead of correcting text
**Solution**: 
- Added validation to detect arrow patterns (→) and excessive quotes
- Comprehensive logging to track before/after corrections
- Length ratio validation to prevent extreme expansions
- Vietnamese character preservation checks

## API Usage & Limits
- **Model**: gemini-2.5-flash-lite
- **Rate Limit**: 15 requests per minute
- **Token Limit**: 250,000 tokens per minute
- **Batch Size**: 8 text segments per request
- **Concurrent Requests**: Maximum 3 parallel

## Export Formats

### Markdown (.md)
- Preserves formatting and structure
- Includes audio info, outline, timeline, transcript
- Best for documentation and sharing

### Text (.txt)
- Clean plain text version
- Removes markdown formatting
- Good for further processing

### JSON (.json)
- Structured data format
- Includes metadata and timestamps
- Perfect for programmatic access

## File Structure
```
vietnamese_audio_learner/
├── main.py                 # Entry point
├── interface/
│   └── gradio_app.py      # Web interface
├── models/
│   ├── speech_recognition.py
│   ├── text_corrector.py
│   ├── summarization.py
│   └── batch_processor.py
├── audio/
│   ├── preprocessor.py
│   └── timestamp_extractor.py
└── test_*.py              # Test files
```

## Dependencies
```
torch>=1.9.0
torchaudio>=0.9.0
transformers>=4.20.0
soundfile>=0.10.3
librosa>=0.9.0
gradio>=3.40.0
numpy>=1.21.0
scipy>=1.7.0
pydub>=0.25.1
google-generativeai>=0.3.0
python-dotenv>=0.19.0
```

## Performance Metrics
- **Speed**: ~24x faster than single-segment processing
- **Accuracy**: 100% LLM correction rate for valid segments
- **Quality**: Advanced audio validation filters poor segments
- **Memory**: GPU-optimized with FP16 precision
- **Reliability**: Multiple fallback mechanisms for robust processing