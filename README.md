# 🎓 Vietnamese Audio Learning Tool

AI-powered tool for analyzing Vietnamese audio files with automatic transcription, text correction, and content summarization. Uses GPU acceleration and LLM-based text correction for optimal performance.

## ✨ Features

- **🚀 GPU Acceleration**: Fast processing with CUDA support and batch processing
- **⚡ Gemini 2.5 Flash-Lite**: Optimized batch processing with rate limiting (15 requests/min, 250k tokens/min)
- **🤖 LLM Text Correction**: AI-powered correction of Vietnamese-English mixed content with anti-hallucination safeguards
- **🎯 Vietnamese Speech Recognition**: Uses `wav2vec2-base-vietnamese-250h` model with FP16 precision
- **📋 Smart Content Analysis**: AI-powered outline generation and timeline creation
- **📝 Multiple Export Formats**: Markdown, Text, and JSON export options
- **🎵 Multi-format Support**: WAV, MP3, FLAC, M4A, OGG (up to 500MB)
- **📱 Modern Web Interface**: Clean Gradio interface with real-time progress tracking

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd vietnamese_audio_learner

# Install dependencies
pip install -r requirements.txt
```

### 2. Setup API Key

```bash
# Copy environment template
cp .env.example .env

# Edit .env file and add your Google API key
nano .env
```

Get your Google API key from: https://aistudio.google.com/app/apikey

### 3. Run the Application

```bash
source .venv/bin/activate && uv run main.py
```

The application will start and provide a URL (usually http://localhost:7866)

## 📁 Supported File Formats

### Audio Formats
- **WAV** (.wav) - Recommended for best quality
- **MP3** (.mp3) - Most common format  
- **FLAC** (.flac) - Lossless compression
- **M4A** (.m4a) - Apple audio format
- **OGG** (.ogg) - Open source format


### File Requirements
- **Maximum Size**: 500MB per file
- **Language**: Vietnamese speech content
- **Quality**: Clear speech with minimal background noise
- **Duration**: No strict limit (automatically chunked)

## 🎯 How to Use

1. **Upload Audio**: Drag & drop or select your Vietnamese audio file
2. **Process**: Click "Phân tích âm thanh" (Analyze Audio) 
3. **Review Results**: Check the three tabs:
   - **📋 Outline**: Structured content summary
   - **⏰ Timeline**: Detailed timeline with timestamps
   - **📝 Transcript**: Full transcription with timestamps
4. **Navigate**: Click any timestamp to know the position in audio
5. **Export**: Download results in various formats

## 📊 Output Example

### Outline
```markdown
# 📋 TÓM TẮT NỘI DUNG

## 🎯 Chủ đề chính
1. Giới thiệu về AI và Machine Learning
2. Các loại thuật toán học máy
3. Ứng dụng AI trong thực tế

## 💡 Ý tưởng quan trọng
- AI đang thay đổi nhiều ngành công nghiệp
- Machine Learning có 3 loại chính
- Cần cân nhắc các vấn đề đạo đức
```

### Timeline
```markdown
# ⏰ TIMELINE CHI TIẾT

### [00:00 - 02:30] Mở đầu và giới thiệu
**Nội dung chính:** Giáo viên mở đầu bài học về AI...

### [02:30 - 08:15] Khái niệm cơ bản về AI  
**Nội dung chính:** Định nghĩa trí tuệ nhân tạo...
```

## 🛠️ Technical Architecture

### Core Components
1. **Audio Preprocessor** (`audio/preprocessor.py`)
   - Handles various audio formats (WAV, MP3, FLAC, M4A, OGG)
   - GPU-accelerated loading with CPU fallback
   - Multiple fallback strategies (torchaudio → librosa → pydub)

2. **Speech Recognition** (`models/speech_recognition.py`)
   - Vietnamese wav2vec2 model with GPU optimization
   - Batch processing for efficiency (batch size: 8)
   - FP16 precision for faster inference
   - CUDA graph optimization with model warmup

3. **Text Correction** (`models/text_corrector.py`)
   - Gemini 2.5 Flash-Lite for batch text correction
   - Anti-hallucination safeguards and validation
   - Rate limiting (15 requests/min, 250k tokens/min)
   - LLM-driven processing with improved prompts

4. **Content Summarization** (`models/summarization.py`)
   - AI-powered outline and timeline generation
   - Vietnamese-optimized prompts
   - Structured content analysis

5. **Batch Processor** (`models/batch_processor.py`)
   - Async processing with concurrency limits
   - Smart rate limiting and token management
   - Error handling and fallback mechanisms

6. **Web Interface** (`interface/gradio_app.py`)
   - Modern Gradio interface with custom styling
   - Real-time progress tracking
   - Export functionality with multiple formats

### Model Information
- **Speech Model**: `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
- **LLM Model**: `gemini-2.5-flash-lite`
- **Performance**: 6.15% Word Error Rate on VIVOS dataset
- **Training**: 13k hours YouTube audio + 250h labeled data
- **Requirements**: 16kHz audio sampling

## 🔧 Troubleshooting

### Common Issues

**1. CUDA Graph Warnings**
```
skipping cudagraphs due to cpu device
```
**Solution**: Model warmup implemented to stabilize CUDA graphs

**2. MP3 Metadata Errors**
```
[src/libmpg123/id3.c:process_comment():587] error
```
**Solution**: Multiple fallback strategies (torchaudio → librosa → pydub)

**3. LLM Text Correction Issues**
**Problem**: Repetitive corrections like `data lakehouse data lakehouse`
**Cause**: LLM hallucination patterns
**Solution**: 
- Anti-hallucination prompts with negative examples
- Validation to detect repetitive patterns
- Automatic fallback to original text when corrections are invalid

**4. API Key Issues**
- Ensure `.env` file is in the root directory
- Check API key is valid and has sufficient quota
- Restart the application after updating `.env`

**5. Memory Issues**
- Use smaller audio files (<100MB)
- Close other applications to free memory
- GPU acceleration helps with performance

### Performance Tips

- **Best Audio Quality**: Clear speech, minimal background noise
- **Optimal Duration**: 10-60 minutes per file
- **File Format**: WAV format for best quality
- **GPU Acceleration**: Install CUDA for faster processing

## 📝 Development

### Project Structure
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
├── requirements.txt        # Dependencies
├── CLAUDE.md              # Project instructions
└── README.md              # Documentation
```

### Key Configuration

```bash
# Configuration in interface/gradio_app.py
MAX_FILE_SIZE_MB = 500
BATCH_SIZE = 8
USE_GPU = True
USE_FP16 = True
USE_LLM_CORRECTION = True
DEFAULT_SERVER_PORT = 7866
```

### API Usage & Limits
- **Model**: `gemini-2.5-flash-lite`
- **Rate Limit**: 15 requests per minute
- **Token Limit**: 250,000 tokens per minute
- **Batch Size**: 8 text segments per request
- **Concurrent Requests**: Maximum 3 parallel

### Quality Indicators
- ✨ **LLM Corrected**: Segment was improved by AI
- **[Empty segment]**: No speech detected (shown in transcript)

## 📊 System Requirements

### Minimum Requirements
- **RAM**: 4GB (8GB recommended)
- **Storage**: 5GB free space
- **Python**: 3.8 or higher
- **Internet**: For model downloads and API calls

### Recommended Setup
- **RAM**: 16GB or more
- **GPU**: NVIDIA GPU with CUDA support
- **Storage**: SSD with 10GB+ free space
- **CPU**: Multi-core processor

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Make changes and test thoroughly
4. Submit pull request with clear description

## 📄 License

This project is open source. Please respect the licenses of:
- Hugging Face transformers library
- wav2vec2 Vietnamese model
- Google Gemini API terms
- All other dependencies

## 🙏 Acknowledgments

- **Vietnamese wav2vec2 Model**: `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
- **Hugging Face**: Transformers library and model hosting
- **Google**: Gemini API for summarization
- **Gradio**: Web interface framework

---

## 📞 Support

For issues and questions:
1. Check this README and troubleshooting section
2. Review error messages carefully
3. Ensure all requirements are met
4. Check API key configuration

**Happy Learning with AI! 🎓🇻🇳**