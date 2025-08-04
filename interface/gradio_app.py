import json
import os
import sys
import tempfile
from datetime import datetime
from typing import Tuple

import gradio as gr

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio.preprocessor import AudioPreprocessor
from models.speech_recognition import VietnameseSpeechRecognizer
from audio.timestamp_extractor import TimestampExtractor
from models.summarization import VietnameseContentSummarizer

# Configuration constants
MAX_FILE_SIZE_MB = 500
BATCH_SIZE = 8
USE_GPU = True
USE_FP16 = True
USE_LLM_CORRECTION = True

# UI Configuration
SUPPORTED_FILE_TYPES = [".wav", ".mp3", ".flac", ".m4a", ".ogg"]
DEFAULT_SERVER_PORT = 7866
MAX_CONTAINER_WIDTH = "1200px"

class VietnameseAudioLearner:
    def __init__(self):
        """Initialize all components of the Vietnamese Audio Learning Tool"""
        print("🔧 Initializing AudioPreprocessor...")
        self.preprocessor = AudioPreprocessor(use_gpu=USE_GPU)
        print("✅ AudioPreprocessor initialized")
        
        self.speech_recognizer = None
        
        print("🔧 Initializing TimestampExtractor...")
        self.timestamp_extractor = TimestampExtractor()
        print("✅ TimestampExtractor initialized")
        
        self.summarizer = None
        
        # Initialize components that don't require large downloads immediately
        print("🔧 Initializing Summarizer...")
        self._init_summarizer()
        print("✅ VietnameseAudioLearner initialized")
    
    def _init_speech_recognizer(self):
        """Initialize optimized speech recognizer with GPU and LLM correction (lazy loading)"""
        if self.speech_recognizer is None:
            try:
                self.speech_recognizer = VietnameseSpeechRecognizer(
                    use_fp16=USE_FP16,
                    batch_size=BATCH_SIZE,
                    use_llm_correction=USE_LLM_CORRECTION
                )
                return True, "✅ Mô hình nhận dạng giọng nói GPU đã sẵn sàng (với LLM correction)"
            except Exception as e:
                return False, f"❌ Lỗi tải mô hình: {str(e)}"
        return True, "✅ Mô hình đã được tải"
    
    def _init_summarizer(self):
        """Initialize summarizer"""
        try:
            self.summarizer = VietnameseContentSummarizer()
            return True
        except Exception as e:
            print(f"Warning: Could not initialize summarizer: {e}")
            return False
    
    def process_audio_file(self, audio_file_path, progress=gr.Progress()) -> Tuple[str, str, str, str, str]:
        """
        Complete pipeline to process audio file
        
        Args:
            audio_file_path: Path to uploaded audio file
            progress: Gradio progress tracker
            
        Returns:
            Tuple of (outline, timeline, transcript, audio_info, status)
        """
        if not audio_file_path:
            return "", "", "", "", "❌ Vui lòng tải lên file âm thanh"
        
        try:
            # Initialize and validate
            progress(0.1, desc="Đang khởi tạo mô hình...")
            validation_result = self._validate_and_init(audio_file_path)
            if validation_result[0] != "success":
                return "", "", "", validation_result[2], validation_result[1]
            
            audio_info, info_text = validation_result[1], validation_result[2]
            
            # Process audio
            progress(0.3, desc="Đang xử lý âm thanh...")
            audio_chunks = self._preprocess_audio(audio_file_path, info_text)
            if isinstance(audio_chunks, str):  # Error message
                return "", "", "", info_text, audio_chunks
            
            # Transcribe
            progress(0.4, desc=f"Đang chuyển đổi giọng nói thành text ({len(audio_chunks)} đoạn)...")
            transcriptions = self._transcribe_audio(audio_file_path, audio_chunks, info_text)
            if isinstance(transcriptions, str):  # Error message
                return "", "", "", info_text, transcriptions
            
            # Generate outputs
            progress(0.6, desc="Đang sử dụng Gemini 2.5 Flash-Lite để sửa lỗi phiên âm (batch processing)...")
            transcript_data = self._create_transcript_outputs(transcriptions)
            
            progress(0.8, desc="Đang tạo outline và phân tích...")
            outline, timeline = self._create_summary_outputs(transcriptions, transcript_data['full_transcript'])
            
            progress(1.0, desc="Hoàn thành!")
            
            status_msg = self._create_status_message(transcriptions, audio_file_path)
            
            return (
                outline,
                timeline,
                transcript_data['formatted_transcript'],
                info_text,
                status_msg
            )
            
        except Exception as e:
            error_msg = f"❌ Lỗi xử lý: {str(e)}"
            return "", "", "", "", error_msg
    
    def _validate_and_init(self, audio_file_path: str) -> Tuple[str, any, str]:
        """Validate file and initialize components"""
        # Initialize speech recognizer
        success, message = self._init_speech_recognizer()
        if not success:
            return "error", message, ""
        
        # Get and validate audio info
        audio_info = self.preprocessor.get_audio_info(audio_file_path)
        info_text = self._format_audio_info(audio_info)
        
        if 'error' in audio_info:
            return "error", f"❌ Lỗi đọc file: {audio_info['error']}", info_text
        
        if audio_info.get('file_size', 0) > MAX_FILE_SIZE_MB * 1024 * 1024:
            return "error", f"❌ File quá lớn (>{MAX_FILE_SIZE_MB}MB)", info_text
        
        return "success", audio_info, info_text
    
    def _preprocess_audio(self, audio_file_path: str, info_text: str):
        """Preprocess audio file"""
        audio_chunks = self.preprocessor.preprocess_audio(audio_file_path)
        if not audio_chunks:
            return "❌ Không thể xử lý file âm thanh"
        return audio_chunks
    
    def _transcribe_audio(self, audio_file_path: str, audio_chunks, info_text: str):
        """Transcribe audio chunks"""
        context = self._extract_context_from_filename(audio_file_path)
        
        transcriptions = self.speech_recognizer.transcribe_with_corrections(
            audio_chunks, 
            context=context,
            domain=""  # Auto-detect domain from content
        )
        
        if not transcriptions:
            return "❌ Không nhận dạng được giọng nói"
        
        return transcriptions
    
    def _create_transcript_outputs(self, transcriptions: list) -> dict:
        """Create transcript outputs"""
        full_transcript = self.speech_recognizer.get_full_transcript(transcriptions)
        formatted_transcript = self.speech_recognizer.format_transcript_with_timestamps(transcriptions)
        
        return {
            'full_transcript': full_transcript,
            'formatted_transcript': formatted_transcript
        }
    
    def _create_summary_outputs(self, transcriptions: list, full_transcript: str) -> Tuple[str, str]:
        """Create outline and timeline outputs"""
        if self.summarizer:
            try:
                total_duration = max(t['end_time'] for t in transcriptions) if transcriptions else 0
                outline = self.summarizer.create_outline(full_transcript, total_duration)
                timeline = self.summarizer.create_detailed_timeline(transcriptions)
                return outline, timeline
            except Exception as e:
                return f"Lỗi tạo outline: {str(e)}", "Lỗi tạo timeline"
        else:
            return ("Chưa thể tạo outline (cần cấu hình GOOGLE_API_KEY)", 
                   "Chưa thể tạo timeline")
    
    def _create_status_message(self, transcriptions: list, audio_file_path: str) -> str:
        """Create final status message"""
        corrected_count = sum(1 for t in transcriptions if t.get('llm_corrected', False))
        status_msg = f"✅ Xử lý thành công! Đã tạo {len(transcriptions)} đoạn transcript"
        
        if corrected_count > 0:
            status_msg += f" (LLM đã sửa {corrected_count} đoạn)"
        
        context = self._extract_context_from_filename(audio_file_path)
        if context and context != "Vietnamese audio content":
            status_msg += f" | Ngữ cảnh: {context}"
        
        return status_msg
    
    def export_results(self, export_format: str, outline: str, timeline: str, 
                      transcript: str, audio_info: str) -> Tuple[str, str]:
        """
        Export results to different formats
        
        Args:
            export_format: Format to export ('Markdown', 'Text', 'JSON')
            outline: Outline content
            timeline: Timeline content  
            transcript: Transcript content
            audio_info: Audio info content
            
        Returns:
            Tuple of (file_path, status_message)
        """
        try:
            import tempfile
            import json
            from datetime import datetime
            
            # Check if we have content to export
            if not any([outline.strip(), timeline.strip(), transcript.strip()]):
                return None, "❌ Không có nội dung để xuất. Vui lòng xử lý file âm thanh trước."
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if export_format == "Markdown":
                filename = f"vietnamese_audio_analysis_{timestamp}.md"
                content = self._create_markdown_export(outline, timeline, transcript, audio_info)
                
            elif export_format == "Text":
                filename = f"vietnamese_audio_analysis_{timestamp}.txt"
                content = self._create_text_export(outline, timeline, transcript, audio_info)
                
            elif export_format == "JSON":
                filename = f"vietnamese_audio_analysis_{timestamp}.json"
                content = self._create_json_export(outline, timeline, transcript, audio_info)
                
            else:
                return None, f"❌ Định dạng không được hỗ trợ: {export_format}"
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', 
                                                  suffix=f".{export_format.lower()}", 
                                                  delete=False)
            
            temp_file.write(content)
            temp_file.close()
            
            return temp_file.name, f"✅ Đã xuất thành công dưới định dạng {export_format}"
            
        except Exception as e:
            return None, f"❌ Lỗi xuất file: {str(e)}"
    
    def _create_markdown_export(self, outline: str, timeline: str, transcript: str, audio_info: str) -> str:
        """Create markdown export"""
        return f"""# Vietnamese Audio Analysis Report

## 📁 Thông tin File
{audio_info}

---

{outline}

---

{timeline}

---

## 📝 Transcript Đầy Đủ
{transcript}

---

*Được tạo bởi Vietnamese Audio Learning Tool - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    def _create_text_export(self, outline: str, timeline: str, transcript: str, audio_info: str) -> str:
        """Create plain text export"""
        # Remove markdown formatting
        import re
        
        def clean_markdown(text):
            # Remove headers
            text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
            # Remove bold/italic
            text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
            text = re.sub(r'\*([^*]+)\*', r'\1', text)
            # Remove links
            text = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', text)
            # Remove emoji bullets
            text = re.sub(r'^[\s]*[-•*]\s*[🎯💡📊🔑📝⏰📋]\s*', '- ', text, flags=re.MULTILINE)
            return text.strip()
        
        content = f"""VIETNAMESE AUDIO ANALYSIS REPORT
=====================================

THÔNG TIN FILE:
{clean_markdown(audio_info)}

-------------------------------------

{clean_markdown(outline)}

-------------------------------------

{clean_markdown(timeline)}

-------------------------------------

TRANSCRIPT ĐẦY ĐỦ:
{clean_markdown(transcript)}

-------------------------------------

Được tạo bởi Vietnamese Audio Learning Tool - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        return content
    
    def _create_json_export(self, outline: str, timeline: str, transcript: str, audio_info: str) -> str:
        """Create JSON export"""
        from datetime import datetime
        import json
        
        data = {
            "metadata": {
                "export_time": datetime.now().isoformat(),
                "tool": "Vietnamese Audio Learning Tool",
                "version": "2.0"
            },
            "audio_info": audio_info,
            "outline": outline,
            "timeline": timeline,
            "transcript": transcript,
            "raw_data": {
                "outline_text": outline,
                "timeline_text": timeline,
                "transcript_text": transcript
            }
        }
        
        return json.dumps(data, ensure_ascii=False, indent=2)
    
    def _format_audio_info(self, audio_info):
        """Format audio information for display"""
        if 'error' in audio_info:
            return f"❌ Lỗi: {audio_info['error']}"
        
        duration = audio_info.get('duration', 0)
        file_size = audio_info.get('file_size', 0)
        
        # Ensure duration is a valid number
        if duration is None or not isinstance(duration, (int, float)):
            duration = 0
        
        # Format duration
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = int(duration % 60)
        
        if hours > 0:
            duration_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            duration_str = f"{minutes:02d}:{seconds:02d}"
        
        # Format file size
        if file_size > 1024 * 1024:
            size_str = f"{file_size / (1024 * 1024):.1f} MB"
        elif file_size > 1024:
            size_str = f"{file_size / 1024:.1f} KB"
        else:
            size_str = f"{file_size} bytes"
        
        info_text = f"""
📁 **Thông tin file:**
- ⏱️ Thời lượng: {duration_str}
- 📊 Kích thước: {size_str}
- 🎵 Định dạng: {audio_info.get('format', 'Unknown')}
"""
        
        if 'sample_rate' in audio_info:
            info_text += f"- 🔊 Sample rate: {audio_info['sample_rate']} Hz\n"
        if 'channels' in audio_info:
            info_text += f"- 📻 Channels: {audio_info['channels']}\n"
        
        return info_text
    
    def _extract_context_from_filename(self, file_path):
        """Extract context hints from filename"""
        if not file_path:
            return ""
        
        filename = os.path.basename(file_path).lower()
        
        # Common context keywords
        context_hints = {
            'lakehouse': 'data architecture tutorial',
            'data': 'data technology discussion',
            'meeting': 'business meeting recording',
            'lecture': 'educational lecture',
            'interview': 'interview recording',
            'presentation': 'business presentation',
            'webinar': 'educational webinar',
            'conference': 'conference presentation',
            'tutorial': 'tutorial video',
            'course': 'online course content'
        }
        
        for keyword, context in context_hints.items():
            if keyword in filename:
                return context
        
        return "Vietnamese audio content"

def create_interface():
    """Create the Gradio interface"""
    
    # Initialize the main processor
    processor = VietnameseAudioLearner()
    
    # Custom CSS for better styling with dark theme support
    css = f"""
    .gradio-container {{
        max-width: {MAX_CONTAINER_WIDTH};
        margin: auto;
    }}
    .output-markdown {{
        max-height: 800px;
        overflow-y: auto;
        font-family: 'SF Mono', 'Monaco', 'Inconsolata', 'Roboto Mono', monospace;
        font-size: 14px;
        line-height: 1.6;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid var(--border-color-primary);
        background: var(--background-fill-secondary);
        color: var(--body-text-color);
    }}
    .transcript-content {{
        white-space: pre-wrap;
        word-wrap: break-word;
        max-height: none;
    }}
    .file-info {{
        background: var(--background-fill-secondary);
        color: var(--body-text-color);
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
        border: 1px solid var(--border-color-primary);
    }}
    .export-section {{
        background: var(--background-fill-secondary);
        color: var(--body-text-color);
        padding: 15px;
        border-radius: 8px;
        border: 1px solid var(--border-color-primary);
        margin-top: 10px;
    }}
    /* Fix for dark theme elements */
    .dark .output-markdown,
    .dark .file-info,
    .dark .export-section {{
        background: var(--neutral-800);
        color: var(--neutral-50);
        border-color: var(--neutral-700);
    }}
    /* Override any white backgrounds in dark mode */
    .dark * {{
        color: inherit !important;
    }}
    """
    
    with gr.Blocks(
        title="Vietnamese Audio Learning Tool",
        theme=gr.themes.Default(primary_hue="blue", secondary_hue="gray"),
        css=css,
        head="""
        <style>
        /* Additional dark theme fixes */
        :root {
            color-scheme: light dark;
        }
        </style>
        """
    ) as app:
        
        # Header
        gr.Markdown("""
        # 🎓 Vietnamese Audio Learning Tool
        
        Công cụ AI phân tích âm thanh tiếng Việt với GPU acceleration và LLM text correction
        
        **✨ Tính năng mới:**
        - 🚀 **GPU Acceleration**: Xử lý nhanh hơn 3-5x với batch processing
        - ⚡ **Gemini 2.5 Flash-Lite**: Batch processing tối ưu với rate limiting thông minh
        - 🤖 **LLM Text Correction**: Tự động sửa lỗi phiên âm tiếng Anh (lakehouse, data lake, BI, v.v.)
        - 🎯 **Context-Aware**: Nhận dạng ngữ cảnh để sửa lỗi chính xác hơn
        
        **Hỗ trợ:** WAV, MP3, FLAC, M4A, OGG (tối đa 500MB)
        """)
        
        # Main interface
        with gr.Row():
            with gr.Column(scale=1):
                # File upload
                audio_input = gr.File(
                    label="📁 Tải lên file âm thanh",
                    file_types=SUPPORTED_FILE_TYPES,
                    type="filepath"
                )
                
                # Process button
                process_btn = gr.Button(
                    "🚀 Phân tích âm thanh",
                    variant="primary",
                    size="lg"
                )
                
                # Audio info display
                audio_info = gr.Markdown(
                    label="ℹ️ Thông tin file",
                    value="Chưa có file nào được tải lên"
                )
                
                # Status display
                status_display = gr.Markdown(
                    label="📊 Trạng thái",
                    value="Sẵn sàng xử lý"
                )
        
            with gr.Column(scale=2):
                # Output tabs
                with gr.Tabs():
                    
                    with gr.Tab("📋 Outline"):
                        outline_output = gr.Markdown(
                            label="Outline nội dung",
                            value="Outline sẽ hiển thị ở đây sau khi xử lý",
                            elem_classes=["output-markdown"]
                        )
                    
                    with gr.Tab("⏰ Timeline"):
                        timeline_output = gr.Markdown(
                            label="Timeline chi tiết",
                            value="Timeline sẽ hiển thị ở đây sau khi xử lý",
                            elem_classes=["output-markdown"]
                        )
                    
                    with gr.Tab("📝 Transcript"):
                        transcript_output = gr.Markdown(
                            label="Bản ghi âm đầy đủ",
                            value="Transcript sẽ hiển thị ở đây sau khi xử lý",
                            elem_classes=["output-markdown", "transcript-content"]
                        )
        
        # Export section
        with gr.Row():
            with gr.Column():
                with gr.Group(elem_classes=["export-section"]):
                    gr.Markdown("### 💾 Xuất kết quả")
                    
                    export_format = gr.Radio(
                        choices=["Markdown", "Text", "JSON"],
                        value="Markdown",
                        label="Định dạng xuất",
                        info="Chọn định dạng file để tải xuống"
                    )
                    
                    with gr.Row():
                        export_btn = gr.Button("📥 Tải xuống", variant="secondary", scale=2)
                        export_file = gr.File(
                            label="File đã xuất",
                            visible=False,
                            scale=1
                        )
        
        # Event handlers
        def on_file_upload(file_path):
            if file_path:
                info = processor.preprocessor.get_audio_info(file_path)
                formatted_info = processor._format_audio_info(info)
                return formatted_info, "📁 File đã được tải lên"
            return "Chưa có file nào được tải lên", "Sẵn sàng xử lý"
        
        # File upload handler
        audio_input.change(
            fn=on_file_upload,
            inputs=[audio_input],
            outputs=[audio_info, status_display]
        )
        
        # Process button handler
        process_btn.click(
            fn=processor.process_audio_file,
            inputs=[audio_input],
            outputs=[
                outline_output,
                timeline_output,
                transcript_output,
                audio_info,
                status_display
            ]
        )
        
        # Export button handler
        def handle_export(export_format, outline, timeline, transcript, audio_info):
            file_path, status = processor.export_results(export_format, outline, timeline, transcript, audio_info)
            if file_path:
                # Make the file component visible and provide the file
                return gr.File(value=file_path, visible=True, label=f"📥 File {export_format} đã sẵn sàng"), status
            else:
                # Hide the file component if export failed
                return gr.File(visible=False), status
        
        export_btn.click(
            fn=handle_export,
            inputs=[export_format, outline_output, timeline_output, transcript_output, audio_info],
            outputs=[export_file, status_display]
        )
        
        # Footer
        gr.Markdown("""
        ---
        ### 📝 Hướng dẫn sử dụng:
        1. **Tải file:** Chọn file âm thanh tiếng Việt (WAV, MP3, FLAC, v.v.)
        2. **Phân tích:** Nhấn "Phân tích âm thanh" và đợi xử lý
        3. **Xem kết quả:** Kiểm tra các tab Outline, Timeline, và Transcript
        4. **Sử dụng timestamps:** Click vào timestamp để biết vị trí trong audio
        
        **💡 Mẹo:** File chất lượng tốt (ít tiếng ồn, giọng nói rõ ràng) sẽ cho kết quả chính xác hơn.
        
        **⚙️ Yêu cầu:** Cần có GOOGLE_API_KEY trong file .env để sử dụng tính năng tóm tắt.
        """)
    
    return app

if __name__ == "__main__":
    app = create_interface()
    app.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=DEFAULT_SERVER_PORT
    )