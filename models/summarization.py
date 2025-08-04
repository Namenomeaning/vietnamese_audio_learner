import os
import re
from typing import Dict, List

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# Constants for summarization
DEFAULT_TARGET_DURATION = 120  # seconds
MIN_SEGMENT_TEXTS = 3
MAX_TITLE_LENGTH = 80
MAX_SUMMARY_LENGTH = 200

class VietnameseContentSummarizer:
    def __init__(self, model_name: str = "gemini-2.0-flash"):
        """
        Initialize Vietnamese content summarizer using Gemini
        
        Args:
            model_name: Gemini model to use for summarization
        """
        self.model_name = model_name
        self.model = None
        self._setup_model()
    
    def _setup_model(self):
        """Setup Gemini model for Vietnamese content summarization"""
        try:
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
            genai.configure(api_key=google_api_key)
            self.model = genai.GenerativeModel(self.model_name)
            
        except Exception as e:
            raise Exception(f"Error setting up Gemini model: {str(e)}")
    
    def create_outline(self, full_transcript: str, audio_duration: float) -> str:
        """
        Create a structured outline from Vietnamese transcript
        
        Args:
            full_transcript: Complete transcript text
            audio_duration: Total audio duration in seconds
            
        Returns:
            Structured outline in Vietnamese
        """
        duration_minutes = int((audio_duration or 0) / 60)
        
        prompt = f"""
Bạn là một chuyên gia phân tích nội dung tiếng Việt. Hãy tạo một outline chi tiết từ bản ghi âm sau đây.

TRANSCRIPT ({duration_minutes} phút):
{full_transcript}

Hãy tạo outline theo cấu trúc sau:

# 📋 TÓM TẮT NỘI DUNG

## 🎯 Chủ đề chính
[Liệt kê 3-5 chủ đề chính được đề cập]

## 💡 Ý tưởng quan trọng
[Liệt kê các ý tưởng, khái niệm quan trọng]

## 📊 Thông tin chi tiết
[Các số liệu, dữ liệu, ví dụ cụ thể]

## 🔑 Điểm nhấn
[Những thông tin quan trọng nhất cần ghi nhớ]

## 📝 Hành động cần thực hiện
[Nếu có các bước, hướng dẫn, hoặc nhiệm vụ được đề cập]

Yêu cầu:
- Viết bằng tiếng Việt tự nhiên
- Tóm tắt ngắn gọn, súc tích
- Giữ lại thông tin quan trọng
- Sử dụng bullet points để dễ đọc
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Lỗi tạo outline: {str(e)}"
    
    def create_detailed_timeline(self, transcriptions: List[Dict]) -> str:
        """
        Create detailed timeline from transcription segments
        
        Args:
            transcriptions: List of transcription segments with timestamps
            
        Returns:
            Detailed timeline in Vietnamese
        """
        if not transcriptions:
            return "Không có dữ liệu để tạo timeline"
        
        # Group transcriptions into meaningful segments
        segments = self._group_into_segments(transcriptions)
        
        timeline_text = "# ⏰ TIMELINE CHI TIẾT\n\n"
        
        for segment in segments:
            start_time = self._format_time(segment['start_time'])
            end_time = self._format_time(segment['end_time'])
            
            # Summarize segment content
            segment_summary = self._summarize_segment(segment['text'])
            
            timeline_text += f"### [{start_time} - {end_time}] {segment_summary['title']}\n"
            timeline_text += f"**Nội dung chính:**\n{segment_summary['content']}\n\n"
        
        return timeline_text
    
    def _group_into_segments(self, transcriptions: List[Dict], target_duration: float = DEFAULT_TARGET_DURATION) -> List[Dict]:
        """Group transcriptions into meaningful segments"""
        segments = []
        current_segment = {
            'start_time': transcriptions[0]['start_time'],
            'texts': [],
            'end_time': transcriptions[0]['end_time']
        }
        
        for trans in transcriptions:
            current_segment['texts'].append(trans['text'])
            current_segment['end_time'] = trans['end_time']
            
            # Check if segment is long enough or at natural break
            segment_duration = current_segment['end_time'] - current_segment['start_time']
            
            if (segment_duration >= target_duration or 
                self._is_natural_break(trans['text']) and 
                len(current_segment['texts']) >= MIN_SEGMENT_TEXTS):
                
                current_segment['text'] = ' '.join(current_segment['texts'])
                segments.append(current_segment)
                
                # Start new segment
                current_segment = {
                    'start_time': trans['end_time'],
                    'texts': [],
                    'end_time': trans['end_time']
                }
        
        # Add final segment if it has content
        if current_segment['texts']:
            current_segment['text'] = ' '.join(current_segment['texts'])
            segments.append(current_segment)
        
        return segments
    
    def _is_natural_break(self, text: str) -> bool:
        """Check if text indicates a natural break point"""
        break_indicators = [
            r'\b(tiếp theo|bây giờ|chúng ta|phần|bài|chương)\b',
            r'\b(kết luận|tóm lại|cuối cùng)\b',
            r'\b(câu hỏi|hỏi đáp|thảo luận)\b'
        ]
        
        for pattern in break_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _summarize_segment(self, text: str) -> Dict[str, str]:
        """Summarize a text segment"""
        if len(text) < 100:
            return {
                'title': 'Đoạn ngắn',
                'content': text
            }
        
        prompt = f"""
Tóm tắt đoạn văn sau thành:
1. Tiêu đề ngắn (tối đa 8 từ)
2. Nội dung chính (2-3 câu)

Đoạn văn:
{text}

Trả về định dạng:
TIÊU ĐỀ: [tiêu đề]
NỘI DUNG: [nội dung chính]
"""
        
        try:
            response = self.model.generate_content(prompt)
            result = response.text
            
            # Parse response
            title_match = re.search(r'TIÊU ĐỀ:\s*(.+)', result)
            content_match = re.search(r'NỘI DUNG:\s*(.+)', result, re.DOTALL)
            
            title = title_match.group(1).strip() if title_match else "Phần không tiêu đề"
            content = content_match.group(1).strip() if content_match else text[:200] + "..."
            
            return {
                'title': title,
                'content': content
            }
            
        except Exception:
            # Fallback: extract first sentence as title
            sentences = re.split(r'[.!?]+', text)
            title = sentences[0][:50] + "..." if len(sentences[0]) > 50 else sentences[0]
            content = text[:200] + "..." if len(text) > 200 else text
            
            return {
                'title': title,
                'content': content
            }
    
    def create_key_insights(self, full_transcript: str) -> str:
        """
        Extract key insights and learning points
        
        Args:
            full_transcript: Complete transcript text
            
        Returns:
            Key insights in Vietnamese
        """
        prompt = f"""
Từ bản ghi âm sau, hãy trích xuất những insights quan trọng nhất:

{full_transcript}

Hãy tạo danh sách insights theo format:

# 🔍 INSIGHTS QUAN TRỌNG

## 💎 Top 5 Điểm Chính
1. [Insight 1 - giải thích ngắn gọn]
2. [Insight 2 - giải thích ngắn gọn]
3. [Insight 3 - giải thích ngắn gọn]
4. [Insight 4 - giải thích ngắn gọn]
5. [Insight 5 - giải thích ngắn gọn]

## 🎯 Ứng Dụng Thực Tế
[Làm thế nào để áp dụng những kiến thức này]

## ❓ Câu Hỏi Để Suy Nghĩ
[3-5 câu hỏi giúp suy nghĩ sâu hơn về chủ đề]

Viết bằng tiếng Việt, ngắn gọn và dễ hiểu.
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Lỗi tạo insights: {str(e)}"
    
    def create_action_items(self, full_transcript: str) -> str:
        """
        Create actionable items from transcript
        
        Args:
            full_transcript: Complete transcript text
            
        Returns:
            Action items in Vietnamese
        """
        prompt = f"""
Từ nội dung ghi âm sau, hãy tạo danh sách hành động cụ thể:

{full_transcript}

Format trả về:

# 📋 HÀNH ĐỘNG CẦN THỰC HIỆN

## ⚡ Ngay Lập Tức
- [ ] [Hành động 1]
- [ ] [Hành động 2]

## 📅 Trong Tuần Này
- [ ] [Hành động 1]
- [ ] [Hành động 2]

## 🎯 Dài Hạn
- [ ] [Hành động 1]
- [ ] [Hành động 2]

## 📚 Tài Liệu Cần Tìm Hiểu
- [Tài liệu/chủ đề 1]
- [Tài liệu/chủ đề 2]

Chỉ tạo action items nếu nội dung có đề cập đến việc cần làm, học tập, hoặc thực hành.
"""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Lỗi tạo action items: {str(e)}"
    
    def _format_time(self, seconds: float) -> str:
        """Format time in MM:SS format"""
        if seconds is None:
            seconds = 0
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"