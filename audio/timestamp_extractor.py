import re
from datetime import timedelta
from typing import Dict, List, Tuple

import numpy as np

# Constants for timestamp extraction
DEFAULT_SILENCE_THRESHOLD = 0.02
DEFAULT_MIN_PAUSE_DURATION = 1.0
MIN_SEGMENT_TEXTS = 3
MAX_TOPIC_HINT_LENGTH = 100
MAX_CHAPTER_TITLE_LENGTH = 80

class TimestampExtractor:
    def __init__(self):
        """Initialize timestamp extraction and formatting utilities"""
        self.silence_threshold = DEFAULT_SILENCE_THRESHOLD
        self.min_pause_duration = DEFAULT_MIN_PAUSE_DURATION
    
    def format_timestamp(self, seconds: float) -> str:
        """
        Convert seconds to timestamp format (MM:SS or HH:MM:SS)
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted timestamp string
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"
    
    def format_duration(self, seconds: float) -> str:
        """Format duration in a readable way"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"
    
    def create_clickable_timestamp(self, start_time: float, end_time: float) -> str:
        """
        Create a clickable timestamp range
        
        Args:
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Formatted timestamp range
        """
        start_formatted = self.format_timestamp(start_time)
        end_formatted = self.format_timestamp(end_time)
        return f"[{start_formatted} - {end_formatted}]"
    
    def detect_topic_boundaries(self, transcriptions: List[Dict]) -> List[Dict]:
        """
        Detect natural topic boundaries based on pauses and content
        
        Args:
            transcriptions: List of transcription segments
            
        Returns:
            List of topic segments with boundaries
        """
        if not transcriptions:
            return []
        
        topic_segments = []
        current_segment = {
            'start_time': transcriptions[0]['start_time'],
            'texts': [],
            'chunk_ids': []
        }
        
        for i, trans in enumerate(transcriptions):
            current_segment['texts'].append(trans['text'])
            current_segment['chunk_ids'].append(trans['chunk_id'])
            
            # Check for topic boundary conditions
            is_boundary = False
            
            # Long pause detection
            if i < len(transcriptions) - 1:
                next_trans = transcriptions[i + 1]
                pause_duration = next_trans['start_time'] - trans['end_time']
                
                if pause_duration > self.min_pause_duration:
                    is_boundary = True
            
            # Text-based boundary detection (questions, conclusions, etc.)
            text = trans['text'].strip()
            if text:
                # Vietnamese question words and conclusion markers
                boundary_markers = [
                    r'\b(câu hỏi|hỏi|thắc mắc)\b',  # Question words
                    r'\b(kết luận|tóm lại|cuối cùng|như vậy)\b',  # Conclusion words
                    r'\b(chúng ta|bây giờ|tiếp theo|phần|bài)\b',  # Topic transition words
                    r'[.!?]\s*$'  # Sentence endings
                ]
                
                for pattern in boundary_markers:
                    if re.search(pattern, text, re.IGNORECASE):
                        # Only consider boundary if segment has enough content
                        if len(current_segment['texts']) >= MIN_SEGMENT_TEXTS:
                            is_boundary = True
                        break
            
            # End segment or last transcription
            if is_boundary or i == len(transcriptions) - 1:
                current_segment['end_time'] = trans['end_time']
                current_segment['full_text'] = ' '.join(current_segment['texts'])
                current_segment['duration'] = current_segment['end_time'] - current_segment['start_time']
                
                topic_segments.append(current_segment)
                
                # Start new segment if not the last transcription
                if i < len(transcriptions) - 1:
                    current_segment = {
                        'start_time': transcriptions[i + 1]['start_time'],
                        'texts': [],
                        'chunk_ids': []
                    }
        
        return topic_segments
    
    def create_navigation_timestamps(self, topic_segments: List[Dict]) -> List[Dict]:
        """
        Create navigation-friendly timestamps for the outline
        
        Args:
            topic_segments: List of topic segments
            
        Returns:
            List of navigation timestamps
        """
        navigation_points = []
        
        for i, segment in enumerate(topic_segments):
            # Extract key phrases for navigation
            text = segment['full_text']
            
            # Try to extract topic from first sentence
            sentences = re.split(r'[.!?]+', text)
            first_sentence = sentences[0] if sentences else text[:MAX_TOPIC_HINT_LENGTH]
            topic_hint = first_sentence[:MAX_TOPIC_HINT_LENGTH] + "..." if len(first_sentence) > MAX_TOPIC_HINT_LENGTH else first_sentence
            
            # Create navigation point
            nav_point = {
                'id': i + 1,
                'timestamp': self.create_clickable_timestamp(
                    segment['start_time'], 
                    segment['end_time']
                ),
                'start_time': segment['start_time'],
                'end_time': segment['end_time'],
                'duration': segment['duration'],
                'topic_hint': topic_hint.strip(),
                'full_text': text,
                'jump_time': segment['start_time']  # Time to jump to when clicked
            }
            
            navigation_points.append(nav_point)
        
        return navigation_points
    
    def extract_key_moments(self, transcriptions: List[Dict]) -> List[Dict]:
        """
        Extract key moments based on content analysis
        
        Args:
            transcriptions: List of transcription segments
            
        Returns:
            List of key moments with timestamps
        """
        key_moments = []
        
        # Vietnamese keywords that often indicate important content
        important_keywords = [
            r'\b(quan trọng|chính|cốt lõi|trọng tâm)\b',  # Important/main/core
            r'\b(kết quả|thành quả|hiệu quả)\b',  # Results/outcomes
            r'\b(giải pháp|phương án|cách thức)\b',  # Solutions/methods
            r'\b(vấn đề|thách thức|khó khăn)\b',  # Problems/challenges
            r'\b(ví dụ|thí dụ|minh họa)\b',  # Examples
            r'\b(lưu ý|chú ý|nhớ rằng)\b',  # Note/remember
            r'\b(số liệu|dữ liệu|thống kê)\b',  # Data/statistics
            r'\b(xu hướng|triển望|tương lai)\b'  # Trends/future
        ]
        
        for trans in transcriptions:
            text = trans['text']
            importance_score = 0
            matched_keywords = []
            
            # Check for important keywords
            for pattern in important_keywords:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    importance_score += len(matches)
                    matched_keywords.extend(matches)
            
            # Check for questions (often important)
            if re.search(r'[?？]', text):
                importance_score += 2
                matched_keywords.append('câu hỏi')
            
            # Check for numbers/statistics
            if re.search(r'\d+[%％]|\d+\s*(triệu|tỷ|nghìn)', text):
                importance_score += 1
                matched_keywords.append('số liệu')
            
            # If significant importance, mark as key moment
            if importance_score >= 2:
                key_moments.append({
                    'timestamp': self.create_clickable_timestamp(
                        trans['start_time'], 
                        trans['end_time']
                    ),
                    'start_time': trans['start_time'],
                    'text': text,
                    'importance_score': importance_score,
                    'keywords': matched_keywords,
                    'type': 'key_point'
                })
        
        return sorted(key_moments, key=lambda x: x['start_time'])
    
    def create_chapter_structure(self, topic_segments: List[Dict]) -> Dict:
        """
        Create a chapter-like structure from topic segments
        
        Args:
            topic_segments: List of topic segments
            
        Returns:
            Chapter structure with timestamps
        """
        chapters = {
            'total_duration': 0,
            'chapter_count': len(topic_segments),
            'chapters': []
        }
        
        for i, segment in enumerate(topic_segments):
            # Generate chapter title from content
            text = segment['full_text']
            
            # Try to extract meaningful title
            sentences = re.split(r'[.!?]+', text)
            chapter_title = f"Phần {i + 1}"
            
            # Look for topic indicators in first few sentences
            for sentence in sentences[:3]:
                if len(sentence.strip()) > 10 and len(sentence.strip()) < 80:
                    # Check if sentence looks like a topic/title
                    if any(word in sentence.lower() for word in ['về', 'là', 'như', 'gồm', 'bao gồm']):
                        chapter_title = sentence.strip()
                        break
            
            chapter = {
                'id': i + 1,
                'title': chapter_title,
                'timestamp': self.create_clickable_timestamp(
                    segment['start_time'], 
                    segment['end_time']
                ),
                'start_time': segment['start_time'],
                'end_time': segment['end_time'],
                'duration': self.format_duration(segment['duration']),
                'summary': text[:200] + "..." if len(text) > 200 else text
            }
            
            chapters['chapters'].append(chapter)
        
        if topic_segments:
            chapters['total_duration'] = max(seg['end_time'] for seg in topic_segments)
        
        return chapters