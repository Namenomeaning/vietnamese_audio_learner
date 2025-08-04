import logging
import os
import re
from typing import Dict, List, Optional

import google.generativeai as genai
from dotenv import load_dotenv

from .batch_processor import BatchTextProcessor

load_dotenv()

# Simplified - let LLM handle all corrections

RESPONSE_CLEANUP_PREFIXES = [
    "văn bản đã sửa:",
    "kết quả:",
    "đáp án:",
    "corrected text:",
    "result:",
]

class LLMTextCorrector:
    def __init__(self, model_name: str = "gemini-2.5-flash-lite"):
        """
        Initialize LLM-based text corrector for Vietnamese-English mixed content
        
        Args:
            model_name: Gemini model to use for corrections
        """
        self.model_name = model_name
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        # Initialize batch processor for optimized performance
        self.batch_processor = BatchTextProcessor(model_name)
        
        self._setup_model()
    
    def _setup_model(self):
        """Setup Gemini model for text correction"""
        try:
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
            genai.configure(api_key=google_api_key)
            self.model = genai.GenerativeModel(self.model_name)
            
        except Exception as e:
            raise Exception(f"Error setting up Gemini model for text correction: {str(e)}")
    
    def correct_mixed_language_text(self, text: str, context: str = "", domain: str = "") -> str:
        """
        Correct Vietnamese text with phonetically transcribed English words
        
        Args:
            text: Original text with mixed language issues
            context: Additional context about the content
            domain: Domain/topic (e.g., "technology", "business", "medical")
            
        Returns:
            Corrected text with proper English terms
        """
        try:
            # Log original text for debugging
            self.logger.debug(f"🔍 Original text: '{text}'")
            
            # Skip very short or empty text
            if not text or len(text.strip()) < 3:
                self.logger.debug("⏭️ Skipping very short text")
                return text
            
            # Build context-aware prompt
            context_info = ""
            if domain:
                context_info += f"Chủ đề: {domain}\n"
            if context:
                context_info += f"Bối cảnh: {context}\n"
            
            prompt = f"""
Bạn là chuyên gia sửa lỗi phiên âm từ tiếng Anh trong văn bản tiếng Việt.

QUY TẮC QUAN TRỌNG:
1. CHỈ sửa các từ tiếng Anh bị phiên âm sai thành tiếng Việt
2. KHÔNG tạo danh sách từ vựng hoặc liệt kê thuật ngữ
3. KHÔNG thêm dấu phẩy hoặc tạo chuỗi từ ngữ
4. KHÔNG lặp lại cùng một từ nhiều lần
5. Nếu không chắc chắn hoặc văn bản không rõ ràng → GIỮ NGUYÊN VĂN BẢN GỐC
6. Giữ nguyên cấu trúc câu và ngữ pháp tiếng Việt

{context_info}

VÍ DỤ ĐÚNG:
✅ "tôi đang sử dụng đê ta lếch" → "tôi đang sử dụng data lake"
✅ "hệ thống mây khơ sót rất tốt" → "hệ thống Microsoft rất tốt"  
✅ "chúng ta cần phân tích bi ai" → "chúng ta cần phân tích BI"
✅ "kết nối qua ê pi ai" → "kết nối qua API"
✅ "sử dụng tê-bờ-lô để visualize" → "sử dụng Tableau để visualize"

VÍ DỤ SAI (KHÔNG ĐƯỢC LÀM):
❌ "data, data lake, data warehouse" (tạo danh sách)
❌ "lakehouse data lakehouse" (lặp lại từ)
❌ "BI, Power BI, Tableau" (liệt kê thuật ngữ)
❌ "video, video, video" (lặp từ vô nghĩa)

VÍ DỤ KHI KHÔNG RÕ RÀNG:
- Văn bản không rõ: "taugatlay" → GIỮ NGUYÊN "taugatlay"
- Văn bản ngắn không rõ: "đấy thì" → GIỮ NGUYÊN "đấy thì"
- Văn bản không có từ tiếng Anh: "xin chào các bạn" → GIỮ NGUYÊN

VĂN BẢN CẦN XỬ LÝ:
{text}

KẾT QUẢ (chỉ trả về văn bản, không giải thích):
"""
            
            response = self.model.generate_content(prompt)
            corrected_text = response.text.strip()
            
            # Clean up the response (remove any explanations)
            corrected_text = self._clean_response(corrected_text)
            
            # Log the correction for debugging
            if corrected_text != text:
                self.logger.info(f"🔧 Text corrected:")
                self.logger.info(f"   Before: '{text}'")
                self.logger.info(f"   After:  '{corrected_text}'")
            else:
                self.logger.debug(f"📋 No correction needed: '{text}'")
            
            # Validate correction quality - prevent nonsensical corrections
            if self._is_correction_valid(text, corrected_text):
                return corrected_text
            else:
                self.logger.warning(f"⚠️ Invalid correction detected, returning original:")
                self.logger.warning(f"   Original: '{text}'")
                self.logger.warning(f"   Invalid:  '{corrected_text}'")
                return text
            
        except Exception as e:
            self.logger.error(f"Error correcting text with LLM: {str(e)}")
            return text  # Return original text if correction fails
    
    def _clean_response(self, response: str) -> str:
        """
        Clean the LLM response to extract only the corrected text
        """
        cleaned = response
        
        # Remove common response prefixes/suffixes
        for prefix in RESPONSE_CLEANUP_PREFIXES:
            cleaned = re.sub(f"^{re.escape(prefix)}\s*", "", cleaned, flags=re.IGNORECASE)
        
        # Remove quotes if the entire text is wrapped in quotes
        cleaned = cleaned.strip()
        if self._is_wrapped_in_quotes(cleaned):
            cleaned = cleaned[1:-1]
        
        return cleaned.strip()
    
    def _is_wrapped_in_quotes(self, text: str) -> bool:
        """Check if text is wrapped in quotes"""
        return ((text.startswith('"') and text.endswith('"')) or 
                (text.startswith("'") and text.endswith("'")))
    
    def _is_correction_valid(self, original: str, corrected: str) -> bool:
        """
        Validate if the correction makes sense and isn't creating nonsensical results
        
        Args:
            original: Original text
            corrected: Corrected text
            
        Returns:
            True if correction is valid, False otherwise
        """
        # If texts are identical, it's valid (no correction needed)
        if original == corrected:
            return True
        
        # Check for length ratio - prevent excessive expansion or reduction
        length_ratio = len(corrected) / max(len(original), 1)
        if length_ratio > 2.0 or length_ratio < 0.5:
            self.logger.warning(f"❌ Invalid length ratio: {length_ratio:.2f}")
            return False
        
        # Check for repetitive patterns that suggest hallucination
        words = corrected.split()
        if len(words) > 2:
            # Check for too many arrows (→) suggesting the LLM is showing examples
            arrow_count = corrected.count('→')
            if arrow_count >= 1:
                self.logger.warning(f"❌ Arrow pattern detected: {arrow_count}")
                return False
            
            # Check for repeated quote patterns
            quote_count = corrected.count('"')
            if quote_count > 2:
                self.logger.warning(f"❌ Too many quotes detected: {quote_count}")
                return False
            
            # Check for repetitive word patterns (like "data lakehouse data lakehouse")
            word_counts = {}
            for word in words:
                word_lower = word.lower().strip(',.')
                if len(word_lower) > 2:  # Only check meaningful words
                    word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
            
            # If any word appears more than 40% of the time, it's likely repetitive
            max_word_ratio = max(word_counts.values()) / len(words) if words else 0
            if max_word_ratio > 0.4:
                self.logger.warning(f"❌ Repetitive word pattern detected: {max_word_ratio:.2f}")
                return False
            
            # Check for common English tech terms appearing too frequently (hallucination sign)
            tech_terms = ['data', 'lakehouse', 'lake', 'engine', 'warehouse', 'bi', 'power', 'tableau', 'spark']
            tech_word_count = sum(1 for word in words if word.lower().strip(',.') in tech_terms)
            tech_ratio = tech_word_count / len(words) if words else 0
            
            if tech_ratio > 0.7:  # More than 70% tech terms is suspicious
                self.logger.warning(f"❌ Too many tech terms: {tech_ratio:.2f}")
                return False
        
        # Check if the correction contains examples format (which shouldn't be in corrected text)  
        example_patterns = ['" → "', '" -> "', '→', 'VÍ DỤ', 'NHIỆM VỤ', '✅', '❌']
        for pattern in example_patterns:
            if pattern in corrected:
                self.logger.warning(f"❌ Example pattern detected: {pattern}")
                return False
        
        # Detect comma-separated list pattern (often a sign of hallucination)
        comma_count = corrected.count(',')
        if comma_count > 3 and len(words) < 15:  # Too many commas for short text
            self.logger.warning(f"❌ Excessive comma pattern: {comma_count} commas")
            return False
        
        # Basic Vietnamese text validation - should contain some Vietnamese characters or common words
        vietnamese_chars = set('àáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ')
        vietnamese_words = {'và', 'của', 'với', 'trong', 'một', 'các', 'có', 'được', 'này', 'từ', 'theo', 'cho', 'tất', 'cả', 'những', 'chúng', 'ta', 'là', 'khi', 'mà'}
        
        original_has_viet = (any(c.lower() in vietnamese_chars for c in original) or 
                           any(word.lower() in vietnamese_words for word in original.split()))
        corrected_has_viet = (any(c.lower() in vietnamese_chars for c in corrected) or 
                            any(word.lower() in vietnamese_words for word in corrected.split()))
        
        # If original had Vietnamese but corrected doesn't, it might be wrong
        if original_has_viet and not corrected_has_viet and len(corrected) > 5:
            self.logger.warning("❌ Lost Vietnamese characteristics in correction")
            return False
        
        return True
    
    def correct_transcript_segments(self, transcriptions: List[Dict], 
                                context: str = "", domain: str = "") -> List[Dict]:
        """
        Correct a list of transcript segments with LLM-based mixed language correction
        
        Args:
            transcriptions: List of transcription segments
            context: Additional context about the content
            domain: Domain/topic for better correction
            
        Returns:
            List of corrected transcript segments
        """
        corrected_transcriptions = []
        
        self.logger.info(f"Correcting {len(transcriptions)} transcript segments with LLM...")
        
        for i, segment in enumerate(transcriptions):
            try:
                original_text = segment.get('text', '')
                
                # Skip empty or error segments
                if not original_text or original_text.startswith('[Error'):
                    corrected_transcriptions.append(segment)
                    continue
                
                # Correct the text using LLM
                corrected_text = self.correct_mixed_language_text(
                    original_text, context, domain
                )
                
                # Create new segment with corrected text
                corrected_segment = segment.copy()
                corrected_segment['text'] = corrected_text
                corrected_segment['original_text'] = original_text
                corrected_segment['llm_corrected'] = True
                
                corrected_transcriptions.append(corrected_segment)
                
                # Progress logging
                if (i + 1) % 5 == 0:
                    self.logger.info(f"Corrected {i + 1}/{len(transcriptions)} segments")
                
            except Exception as e:
                self.logger.error(f"Error correcting segment {i}: {str(e)}")
                # Keep original segment if correction fails
                segment['llm_corrected'] = False
                corrected_transcriptions.append(segment)
        
        self.logger.info("LLM text correction completed.")
        return corrected_transcriptions
    
    def batch_correct_segments(self, transcriptions: List[Dict], 
                            batch_size: int = 5, context: str = "", domain: str = "") -> List[Dict]:
        """
        Correct segments in batches for efficiency
        
        Args:
            transcriptions: List of transcription segments
            batch_size: Number of segments to process in each batch
            context: Additional context about the content
            domain: Domain/topic for better correction
            
        Returns:
            List of corrected transcript segments
        """
        corrected_transcriptions = []
        
        # Process in batches
        for batch_start in range(0, len(transcriptions), batch_size):
            batch_end = min(batch_start + batch_size, len(transcriptions))
            batch_segments = transcriptions[batch_start:batch_end]
            
            try:
                # Combine segments for batch processing
                batch_texts = []
                valid_indices = []
                
                for i, segment in enumerate(batch_segments):
                    text = segment.get('text', '')
                    if text and not text.startswith('[Error'):
                        batch_texts.append(f"[{i+1}] {text}")
                        valid_indices.append(i)
                
                if batch_texts:
                    # Create batch prompt
                    combined_text = "\n".join(batch_texts)
                    corrected_batch = self.correct_mixed_language_text(
                        combined_text, context, domain
                    )
                    
                    # Split the corrected batch back into segments
                    corrected_lines = corrected_batch.split('\n')
                    
                    for i, segment in enumerate(batch_segments):
                        corrected_segment = segment.copy()
                        
                        if i in valid_indices:
                            # Find corresponding corrected line
                            line_pattern = f"\\[{i+1}\\]\\s*(.*)"
                            corrected_text = segment.get('text', '')
                            
                            for line in corrected_lines:
                                match = re.match(line_pattern, line.strip())
                                if match:
                                    corrected_text = match.group(1).strip()
                                    break
                            
                            corrected_segment['text'] = corrected_text
                            corrected_segment['original_text'] = segment.get('text', '')
                            corrected_segment['llm_corrected'] = True
                        else:
                            corrected_segment['llm_corrected'] = False
                        
                        corrected_transcriptions.append(corrected_segment)
                else:
                    # No valid segments in this batch
                    for segment in batch_segments:
                        segment['llm_corrected'] = False
                        corrected_transcriptions.append(segment)
                
                self.logger.info(f"Processed batch {batch_start//batch_size + 1}")
                
            except Exception as e:
                self.logger.error(f"Error processing batch {batch_start}-{batch_end}: {str(e)}")
                # Keep original segments if batch processing fails
                for segment in batch_segments:
                    segment['llm_corrected'] = False
                    corrected_transcriptions.append(segment)
        
        return corrected_transcriptions
    
    def batch_correct_segments_optimized(self, transcriptions: List[Dict], 
                                       context: str = "", domain: str = "") -> List[Dict]:
        """
        Optimized batch correction using Gemini 2.5 Flash-Lite with rate limiting
        
        Args:
            transcriptions: List of transcription segments
            context: Additional context about the content
            domain: Domain/topic for better correction
            
        Returns:
            List of corrected transcript segments
        """
        if not transcriptions:
            return []
        
        # Filter segments that need correction (non-empty, non-error)
        valid_segments = []
        segment_indices = []
        
        for i, segment in enumerate(transcriptions):
            text = segment.get('text', '')
            if text and text.strip() and not text.startswith('[Error'):
                valid_segments.append(segment)
                segment_indices.append(i)
        
        if not valid_segments:
            self.logger.info("No valid segments to correct")
            return transcriptions
        
        self.logger.info(f"Using optimized batch processing for {len(valid_segments)} segments")
        
        try:
            # Use the batch processor for optimized performance
            corrected_segments = self.batch_processor.process_segments_sync(
                valid_segments, context, domain
            )
            
            # Merge corrected segments back into original list
            result_transcriptions = transcriptions.copy()
            for i, corrected_segment in enumerate(corrected_segments):
                original_index = segment_indices[i]
                result_transcriptions[original_index] = corrected_segment
            
            # Log statistics
            corrected_count = sum(1 for seg in corrected_segments if seg.get('llm_corrected', False))
            self.logger.info(f"Optimized batch correction completed: {corrected_count}/{len(valid_segments)} segments corrected")
            
            return result_transcriptions
            
        except Exception as e:
            self.logger.error(f"Error in optimized batch correction: {str(e)}")
            # Fallback to original method if batch processing fails
            self.logger.info("Falling back to original correction method")
            return self.batch_correct_segments(transcriptions, context=context, domain=domain)
    
    def detect_domain_from_text(self, text: str) -> str:
        """Simple domain detection - let LLM handle it"""
        return ""  # Keep it simple - no domain detection
    
    def get_correction_statistics(self, original_segments: List[Dict], 
                                corrected_segments: List[Dict]) -> Dict:
        """
        Get statistics about the correction process
        
        Args:
            original_segments: Original transcript segments
            corrected_segments: Corrected transcript segments
            
        Returns:
            Dictionary with correction statistics
        """
        total_segments = len(original_segments)
        corrected_count = sum(1 for seg in corrected_segments if seg.get('llm_corrected', False))
        
        # Count word differences
        total_word_changes = 0
        for orig, corr in zip(original_segments, corrected_segments):
            if corr.get('llm_corrected', False):
                orig_words = set(orig.get('text', '').lower().split())
                corr_words = set(corr.get('text', '').lower().split())
                total_word_changes += len(orig_words.symmetric_difference(corr_words))
        
        return {
            'total_segments': total_segments,
            'segments_corrected': corrected_count,
            'correction_rate': corrected_count / total_segments if total_segments > 0 else 0,
            'total_word_changes': total_word_changes,
            'avg_changes_per_segment': total_word_changes / corrected_count if corrected_count > 0 else 0
        }