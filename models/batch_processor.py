import asyncio
import logging
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import threading
from queue import Queue
import google.generativeai as genai

# Rate limiting constants
MAX_REQUESTS_PER_MINUTE = 15
MAX_TOKENS_PER_MINUTE = 250000
BATCH_SIZE = 8  # Process 8 segments at once
MAX_CONCURRENT_BATCHES = 3  # Maximum concurrent API calls


@dataclass
class BatchRequest:
    """Represents a batch of text segments to process"""
    segments: List[Dict]
    context: str
    domain: str
    request_id: str


class RateLimiter:
    """Thread-safe rate limiter for API calls"""
    
    def __init__(self, max_requests_per_minute=MAX_REQUESTS_PER_MINUTE, 
                 max_tokens_per_minute=MAX_TOKENS_PER_MINUTE):
        self.max_requests_per_minute = max_requests_per_minute
        self.max_tokens_per_minute = max_tokens_per_minute
        
        self.request_times = []
        self.token_usage = []
        self.lock = threading.Lock()
        
        self.logger = logging.getLogger(__name__)
    
    def can_make_request(self, estimated_tokens: int = 1000) -> Tuple[bool, float]:
        """
        Check if we can make a request based on rate limits
        
        Returns:
            (can_proceed, wait_time_seconds)
        """
        with self.lock:
            current_time = time.time()
            
            # Clean old requests (older than 1 minute)
            cutoff_time = current_time - 60
            self.request_times = [t for t in self.request_times if t > cutoff_time]
            self.token_usage = [(t, tokens) for t, tokens in self.token_usage if t > cutoff_time]
            
            # Check request limit
            if len(self.request_times) >= self.max_requests_per_minute:
                oldest_request = min(self.request_times)
                wait_time = 61 - (current_time - oldest_request)
                return False, max(0, wait_time)
            
            # Check token limit
            current_token_usage = sum(tokens for _, tokens in self.token_usage)
            if current_token_usage + estimated_tokens > self.max_tokens_per_minute:
                if self.token_usage:
                    oldest_token_time = min(t for t, _ in self.token_usage)
                    wait_time = 61 - (current_time - oldest_token_time)
                    return False, max(0, wait_time)
            
            return True, 0
    
    def record_request(self, tokens_used: int):
        """Record that a request was made"""
        with self.lock:
            current_time = time.time()
            self.request_times.append(current_time)
            self.token_usage.append((current_time, tokens_used))


class BatchTextProcessor:
    """Optimized batch text processor using Gemini 2.5 Flash-Lite"""
    
    def __init__(self, model_name: str = "gemini-2.5-flash-lite"):
        self.model_name = model_name
        self.model = None
        self.rate_limiter = RateLimiter()
        self.logger = logging.getLogger(__name__)
        
        # Processing queues
        self.request_queue = Queue()
        self.result_queue = Queue()
        
        self._setup_model()
    
    def _setup_model(self):
        """Setup Gemini model"""
        try:
            import os
            from dotenv import load_dotenv
            load_dotenv()
            
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")
            
            genai.configure(api_key=google_api_key)
            self.model = genai.GenerativeModel(self.model_name)
            
            self.logger.info(f"Initialized {self.model_name} for batch processing")
            
        except Exception as e:
            raise Exception(f"Error setting up {self.model_name}: {str(e)}")
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text (rough approximation)"""
        # Rough estimation: 1 token ≈ 4 characters for mixed language content
        return len(text) // 3
    
    def create_batch_prompt(self, segments: List[Dict], context: str = "", domain: str = "") -> str:
        """Create an optimized batch prompt for multiple segments"""
        context_info = ""
        if domain:
            context_info += f"Chủ đề: {domain}\n"
        if context:
            context_info += f"Bối cảnh: {context}\n"
        
        # Create numbered segments for batch processing
        segment_texts = []
        for i, segment in enumerate(segments, 1):
            text = segment.get('text', '').strip()
            if text:
                segment_texts.append(f"[{i}] {text}")
        
        combined_text = "\n".join(segment_texts)
        
        prompt = f"""
Bạn là chuyên gia sửa lỗi phiên âm tiếng Anh trong văn bản tiếng Việt.

NHIỆM VỤ: Sửa các từ tiếng Anh bị phiên âm sai, giữ nguyên cấu trúc và ý nghĩa.

{context_info}

VÍ DỤ SỬA LỖI:
- "lích hau" → "lakehouse"
- "đê ta" → "data"
- "bi ai" → "BI" 
- "ê pi ai" → "API"
- "mây khơ sót" → "Microsoft"

VĂN BẢN CẦN SỬA (giữ nguyên số thứ tự [1], [2], v.v.):
{combined_text}

VĂN BẢN ĐÃ SỬA (chỉ trả về các dòng đã sửa với số thứ tự):
"""
        return prompt
    
    async def process_batch_async(self, batch_request: BatchRequest) -> List[Dict]:
        """Process a batch of segments asynchronously"""
        try:
            segments = batch_request.segments
            if not segments:
                return []
            
            # Create batch prompt
            prompt = self.create_batch_prompt(segments, batch_request.context, batch_request.domain)
            estimated_tokens = self.estimate_tokens(prompt)
            
            # Wait for rate limit if needed
            can_proceed, wait_time = self.rate_limiter.can_make_request(estimated_tokens)
            if not can_proceed:
                self.logger.info(f"Rate limit reached, waiting {wait_time:.1f} seconds...")
                await asyncio.sleep(wait_time)
            
            # Make API call
            start_time = time.time()
            response = self.model.generate_content(prompt)
            processing_time = time.time() - start_time
            
            # Record the request
            actual_tokens = self.estimate_tokens(response.text)
            self.rate_limiter.record_request(actual_tokens)
            
            # Parse response
            corrected_segments = self._parse_batch_response(response.text, segments)
            
            self.logger.info(f"Processed batch of {len(segments)} segments in {processing_time:.2f}s")
            
            return corrected_segments
            
        except Exception as e:
            self.logger.error(f"Error processing batch {batch_request.request_id}: {str(e)}")
            # Return original segments if processing fails
            for segment in segments:
                segment['llm_corrected'] = False
            return segments
    
    def _parse_batch_response(self, response_text: str, original_segments: List[Dict]) -> List[Dict]:
        """Parse the batch response and map back to original segments"""
        corrected_segments = []
        
        # Split response into lines and extract corrections
        lines = response_text.strip().split('\n')
        corrections = {}
        
        for line in lines:
            line = line.strip()
            # Look for pattern [1] corrected text, [2] corrected text, etc.
            if line.startswith('[') and ']' in line:
                try:
                    bracket_end = line.index(']')
                    segment_num = int(line[1:bracket_end])
                    corrected_text = line[bracket_end + 1:].strip()
                    corrections[segment_num] = corrected_text
                except (ValueError, IndexError):
                    continue
        
        # Apply corrections to original segments
        for i, segment in enumerate(original_segments):
            corrected_segment = segment.copy()
            
            segment_num = i + 1
            if segment_num in corrections and corrections[segment_num]:
                corrected_segment['text'] = corrections[segment_num]
                corrected_segment['original_text'] = segment.get('text', '')
                corrected_segment['llm_corrected'] = True
            else:
                corrected_segment['llm_corrected'] = False
            
            corrected_segments.append(corrected_segment)
        
        return corrected_segments
    
    async def process_all_segments_async(self, all_segments: List[Dict], 
                                       context: str = "", domain: str = "") -> List[Dict]:
        """Process all segments using optimized batching"""
        if not all_segments:
            return []
        
        # Create batches
        batches = []
        for i in range(0, len(all_segments), BATCH_SIZE):
            batch_segments = all_segments[i:i + BATCH_SIZE]
            batch_request = BatchRequest(
                segments=batch_segments,
                context=context,
                domain=domain,
                request_id=f"batch_{i//BATCH_SIZE + 1}"
            )
            batches.append(batch_request)
        
        self.logger.info(f"Processing {len(all_segments)} segments in {len(batches)} batches")
        
        # Process batches with concurrency limit
        all_corrected = []
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)
        
        async def process_single_batch(batch):
            async with semaphore:
                return await self.process_batch_async(batch)
        
        # Process all batches concurrently
        tasks = [process_single_batch(batch) for batch in batches]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results
        for result in batch_results:
            if isinstance(result, Exception):
                self.logger.error(f"Batch processing failed: {result}")
                continue
            all_corrected.extend(result)
        
        correction_count = sum(1 for seg in all_corrected if seg.get('llm_corrected', False))
        self.logger.info(f"Completed batch processing: {correction_count}/{len(all_corrected)} segments corrected")
        
        return all_corrected
    
    def process_segments_sync(self, segments: List[Dict], context: str = "", domain: str = "") -> List[Dict]:
        """Synchronous wrapper for async processing"""
        try:
            # Run the async processing
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(
                    self.process_all_segments_async(segments, context, domain)
                )
                return result
            finally:
                loop.close()
        except Exception as e:
            self.logger.error(f"Error in sync processing: {str(e)}")
            # Return original segments if processing fails
            for segment in segments:
                segment['llm_corrected'] = False
            return segments