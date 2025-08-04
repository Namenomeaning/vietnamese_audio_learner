import gc
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional

import numpy as np
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

from .text_corrector import LLMTextCorrector


class VietnameseSpeechRecognizer:
    def __init__(self, model_name: str = "nguyenvulebinh/wav2vec2-base-vietnamese-250h", 
                use_fp16: bool = True, batch_size: int = 8, use_llm_correction: bool = True):
        """
        Initialize Vietnamese speech recognition model
        
        Args:
            model_name: Hugging Face model identifier
            use_fp16: Use half-precision for faster inference
            batch_size: Batch size for processing multiple chunks
            use_llm_correction: Use LLM for post-processing text corrections
        """
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        self.batch_size = batch_size
        self.use_llm_correction = use_llm_correction
        
        # Setup logging with more detailed output for debugging
        logging.basicConfig(
            level=logging.INFO, 
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize text corrector if enabled
        self.text_corrector = None
        if self.use_llm_correction:
            try:
                self.text_corrector = LLMTextCorrector()
                self.logger.info("LLM text corrector initialized successfully")
            except Exception as e:
                self.logger.warning(f"Could not initialize LLM text corrector: {e}")
                self.use_llm_correction = False
        
        self._load_model()
    
    def _load_model(self):
        """Load the wav2vec2 model and processor"""
        try:
            self.logger.info(f"Loading Vietnamese wav2vec2 model: {self.model_name}")
            
            # Load processor and model
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
            
            # Move model to appropriate device
            self.model.to(self.device)
            
            # Enable half-precision if supported
            if self.use_fp16:
                self.model.half()
                self.logger.info("Using half-precision (FP16) for faster inference")
            
            self.model.eval()
            
            # Optimize model for inference with better CUDA graph handling
            if hasattr(torch, 'compile') and torch.cuda.is_available():
                try:
                    # Use more stable compilation mode to avoid CUDA graph issues
                    self.model = torch.compile(self.model, mode='default', disable=False)
                    self.logger.info("Model compiled for optimized inference")
                    
                    # Warm up the model to stabilize CUDA graphs
                    dummy_input = torch.randn(1, 16000, device=self.device)
                    if self.use_fp16:
                        dummy_input = dummy_input.half()
                    
                    with torch.no_grad():
                        _ = self.model(dummy_input)
                    self.logger.info("Model warmed up for stable CUDA graphs")
                    
                except Exception as e:
                    self.logger.warning(f"Could not compile model: {e}")
                    # Disable compilation if it fails
                    self.model = self.model
            
            self.logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise Exception(f"Failed to load Vietnamese speech recognition model: {str(e)}")
    
    def transcribe_chunk(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe a single audio chunk
        
        Args:
            audio_chunk: Audio array (mono, 16kHz)
            sample_rate: Sample rate (should be 16000)
            
        Returns:
            Transcribed text
        """
        try:
            # Ensure audio is the right format
            if sample_rate != 16000:
                raise ValueError("Audio must be 16kHz for this model")
            
            # Tokenize audio
            input_values = self.processor(
                audio_chunk, 
                return_tensors="pt", 
                padding="longest",
                sampling_rate=sample_rate
            ).input_values
            
            # Move to device
            input_values = input_values.to(self.device)
            
            # Get model predictions
            with torch.no_grad():
                logits = self.model(input_values).logits
            
            # Decode predictions
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            # Clean up transcription
            transcription = self._clean_transcription(transcription)
            
            return transcription
            
        except Exception as e:
            self.logger.error(f"Error transcribing audio chunk: {str(e)}")
            return f"[Error: {str(e)}]"
    
    def _clean_transcription(self, text: str) -> str:
        """Clean and normalize transcribed text"""
        if not text:
            return ""
        
        # Remove extra whitespaces
        text = " ".join(text.split())
        
        # Remove special tokens if any
        text = text.replace("[UNK]", "")
        text = text.replace("[PAD]", "")
        text = text.replace("[CLS]", "")
        text = text.replace("[SEP]", "")
        
        # Basic punctuation normalization
        text = text.replace(" .", ".")
        text = text.replace(" ,", ",")
        text = text.replace(" ?", "?")
        text = text.replace(" !", "!")
        
        return text.strip()
    
    def transcribe_batch(self, audio_batch: List[np.ndarray], sample_rate: int = 16000) -> List[str]:
        """
        Transcribe multiple audio chunks in a single batch for GPU efficiency
        
        Args:
            audio_batch: List of audio arrays (mono, 16kHz)
            sample_rate: Sample rate (should be 16000)
            
        Returns:
            List of transcribed texts
        """
        try:
            if sample_rate != 16000:
                raise ValueError("Audio must be 16kHz for this model")
            
            # Process all audio chunks at once
            input_values = self.processor(
                audio_batch,
                return_tensors="pt",
                padding=True,
                sampling_rate=sample_rate
            ).input_values
            
            # Move to device
            input_values = input_values.to(self.device)
            if self.use_fp16:
                input_values = input_values.half()
            
            # Get model predictions for entire batch
            with torch.no_grad():
                logits = self.model(input_values).logits
            
            # Decode all predictions
            predicted_ids = torch.argmax(logits, dim=-1)
            transcriptions = self.processor.batch_decode(predicted_ids)
            
            # Clean up transcriptions
            cleaned_transcriptions = [self._clean_transcription(text) for text in transcriptions]
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return cleaned_transcriptions
            
        except Exception as e:
            self.logger.error(f"Error transcribing audio batch: {str(e)}")
            return [f"[Error: {str(e)}]"] * len(audio_batch)

    def transcribe_chunks(self, audio_chunks: List[Tuple[np.ndarray, float, float]]) -> List[dict]:
        """
        Transcribe multiple audio chunks with timestamps using optimized batch processing
        
        Args:
            audio_chunks: List of (audio_array, start_time, end_time) tuples
            
        Returns:
            List of transcription dictionaries with text and timestamps
        """
        transcriptions = []
        
        self.logger.info(f"Transcribing {len(audio_chunks)} audio chunks with batch size {self.batch_size}...")
        
        # Process in batches for optimal GPU utilization
        for batch_start in range(0, len(audio_chunks), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(audio_chunks))
            batch_chunks = audio_chunks[batch_start:batch_end]
            
            batch_transcriptions = self._process_audio_batch(batch_chunks, batch_start)
            transcriptions.extend(batch_transcriptions)
            
            self._log_batch_progress(batch_start, len(audio_chunks))
        
        self.logger.info(f"Transcription completed. {len(transcriptions)} segments processed.")
        return transcriptions
    
    def _process_audio_batch(self, batch_chunks: List[Tuple], batch_start: int) -> List[dict]:
        """Process a single batch of audio chunks"""
        try:
            # Extract audio arrays for batch processing
            audio_batch = [chunk[0] for chunk in batch_chunks]
            
            # Transcribe entire batch at once
            batch_texts = self.transcribe_batch(audio_batch)
            
            # Combine results with metadata
            return self._create_transcription_segments(batch_chunks, batch_texts, batch_start)
            
        except Exception as e:
            self.logger.error(f"Error processing batch {batch_start}-{batch_start + len(batch_chunks)}: {str(e)}")
            return self._create_error_segments(batch_chunks, batch_start, str(e))
    
    def _create_transcription_segments(self, batch_chunks: List[Tuple], 
                                     batch_texts: List[str], batch_start: int) -> List[dict]:
        """Create transcription segments from batch results"""
        segments = []
        
        for i, ((_, start_time, end_time), text) in enumerate(zip(batch_chunks, batch_texts)):
            chunk_id = batch_start + i
            
            # Keep it simple - just clean the text
            cleaned_text = self._clean_transcription(text)
            
            segment = {
                'text': cleaned_text,
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'chunk_id': chunk_id
            }
            
            segments.append(segment)
        
        return segments
    
    
    def _create_error_segments(self, batch_chunks: List[Tuple], batch_start: int, error_msg: str) -> List[dict]:
        """Create error segments for failed batch"""
        segments = []
        
        for i, (_, start_time, end_time) in enumerate(batch_chunks):
            chunk_id = batch_start + i
            segments.append({
                'text': f"[Error processing chunk {chunk_id}: {error_msg}]",
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'chunk_id': chunk_id
            })
        
        return segments
    
    def _log_batch_progress(self, batch_start: int, total_chunks: int):
        """Log batch processing progress"""
        batch_num = batch_start // self.batch_size + 1
        total_batches = (total_chunks + self.batch_size - 1) // self.batch_size
        self.logger.info(f"Processed batch {batch_num}/{total_batches}")
    
    def apply_llm_corrections(self, transcriptions: List[dict], context: str = "", domain: str = "") -> List[dict]:
        """
        Apply LLM-based corrections to transcription segments
        
        Args:
            transcriptions: List of transcription segments
            context: Additional context about the content
            domain: Domain/topic for better correction (auto-detected if empty)
            
        Returns:
            List of corrected transcription segments
        """
        if not self.text_corrector:
            self.logger.warning("Text corrector not available, skipping LLM corrections")
            return transcriptions
        
        try:
            # Auto-detect domain if not provided
            if not domain:
                full_text = self.get_full_transcript(transcriptions)
                if full_text:
                    domain = self.text_corrector.detect_domain_from_text(full_text)
                    if domain:
                        self.logger.info(f"Auto-detected domain: {domain}")
            
            # Apply corrections using optimized batch processing for efficiency
            corrected_transcriptions = self.text_corrector.batch_correct_segments_optimized(
                transcriptions, context=context, domain=domain
            )
            
            # Log correction statistics
            stats = self.text_corrector.get_correction_statistics(transcriptions, corrected_transcriptions)
            self.logger.info(f"LLM correction stats: {stats['segments_corrected']}/{stats['total_segments']} segments corrected, "
                           f"{stats['total_word_changes']} word changes")
            
            return corrected_transcriptions
            
        except Exception as e:
            self.logger.error(f"Error applying LLM corrections: {str(e)}")
            return transcriptions  # Return original if correction fails
    
    def transcribe_with_corrections(self, audio_chunks: List[Tuple[np.ndarray, float, float]], 
                                  context: str = "", domain: str = "") -> List[dict]:
        """
        Complete transcription pipeline with LLM corrections applied to full text
        
        Args:
            audio_chunks: List of (audio_array, start_time, end_time) tuples
            context: Additional context about the content
            domain: Domain/topic for better correction
            
        Returns:
            List of transcription dictionaries with corrections applied
        """
        # First transcribe normally
        transcriptions = self.transcribe_chunks(audio_chunks)
        
        # Apply LLM corrections using optimized batch processing if enabled
        if self.use_llm_correction and self.text_corrector:
            transcriptions = self.apply_llm_corrections(transcriptions, context, domain)
        
        return transcriptions
    
    def apply_full_text_correction(self, transcriptions: List[dict], context: str = "", domain: str = "") -> List[dict]:
        """
        Apply LLM correction to the complete text once, then redistribute to segments
        
        Args:
            transcriptions: List of transcription segments
            context: Additional context about the content
            domain: Domain/topic for better correction
            
        Returns:
            List of transcription segments with corrected text redistributed
        """
        if not self.text_corrector:
            self.logger.warning("Text corrector not available, skipping LLM corrections")
            return transcriptions
        
        try:
            # Extract complete text from all segments
            full_original_text = self.get_full_transcript(transcriptions)
            
            if not full_original_text.strip():
                self.logger.warning("No text to correct")
                return transcriptions
            
            # Auto-detect domain if not provided
            if not domain:
                domain = self.text_corrector.detect_domain_from_text(full_original_text)
                if domain:
                    self.logger.info(f"Auto-detected domain: {domain}")
            
            self.logger.info("Applying LLM correction to complete text...")
            
            # Apply correction to the complete text
            corrected_full_text = self.text_corrector.correct_mixed_language_text(
                full_original_text, context=context, domain=domain
            )
            
            # Redistribute corrected text back to segments
            corrected_transcriptions = self._redistribute_corrected_text(
                transcriptions, full_original_text, corrected_full_text
            )
            
            # Calculate and log statistics
            original_words = len(full_original_text.split())
            corrected_words = len(corrected_full_text.split())
            
            self.logger.info(f"Full text correction completed: {original_words} → {corrected_words} words")
            
            return corrected_transcriptions
            
        except Exception as e:
            self.logger.error(f"Error applying full text correction: {str(e)}")
            return transcriptions
    
    def _redistribute_corrected_text(self, original_transcriptions: List[dict], 
                                   original_full_text: str, corrected_full_text: str) -> List[dict]:
        """
        Redistribute corrected text back to original segments based on timing
        
        Args:
            original_transcriptions: Original transcription segments
            original_full_text: Original complete text
            corrected_full_text: Corrected complete text
            
        Returns:
            List of transcription segments with corrected text
        """
        corrected_transcriptions = []
        
        # Split corrected text into words
        corrected_words = corrected_full_text.split()
        corrected_word_idx = 0
        
        for segment in original_transcriptions:
            original_text = segment.get('text', '')
            
            # Skip empty or error segments
            if not original_text or original_text.startswith('[Error'):
                corrected_transcriptions.append(segment)
                continue
            
            # Calculate how many words this segment should get
            original_words = original_text.split()
            words_needed = len(original_words)
            
            # Extract words from corrected text
            if corrected_word_idx < len(corrected_words):
                segment_corrected_words = corrected_words[corrected_word_idx:corrected_word_idx + words_needed]
                corrected_word_idx += len(segment_corrected_words)
                
                # Create corrected segment
                corrected_segment = segment.copy()
                corrected_segment['text'] = ' '.join(segment_corrected_words)
                corrected_segment['original_text'] = original_text
                corrected_segment['llm_corrected'] = True
                
                corrected_transcriptions.append(corrected_segment)
            else:
                # No more corrected words available
                segment['llm_corrected'] = False
                corrected_transcriptions.append(segment)
        
        return corrected_transcriptions
    
    def get_full_transcript(self, transcriptions: List[dict]) -> str:
        """
        Combine all transcriptions into a single text
        
        Args:
            transcriptions: List of transcription dictionaries
            
        Returns:
            Complete transcript text
        """
        full_text = ""
        for trans in transcriptions:
            if trans['text'] and not trans['text'].startswith('[Error'):
                full_text += trans['text'] + " "
        
        return full_text.strip()
    
    def format_transcript_with_timestamps(self, transcriptions: List[dict]) -> str:
        """
        Format transcript with timestamps for display
        
        Args:
            transcriptions: List of transcription dictionaries
            
        Returns:
            Formatted transcript with timestamps
        """
        if not transcriptions:
            return "Không có transcript để hiển thị."
        
        formatted_text = "# 📝 Transcript với Timestamps\n\n"
        
        for i, trans in enumerate(transcriptions, 1):
            start_time = trans.get('start_time', 0) or 0
            end_time = trans.get('end_time', 0) or 0
            text = trans.get('text', '').strip()
                
            start_min = int(start_time // 60)
            start_sec = int(start_time % 60)
            end_min = int(end_time // 60)
            end_sec = int(end_time % 60)
            
            timestamp = f"[{start_min:02d}:{start_sec:02d} - {end_min:02d}:{end_sec:02d}]"
            
            # Simple correction indicator
            correction_indicator = " ✨" if trans.get('llm_corrected', False) else ""
            
            # Format each segment
            formatted_text += f"**{i:03d}.** {timestamp}{correction_indicator}\n"
            formatted_text += f"{text or '[Empty segment]'}\n\n"
        
        # Simple summary
        total_segments = len(transcriptions)
        segments_with_text = len([t for t in transcriptions if t.get('text', '').strip()])
        corrected_segments = len([t for t in transcriptions if t.get('llm_corrected', False)])
        
        formatted_text += "---\n\n"
        formatted_text += f"**📊 Thống kê:**\n"
        formatted_text += f"- Tổng số đoạn: {total_segments}\n"
        formatted_text += f"- Đoạn có nội dung: {segments_with_text}\n"
        formatted_text += f"- Đoạn được sửa bằng LLM: {corrected_segments}\n"
        if segments_with_text > 0:
            formatted_text += f"- Tỷ lệ sửa lỗi: {corrected_segments/segments_with_text*100:.1f}%\n"
        
        return formatted_text
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model"""
        return {
            'model_name': self.model_name,
            'device': str(self.device),
            'model_loaded': self.model is not None,
            'processor_loaded': self.processor is not None,
            'supported_sample_rate': 16000,
            'language': 'Vietnamese'
        }