import logging
import os
import tempfile
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment

# Try to import CUDA libraries, fallback to CPU if not available
try:
    import torch
    import torchaudio
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    torch = None
    torchaudio = None
    CUDA_AVAILABLE = False

# Constants
DEFAULT_TARGET_SR = 16000
DEFAULT_CHUNK_DURATION = 10
MIN_CHUNK_DURATION = 1.0
NOISE_THRESHOLD_PERCENTILE = 20
NORMALIZATION_FACTOR = 0.9
SUPPORTED_FORMATS = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']

class AudioPreprocessor:
    def __init__(self, target_sr: int = DEFAULT_TARGET_SR, 
                 chunk_duration: int = DEFAULT_CHUNK_DURATION, use_gpu: bool = True):
        """
        Initialize audio preprocessor for Vietnamese speech recognition
        
        Args:
            target_sr: Target sampling rate (16kHz for wav2vec2)
            chunk_duration: Maximum chunk duration in seconds
            use_gpu: Use GPU for audio processing when available
        """
        self.target_sr = target_sr
        self.chunk_duration = chunk_duration
        self.supported_formats = SUPPORTED_FORMATS
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Configure device based on availability
        self.use_gpu = use_gpu and CUDA_AVAILABLE
        if self.use_gpu and torch is not None:
            self.device = torch.device("cuda")
            self.logger.info("Using GPU acceleration for audio processing")
        else:
            self.device = None
            self.logger.info("Using CPU for audio processing")
            if use_gpu and not CUDA_AVAILABLE:
                self.logger.warning("GPU requested but CUDA not available, falling back to CPU")
    
    
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and convert to required format using GPU acceleration when available
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {ext}")
        
        try:
            if self.use_gpu and torchaudio is not None:
                # Use torchaudio for GPU-accelerated loading
                try:
                    waveform, orig_sr = torchaudio.load(file_path)
                    
                    # Convert to mono if needed
                    if waveform.shape[0] > 1:
                        waveform = torch.mean(waveform, dim=0, keepdim=True)
                    
                    # Move to GPU if available
                    if self.device is not None:
                        waveform = waveform.to(self.device)
                    
                    # Resample if needed
                    if orig_sr != self.target_sr:
                        resampler = torchaudio.transforms.Resample(
                            orig_freq=orig_sr, new_freq=self.target_sr
                        )
                        if self.device is not None:
                            resampler = resampler.to(self.device)
                        waveform = resampler(waveform)
                    
                    # Convert back to numpy
                    audio = waveform.squeeze().cpu().numpy()
                    return audio, self.target_sr
                    
                except Exception as torch_error:
                    self.logger.warning(f"GPU audio loading failed: {torch_error}, falling back to CPU")
                    # Fall through to librosa
            
            # Fallback to librosa for CPU processing with better error handling
            try:
                # Try librosa with different backend settings for MP3
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    audio, sr = librosa.load(file_path, sr=self.target_sr, mono=True)
                return audio, sr
            except Exception as librosa_error:
                # Final fallback: try with pydub for problematic MP3 files
                self.logger.warning(f"Librosa failed: {librosa_error}, trying pydub")
                return self._load_with_pydub(file_path)
            
        except Exception as e:
            raise Exception(f"Error loading audio file: {str(e)}")
    
    def _load_with_pydub(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Load audio using pydub as final fallback for problematic files"""
        try:
            # Load with pydub
            audio_segment = AudioSegment.from_file(file_path)
            
            # Convert to mono
            if audio_segment.channels > 1:
                audio_segment = audio_segment.set_channels(1)
            
            # Convert to target sample rate
            if audio_segment.frame_rate != self.target_sr:
                audio_segment = audio_segment.set_frame_rate(self.target_sr)
            
            # Convert to numpy array
            audio_array = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
            
            # Normalize to [-1, 1] range
            if audio_segment.sample_width == 2:  # 16-bit
                audio_array = audio_array / 32768.0
            elif audio_segment.sample_width == 4:  # 32-bit
                audio_array = audio_array / 2147483648.0
            
            return audio_array, self.target_sr
            
        except Exception as e:
            raise Exception(f"All audio loading methods failed. Last error: {str(e)}")
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to prevent clipping"""
        max_amplitude = np.max(np.abs(audio))
        if max_amplitude > 0:
            audio = audio / max_amplitude * NORMALIZATION_FACTOR
        return audio
    
    def reduce_noise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Simple noise reduction - keep it minimal"""
        # Just return original audio - let the model handle it
        return audio
    
    def chunk_audio(self, audio: np.ndarray, sr: int) -> List[Tuple[np.ndarray, float, float]]:
        """
        Split audio into chunks for processing with quality validation
        
        Args:
            audio: Audio array
            sr: Sample rate
            
        Returns:
            List of (chunk_audio, start_time, end_time) tuples
        """
        chunks = []
        chunk_samples = int(self.chunk_duration * sr)
        total_duration = len(audio) / sr
        
        for start_sample in range(0, len(audio), chunk_samples):
            end_sample = min(start_sample + chunk_samples, len(audio))
            chunk = audio[start_sample:end_sample]
            
            start_time = start_sample / sr
            end_time = end_sample / sr
            
            # Skip very short chunks
            if len(chunk) / sr < MIN_CHUNK_DURATION:
                continue
            
            # Simple validation - keep it simple
            chunks.append((chunk, start_time, end_time))
        
        return chunks
    
    
    def preprocess_audio(self, file_path: str) -> List[Tuple[np.ndarray, float, float]]:
        """
        Complete preprocessing pipeline
        
        Args:
            file_path: Path to input audio file
            
        Returns:
            List of processed audio chunks with timestamps
        """
        try:
            # Load audio
            audio, sr = self.load_audio(file_path)
            
            # Normalize audio
            audio = self.normalize_audio(audio)
            
            # Apply noise reduction
            audio = self.reduce_noise(audio, sr)
            
            # Chunk audio
            chunks = self.chunk_audio(audio, sr)
            
            return chunks
            
        except Exception as e:
            raise Exception(f"Error preprocessing audio: {str(e)}")
    
    def save_processed_audio(self, audio: np.ndarray, output_path: str):
        """Save processed audio to file"""
        try:
            sf.write(output_path, audio, self.target_sr)
        except Exception as e:
            raise Exception(f"Error saving audio: {str(e)}")
    
    def get_audio_info(self, file_path: str) -> dict:
        """Get basic audio file information"""
        try:
            audio_info = sf.info(file_path)
            return {
                'duration': audio_info.duration if audio_info.duration is not None else 0,
                'sample_rate': audio_info.samplerate if audio_info.samplerate is not None else 0,
                'channels': audio_info.channels if audio_info.channels is not None else 0,
                'format': audio_info.format if audio_info.format is not None else 'Unknown',
                'file_size': os.path.getsize(file_path)
            }
        except Exception as e:
            return {'error': str(e)}