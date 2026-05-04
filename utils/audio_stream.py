import webrtcvad
import numpy as np
import collections

class AudioStreamProcessor:
    """
    Handles real-time audio streaming, chunking, and VAD gating.
    Processes 320ms chunks (standard for CodeSwitch-ASR).
    """
    def __init__(self, sample_rate=16000, chunk_duration_ms=320, vad_aggressiveness=3):
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        
        # Buffer for incoming audio
        self.buffer = collections.deque()
        self.frame_duration_ms = 30 # WebRTC VAD supports 10, 20, or 30ms
        self.frame_size = int(sample_rate * self.frame_duration_ms / 1000)

    def process_bytes(self, audio_bytes: bytes):
        """
        Takes raw PCM bytes and yields 320ms chunks if speech is detected.
        """
        # Convert to 16-bit PCM numpy array
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        for i in range(0, len(audio_np), self.frame_size):
            frame = audio_np[i:i + self.frame_size]
            if len(frame) < self.frame_size:
                break
            
            # Run VAD on each 30ms frame
            is_speech = self.vad.is_speech(frame.tobytes(), self.sample_rate)
            
            if is_speech:
                self.buffer.extend(frame)
                
            # If buffer reached 320ms, yield it
            if len(self.buffer) >= self.chunk_size:
                chunk = np.array([self.buffer.popleft() for _ in range(self.chunk_size)])
                yield self._normalize(chunk)

    def _normalize(self, audio_np: np.ndarray) -> np.ndarray:
        """Convert int16 to float32 normalized to [-1, 1]"""
        return audio_np.astype(np.float32) / 32768.0

def get_mel_spectrogram(audio: np.ndarray):
    """
    Placeholder for Mel feature extraction.
    In CodeSwitch-ASR, we use Whisper's log-Mel filterbanks.
    """
    # Use torchaudio or a custom MLX implementation
    # mel = ...
    return audio # (Batch, 80, Time)
