import torch
import numpy as np
import librosa
import pretty_midi
from torch.utils.data import Dataset

class MidiAudioDataset(Dataset):
    def __init__(self, audio_path, midi_path, sr=22050, n_mels=80, hop_length=256):
        self.sr = sr
        self.n_mels = n_mels
        self.hop_length = hop_length
        
        # 1. Load Audio -> Mel Spectrogram
        y, _ = librosa.load(audio_path, sr=self.sr)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=n_mels, 
                                            hop_length=hop_length, n_fft=1024)
        self.mel = torch.FloatTensor(np.log1p(mel)).T
        
        # 2. Process MIDI
        pm = pretty_midi.PrettyMIDI(midi_path)
        num_frames = self.mel.shape[0]
        
        # We expand from 128 to 131 channels:
        # [0:128] -> Pitch + Velocity
        # [128]   -> Pitch Bend
        # [129]   -> Expression (CC 11)
        # [130]   -> Sustain (CC 64)
        self.midi_data = torch.zeros((num_frames, 131))
        
        for instr in pm.instruments:
            # --- Capture Notes & Velocity ---
            for note in instr.notes:
                start_f = int(librosa.time_to_frames(note.start, sr=self.sr, hop_length=hop_length))
                end_f = int(librosa.time_to_frames(note.end, sr=self.sr, hop_length=hop_length))
                
                # We store normalized velocity (0-1) instead of just 1.0
                val = note.velocity / 127.0
                if start_f < num_frames:
                    self.midi_data[start_f:min(end_f, num_frames), note.pitch] = val
            
            # --- Capture Continuous Controllers ---
            # Pitch Bend (Normalized -1 to 1 or 0 to 1)
            for pb in instr.pitch_bends:
                f = int(librosa.time_to_frames(pb.time, sr=self.sr, hop_length=hop_length))
                if f < num_frames:
                    # Map -8192/8191 to 0.0/1.0 range
                    self.midi_data[f:, 128] = (pb.pitch + 8192) / 16384.0
            
            # Expression (CC 11) - Common in violin libraries for volume dynamics
            for cc in instr.control_changes:
                f = int(librosa.time_to_frames(cc.time, sr=self.sr, hop_length=hop_length))
                if f < num_frames:
                    if cc.number == 11: # Expression
                        self.midi_data[f:, 129] = cc.value / 127.0
                    elif cc.number == 64: # Sustain Pedal
                        self.midi_data[f:, 130] = cc.value / 127.0

    def __len__(self):
        return len(self.mel) - 100

    def __getitem__(self, idx):
        window = 86 
        x_mel = self.mel[idx : idx + window]
        x_midi = self.midi_data[idx : idx + window]
        y_mel = self.mel[idx + 1 : idx + window + 1]
        return x_midi, x_mel, y_mel