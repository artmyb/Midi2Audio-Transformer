import torch
import numpy as np
import librosa
import pretty_midi
from torch.utils.data import Dataset

'''
the dataset must be a pair of *.mid and *.wav files of the same name.
the audio file must be an exact sound of what would be, in response to the events in the midi file.
in this script, the midi file is converted into embeddings.
audio spectrogram is divided into frames.
in between those frames, there are midi frames in which midi states are stored.
for the midi events, we follow a state based approach rathen than event based.
'''

from config import SR,  N_MELS, HOP_LENGTH, HIDDEN_DIM, N_HEADS, N_LAYERS, BATCH_SIZE, START_EPOCH, LR, CONTEXT_WINDOW_SEC

class MidiAudioDataset(Dataset):
    def __init__(self, audio_path, midi_path, sr=22050, n_mels=128, hop_length=256):
        self.sr = sr
        self.n_mels = n_mels
        self.hop_length = hop_length
        
        y, _ = librosa.load(audio_path, sr=self.sr)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=n_mels, 
                                            hop_length=hop_length, n_fft=1024)
        self.mel = torch.FloatTensor(np.log1p(mel)).T
        
        pm = pretty_midi.PrettyMIDI(midi_path)
        num_frames = self.mel.shape[0]

        self.midi_data = torch.zeros((num_frames, 131))
        
        for instr in pm.instruments:
            for note in instr.notes:
                start_f = int(librosa.time_to_frames(note.start, sr=self.sr, hop_length=hop_length))
                end_f = int(librosa.time_to_frames(note.end, sr=self.sr, hop_length=hop_length))
                
                val = note.velocity / 127.0
                if start_f < num_frames:
                    self.midi_data[start_f:min(end_f, num_frames), note.pitch] = val
            
            for pb in instr.pitch_bends:
                f = int(librosa.time_to_frames(pb.time, sr=self.sr, hop_length=hop_length))
                if f < num_frames:
                    self.midi_data[f:, 128] = (pb.pitch + 8192) / 16384.0
            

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
        window = int(CONTEXT_WINDOW_SEC*SR/HOP_LENGTH) #this number determines the context length. right now, the context length is around 1 second.
        x_mel = self.mel[idx : idx + window]
        x_midi = self.midi_data[idx : idx + window]
        y_mel = self.mel[idx + 1 : idx + window + 1]
        return x_midi, x_mel, y_mel
