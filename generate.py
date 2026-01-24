import torch
import numpy as np
import librosa
import pretty_midi
import soundfile as sf
import scipy.ndimage
# F is needed for the custom attention in your train.py model
import torch.nn.functional as F 
from train import MidiAudioTransformer, SR, N_MELS, HOP_LENGTH, HIDDEN_DIM, N_HEADS, N_LAYERS, DEVICE, CONTEXT_WINDOW_SEC
from tqdm import tqdm

def enhance_spectrogram(mel_spec, upscale_factor=4, sigma_v=1.0, n_smooth = 1):
    # increases resolution and adds a bit blur to reduce glitchyness
    enhanced = scipy.ndimage.zoom(mel_spec, (upscale_factor, 1), order=3)
    for i in range(n_smooth):

        enhanced = scipy.ndimage.gaussian_filter(enhanced, sigma=(sigma_v, 0.5)) 
    return enhanced

def generate_audio(midi_path, model_path, output_path, upscale=1):

    model = MidiAudioTransformer(N_MELS, HIDDEN_DIM, N_HEADS, N_LAYERS).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    pm = pretty_midi.PrettyMIDI(midi_path)
    duration = pm.get_end_time()
    num_frames = int(librosa.time_to_frames(duration, sr=SR, hop_length=HOP_LENGTH))
    
    midi_data = torch.zeros((1, num_frames, 131)).to(DEVICE)
    
    for instr in pm.instruments:
        for note in instr.notes:
            start_f = int(librosa.time_to_frames(note.start, sr=SR, hop_length=HOP_LENGTH))
            end_f = int(librosa.time_to_frames(note.end, sr=SR, hop_length=HOP_LENGTH))
            if start_f < num_frames:
                midi_data[0, start_f:min(end_f, num_frames), note.pitch] = note.velocity / 127.0
        
        for pb in instr.pitch_bends:
            f = int(librosa.time_to_frames(pb.time, sr=SR, hop_length=HOP_LENGTH))
            if f < num_frames:
                midi_data[0, f:, 128] = (pb.pitch + 8192) / 16384.0
                
        for cc in instr.control_changes:
            f = int(librosa.time_to_frames(cc.time, sr=SR, hop_length=HOP_LENGTH))
            if f < num_frames:
                if cc.number == 11:
                    midi_data[0, f:, 129] = cc.value / 127.0
                elif cc.number == 64:
                    midi_data[0, f:, 130] = cc.value / 127.0

    generated_mel = torch.zeros((1, num_frames, N_MELS)).to(DEVICE)
    
    # MOMENTUM PARAMETER: 0.1 - 0.3 helps kill the 40Hz jitter
    momentum = 0.2 
    
    with torch.no_grad():
        WINDOW = int(CONTEXT_WINDOW_SEC * SR / HOP_LENGTH) # ~86 frames
        for t in tqdm(range(num_frames - 1), desc="Generating"):
            start_idx = max(0, t - WINDOW)
            
            midi_slice = midi_data[:, start_idx:t+1, :]
            mel_slice = generated_mel[:, start_idx:t+1, :]
            
            # --- IMPROVEMENT 1: DITHERING ---
            # Injecting tiny noise into the memory prevents the 85-frame resonance
            if t > 0:
                mel_slice = mel_slice + (torch.randn_like(mel_slice) * 0.005)

            prediction = model(midi_slice, mel_slice)
            raw_pred = prediction[0, -1, :]
            
            # --- IMPROVEMENT 2: TEMPORAL MOMENTUM ---
            # Blend the new frame with the previous one to enforce smoothness
            if t > 0:
                pred_frame = (momentum * generated_mel[0, t, :]) + ((1 - momentum) * raw_pred)
            else:
                pred_frame = raw_pred

            pred_frame = torch.clamp(pred_frame, min=0.0, max=12.0)
            pred_frame = torch.nan_to_num(pred_frame, nan=0.0)
            generated_mel[0, t+1, :] = pred_frame

    # Post-Processing
    print("Refining Frequency Resolution...")
    mel_np = torch.expm1(generated_mel[0]).cpu().numpy().T
    
    if upscale != 1:
        # Note: Reduced sigma_v here because the model should be cleaner now
        mel_enhanced = enhance_spectrogram(mel_np, upscale_factor=upscale, sigma_v=0.5)
        print("Reconstructing with High-Res Frequency...")
    else:
        mel_enhanced = mel_np
        print("Reconstructing...")
    
    S = librosa.feature.inverse.mel_to_stft(
        mel_enhanced, sr=SR, n_fft=1024, fmin=0.0, fmax=SR/2.0
    )
    
    y_out = librosa.griffinlim(S, hop_length=HOP_LENGTH, n_iter=150, momentum=0.99)
    y_out = librosa.util.normalize(y_out)
    sf.write(output_path, y_out, SR)
    print(f"Saved audio to {output_path}")

if __name__ == "__main__":
    generate_audio("midi/validation_vsl.mid", "model.pth", "audio/validation_vsl.wav", upscale=3)
