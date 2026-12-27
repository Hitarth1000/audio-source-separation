import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from modelClasses import UNet


def load_model(model_path="models/l1_seed0.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("loaded", model_path, "on", device)
    return model, device

# Change this to any model you want, if you want to compare models
MODEL_PATH = "models/l1_seed0.pt"
model, device = load_model(MODEL_PATH)

def separate_audio(input_path, voice_path="voice.wav", music_path="music.wav"):
    y, sr = librosa.load(input_path, sr=8000, mono=True)
    y = np.clip(y, -1, 1)
    original_length = len(y)

    window = torch.hann_window(512)
    waveform = torch.tensor(y, dtype=torch.float32)
    spec = torch.stft(waveform, n_fft=512, window=window, return_complex=True)
    mag, phase = torch.abs(spec), torch.angle(spec)
    mag_in = mag[:256]
    T = mag_in.shape[1]

    TILE, HOP = 216, 108
    if T <= TILE:
        starts = [0]
    else:
        starts = list(range(0, T - TILE + 1, HOP))
        if starts[-1] != T - TILE:
            starts.append(T - TILE)

    mask_sum = torch.zeros_like(mag_in)
    weight_sum = torch.zeros(1, T)
    for start in starts:
        tile = mag_in[:, start:start + TILE]
        pad_time = TILE - tile.shape[1]
        if pad_time > 0:
            tile = F.pad(tile, (0, pad_time))
        with torch.no_grad():
            mask_tile = model(tile.unsqueeze(0).unsqueeze(0).to(device))[0, 0].cpu()
        if pad_time > 0:
            mask_tile = mask_tile[:, :TILE - pad_time]
        end = start + mask_tile.shape[1]
        mask_sum[:, start:end] += mask_tile
        weight_sum[:, start:end] += 1

    mask = mask_sum / weight_sum.clamp(min=1)

    voice_mag = torch.zeros_like(mag)
    voice_mag[:256] = mask * mag_in
    voice_spec = torch.polar(voice_mag, phase)
    voice = torch.istft(voice_spec, n_fft=512, window=window, length=original_length).numpy()

    # Music is whatever is left, so voice + music = your original input
    music = y - voice

    sf.write(voice_path, voice, 8000)
    sf.write(music_path, music, 8000)
    return voice_path, music_path

if __name__ == "__main__":
    input_path = input("Enter the path to your mixture file: ").strip()
    voice_path, music_path = separate_audio(input_path)
    print("wrote", voice_path, "and", music_path)