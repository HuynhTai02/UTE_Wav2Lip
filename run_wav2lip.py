import os
import cv2
import time
import torch
import random
import numpy as np
from tqdm import tqdm
import subprocess
import platform

# Wav2Lip repo modules (giữ nguyên đường dẫn như repo gốc)
import audio
import face_detection
from models import Wav2Lip

# ---- Cấu hình reproducibility (không bắt buộc) ----
torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
random.seed(0)
np.random.seed(0)

# ---- Cấu hình chung ----
mel_step_size = 16
device = 'cpu'  # đổi sang 'cuda' nếu có GPU
print(f'Using {device} for inference.')

# ---- Wav2Lip model loader ----
def load_model(path, device):
    model = Wav2Lip()
    print(f"Load checkpoint from: {path}")
    checkpoint = torch.load(path, map_location=device)
    s = checkpoint["state_dict"]
    new_s = {k.replace('module.', ''): v for k, v in s.items()}
    model.load_state_dict(new_s)
    model = model.to(device)
    return model.eval()

checkpoint_path = 'checkpoints/wav2lip.pth'  # đổi path nếu cần
model = load_model(checkpoint_path, device)
print("Model loaded")

# ---- Các tiện ích xử lý khuôn mặt/khung hình ----
def get_smoothened_boxes(boxes, T):
    for i in range(len(boxes)):
        window = boxes[max(0, i - 0): i + T] if i + T <= len(boxes) else boxes[len(boxes) - T:]
        boxes[i] = np.mean(window, axis=0)
    return boxes

def face_detect(images, args):
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
                                            flip_input=False, device=device)

    batch_size = args['face_det_batch_size']
    predictions = []
    for i in tqdm(range(0, len(images), batch_size)):
        predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))

    results = []
    pady1, pady2, padx1, padx2 = args['pads']
    for rect, image in zip(predictions, images):
        if rect is None:
            cv2.imwrite('temp/faulty_frame.jpg', image)
        else:
            y1 = max(0, rect[1] - pady1)
            y2 = min(image.shape[0], rect[3] + pady2)
            x1 = max(0, rect[0] - padx1)
            x2 = min(image.shape[1], rect[2] + padx2)
            results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args['nosmooth']:
        boxes = get_smoothened_boxes(boxes, T=5)

    results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)]
               for image, (x1, y1, x2, y2) in zip(images, boxes)]

    del detector
    return results

def datagen(frames, mels, args):
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if args['box'][0] == -1:
        if not args['static']:
            face_det_results = face_detect(frames, args)
        else:
            face_det_results = face_detect([frames[0]], args)
    else:
        print('Using the specified bounding box instead of face detection...')
        y1, y2, x1, x2 = args['box']
        face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in frames]

    for i, m in enumerate(mels):
        idx = 0 if args['static'] else i % len(frames)
        frame_to_save = frames[idx].copy()
        face, coords = face_det_results[idx].copy()

        face = cv2.resize(face, (args['img_size'], args['img_size']))

        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)

        if len(img_batch) >= args['wav2lip_batch_size']:
            img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

            img_masked = img_batch.copy()
            img_masked[:, args['img_size'] // 2:] = 0

            img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
            mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

            yield img_batch, mel_batch, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if len(img_batch) > 0:
        img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

        img_masked = img_batch.copy()
        img_masked[:, args['img_size'] // 2:] = 0

        img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
        mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

        yield img_batch, mel_batch, frame_batch, coords_batch

# ---- Pipeline chính chỉ với Wav2Lip ----
def main(face_file, audio_file):
    outfile = 'results/result_voice.mp4'
    os.makedirs('results', exist_ok=True)
    os.makedirs('temp', exist_ok=True)

    # Cấu hình cơ bản
    args = {
        'face': face_file,
        'audio': audio_file,
        'outfile': outfile,
        'static': False,           # True nếu đầu vào là ảnh
        'fps': 25.,
        'pads': [0, 10, 0, 0],
        'face_det_batch_size': 4,
        'wav2lip_batch_size': 4,
        'resize_factor': 1,
        'crop': [0, -1, 0, -1],
        'box': [-1, -1, -1, -1],   # cung cấp bbox để bỏ qua face detector
        'rotate': False,
        'nosmooth': False,
        'img_size': 96
    }

    # Nếu input là ảnh -> static = True
    if os.path.isfile(args['face']) and args['face'].split('.')[-1].lower() in ['jpg', 'png', 'jpeg']:
        args['static'] = True

    # Chuẩn hóa audio: nếu không phải .wav, chuyển tạm sang wav
    if not args['audio'].endswith('.wav'):
        print('Extracting raw audio...')
        command = f'ffmpeg -y -i "{args["audio"]}" -ar 16000 -ac 1 temp/temp.wav'
        subprocess.call(command, shell=True)
        args['audio'] = 'temp/temp.wav'

    # Mel-spectrogram cho audio
    wav = audio.load_wav(args['audio'], 16000)
    mel = audio.melspectrogram(wav)
    print('Mel shape:', mel.shape)
    if np.isnan(mel.reshape(-1)).sum() > 0:
        raise ValueError('Mel contains NaN! Try adding small epsilon noise to the wav or check your audio file.')

    # Cắt mel thành các "mel_chunks" theo độ dài khung hình
    mel_chunks = []
    mel_idx_multiplier = 80. / args['fps']
    i = 0
    while True:
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > mel.shape[1]:
            mel_chunks.append(mel[:, -mel_step_size:])
            break
        mel_chunks.append(mel[:, start_idx: start_idx + mel_step_size])
        i += 1

    print(f"Length of mel chunks: {len(mel_chunks)}")

    # Đọc toàn bộ khung hình từ video
    full_frames = []
    if args['static']:
        # Nếu là ảnh, nhân bản khung theo số mel_chunks
        frame = cv2.imread(args['face'])
        if args['resize_factor'] > 1:
            frame = cv2.resize(frame,
                               (frame.shape[1] // args['resize_factor'], frame.shape[0] // args['resize_factor']))
        y1, y2, x1, x2 = args['crop']
        if x2 == -1: x2 = frame.shape[1]
        if y2 == -1: y2 = frame.shape[0]
        frame = frame[y1:y2, x1:x2]
        full_frames = [frame] * len(mel_chunks)
        fps = args['fps']
    else:
        video_stream = cv2.VideoCapture(args['face'])
        fps = video_stream.get(cv2.CAP_PROP_FPS) or args['fps']
        while True:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break

            if args['resize_factor'] > 1:
                frame = cv2.resize(frame,
                                   (frame.shape[1] // args['resize_factor'], frame.shape[0] // args['resize_factor']))
            if args['rotate']:
                frame = cv2.rotate(frame, cv2.cv2.ROTATE_90_CLOCKWISE)

            y1, y2, x1, x2 = args['crop']
            if x2 == -1: x2 = frame.shape[1]
            if y2 == -1: y2 = frame.shape[0]
            frame = frame[y1:y2, x1:x2]
            full_frames.append(frame)

        # Cắt/truncate khung để khớp số mel_chunks
        full_frames = full_frames[:len(mel_chunks)]

    # Sinh khung miệng bằng Wav2Lip
    batch_size = args['wav2lip_batch_size']
    gen = datagen(full_frames.copy(), mel_chunks, args)

    print(f'Using {device} for inference.')
    out = None
    for i, (img_batch, mel_batch, frames, coords) in enumerate(
            tqdm(gen, total=int(np.ceil(float(len(mel_chunks)) / batch_size)))):
        if i == 0:
            frame_h, frame_w = full_frames[0].shape[:-1]
            out = cv2.VideoWriter('temp/result.avi',
                                  cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))

        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_batch, img_batch)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

        for p, f, c in zip(pred, frames, coords):
            y1, y2, x1, x2 = c
            p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
            f[y1:y2, x1:x2] = p
            out.write(f)

    if out is not None:
        out.release()

    # Ghép audio vào video kết quả
    command = f'ffmpeg -y -i "{args["audio"]}" -i temp/result.avi -strict -2 -q:v 1 "{args["outfile"]}"'
    subprocess.call(command, shell=platform.system() != 'Windows')

    return args['outfile']

# ---- Gradio UI (2 input: Video/Image + Audio) ----
import gradio as gr

iface = gr.Interface(
    fn=lambda face, audio_file: main(face, audio_file),
    inputs=[
        gr.Video(label="Face Video/Image"),   # có thể up video hoặc ảnh
        gr.File(label="Audio File"),          # nhận .wav hoặc file audio khác (sẽ convert)
    ],
    outputs=[
        gr.Video(label='Output Video')
    ],
    title="Wav2Lip Inference (Minimal)"
)

if __name__ == "__main__":
    iface.launch()