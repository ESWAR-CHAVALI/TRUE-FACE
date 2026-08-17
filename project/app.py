#%%
import streamlit as st
import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from mtcnn import MTCNN
from transformers import pipeline
# import moviepy.editor as mp

def convert_to_wav(audio_file):
    """Converts an uploaded audio file to WAV format."""
    audio = AudioSegment.from_file(audio_file)
    wav_path = "temp_audio.wav"
    audio.export(wav_path, format="wav")
    return wav_path

# Load Models Once
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    diari_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization@2.1", use_auth_token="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")
    text_correction_pipe = pipeline("text-generation", model="google/gemma-2-2b-it")
    scam_classifier = pipeline("text-classification", model="openai-community/roberta-large-openai-detector")
    cnn_model = load_model('cnn_model.h5')
    detector = MTCNN()
    return whisper_model, diari_pipeline, text_correction_pipe, scam_classifier, cnn_model, detector

whisper_model, diari_pipeline, text_correction_pipe, scam_classifier, cnn_model, detector = load_models()

def transcribe_audio(audio_path):
    result = whisper_model.transcribe(audio_path)
    return result['text']

def diarize_audio(audio_path):
    diarization_result = diari_pipeline(audio_path)
    segments = [{"start": turn.start, "end": turn.end, "speaker": speaker} for turn, _, speaker in diarization_result.itertracks(yield_label=True)]
    return segments

def find_scam(conversation):
    result = scam_classifier(conversation)
    print(result)
    label = result[0]['score']
    is_scam = "Yes" if label < 0.90 else "No"
    return is_scam

def detect_and_crop_face(frame):
    results = detector.detect_faces(frame)
    if results:
        x, y, width, height = results[0]['box']
        face = frame[y:y+height, x:x+width]
        face = cv2.resize(face, (128, 128))
        return face
    return None

def preprocess_face(face):
    img_array = image.img_to_array(face)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    fake_count, real_count = 0, 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        face = detect_and_crop_face(frame)
        if face is not None:
            processed_face = preprocess_face(face)
            prediction = cnn_model.predict(processed_face)[0][0]
            print(prediction)
            fake_count += 1 if prediction > 0.5 else 0
            real_count += 1 if prediction <= 0.5 else 0
    print(fake_count, real_count)
    cap.release()
    return "Deepfake Detected 🚨" if fake_count < ((fake_count + real_count)*0.66) else "Real Video ✅"

def extract_audio_from_video(video_path):
    """Extracts audio from a video file and converts it to WAV format."""
    video = mp.VideoFileClip(video_path)
    audio_path = "extracted_audio.wav"
    video.audio.write_audiofile(audio_path)
    return audio_path

def transcribe_segments_audio(audio_file, segments, model):
    """
    Transcribes speaker segments from an audio file using Whisper.

    Parameters:
    - audio_file (str): Path to the audio file (.wav).
    - segments (list): List of dictionaries with 'start', 'end', and 'speaker' keys.
    - model_size (str): Whisper model size ('tiny', 'base', 'small', 'medium', 'large').

    Returns:
    - dict: Speaker-wise transcriptions.
    """
    # Load the full audio file
    audio = AudioSegment.from_wav(audio_file)

    # Store transcriptions
    speaker_transcriptions = []

    # Process each speaker segment
    for seg in segments:
        start_ms = int(seg["start"] * 1000)  # Convert to milliseconds
        end_ms = int(seg["end"] * 1000)

        # Extract segment
        segment_audio = audio[start_ms:end_ms]

        # Save temporary segment
        segment_file = "temp_segment.wav"
        segment_audio.export(segment_file, format="wav")

        # Transcribe using Whisper
        result = model.transcribe(segment_file)
        transcription = result["text"].strip()

        # Store transcription
        speaker_transcriptions.append(seg["speaker"]+" : "+transcription)
        # speaker_id = seg["speaker"]
        # if speaker_id not in speaker_transcriptions:
        #     speaker_transcriptions[speaker_id] = []
        
        # speaker_transcriptions[speaker_id].append(transcription)

        # Remove temporary file
        os.remove(segment_file)

    return speaker_transcriptions


# Streamlit UI
st.image("logo.png", width=150)
st.title("TrueFace")
st.header("Scam & Deepfake Detection System")
option = st.sidebar.selectbox("Choose Detection Type", ["Audio Scam Detection", "Deepfake Video Detection", "Both (Audio & Video)"])

if option == "Audio Scam Detection":
    uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3"])
    if uploaded_file:
        wav_path = convert_to_wav(uploaded_file)
        transcription = transcribe_audio(wav_path)
        diarization_segments = diarize_audio(wav_path)
        segments_transcription = transcribe_segments_audio(wav_path, diarization_segments, whisper_model)

        # formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
        final_text = "<br>".join(segments_transcription)
        prompt = "Please find is the below conversation is a scam or not. "
        is_scam = find_scam(prompt+final_text)
        st.subheader("Transcription:")
        st.markdown(final_text, unsafe_allow_html=True)
        st.subheader("Scam Detection Result:")
        st.write(f"Is this a scam? **{is_scam}**")

elif option == "Deepfake Video Detection":
    uploaded_video = st.file_uploader("Upload a video file", type=["mp4", "avi"])
    if uploaded_video:
        video_path = "uploaded_video.mp4"
        with open(video_path, "wb") as f:
            f.write(uploaded_video.read())
        result = predict_video(video_path)
        st.subheader("Deepfake Detection Result:")
        st.write(result)

elif option == "Both (Audio & Video)":
    uploaded_video = st.file_uploader("Upload a video file with audio", type=["mp4", "avi"])
    if uploaded_video:
        video_path = "uploaded_video.mp4"
        with open(video_path, "wb") as f:
            f.write(uploaded_video.read())
        audio_path = extract_audio_from_video(video_path)
        wav_path = convert_to_wav(audio_path)
        transcription = transcribe_audio(wav_path)
        diarization_segments = diarize_audio(wav_path)
        segments_transcription = transcribe_segments_audio(wav_path, diarization_segments, whisper_model)

        # formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
        final_text = "<br>".join(segments_transcription)
        is_scam = find_scam(final_text)
        st.subheader("Transcription:")
        st.markdown(final_text, unsafe_allow_html=True)
        st.subheader("Scam Detection Result:")
        st.write(f"Is this a scam? **{is_scam}**")
        result = predict_video(video_path)
        st.subheader("Deepfake Detection Result:")
        st.write(result)

# %%
