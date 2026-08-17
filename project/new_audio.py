import os
from speech_recognition import Recognizer,Audiofile 
from pyannote.audio import Pipeline

def transcribe_audio(audio_file_path):
    """Transcribe audio using the SpeechRecognition library."""
    recognizer = Recognizer()
    with AudioFile(audio_file_path) as source:
        audio_data = recognizer.record(source)
    
    try:
        transcription = recognizer.recognize_google(audio_data)
        return transcription
    except Exception as e:
        return f"Error during transcription: {e}"

def diarize_audio(audio_file_path):
    """Perform speaker diarization using pyannote.audio."""
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token="YOUR_HUGGINGFACE_TOKEN")
        diarization = pipeline(audio_file_path)
        
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        return speaker_segments
    except Exception as e:
        return f"Error during diarization: {e}"

if __name__ == "__main__":
    # Path to the audio file
    audio_file = "path/to/your/audio/file.wav"

    if not os.path.exists(audio_file):
        print("Audio file does not exist. Please provide a valid path.")
    else:
        # Transcribe the audio
        print("Transcribing audio...")
        transcription = transcribe_audio(audio_file)
        print("Transcription:")
        print(transcription)

        # Perform diarization
        print("Performing speaker diarization...")
        diarization_results = diarize_audio(audio_file)
        print("Diarization Results:")
        print(diarization_results)
