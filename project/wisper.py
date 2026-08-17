import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment

# Initialize Whisper model for transcription
whisper_model = whisper.load_model("base")

# Initialize Pyannote pipeline for diarization
# Note: Replace 'your_huggingface_token' with your actual Hugging Face token.
diari_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization@2.1",
    use_auth_token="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"
)

def convert_to_wav(mp3_path):
    """Converts an MP3 file to WAV format."""
    print("Converting MP3 to WAV...")
    audio = AudioSegment.from_mp3(mp3_path)
    wav_path = mp3_path.replace(".mp3", ".wav")
    audio.export(wav_path, format="wav")
    return wav_path

def transcribe_audio(audio_path):
    """Transcribes audio using Whisper."""
    print("Transcribing audio...")
    result = whisper_model.transcribe(audio_path)
    return result['text']

def diarize_audio(audio_path):
    """Performs speaker diarization using pyannote.audio."""
    print("Performing diarization...")
    diarization_result = diari_pipeline("file.wav")

    segments = []
    for turn, _, speaker in diarization_result.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
    return segments

def main():
    # Path to the input MP3 file
    mp3_path = "file.mp3"  # Replace with your MP3 file path
    # Convert MP3 to WAV
    wav_path = convert_to_wav(mp3_path)

    # Perform transcription
    transcription = transcribe_audio("file.wav")
    print("\nTranscription:")
    print(transcription)

    print(f"Type of diari_pipeline: {type(diari_pipeline)}")


    # Perform diarization
    diarization_segments = diarize_audio("file.wav")
    print("\nDiarization:")
    for segment in diarization_segments:
        print(f"Speaker {segment['speaker']} spoke from {segment['start']:.2f}s to {segment['end']:.2f}s.")

if __name__ == "__main__":
    main()
