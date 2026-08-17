import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
from transformers import pipeline
import torch

# Initialize Whisper model for transcription
whisper_model = whisper.load_model("base")

# Initialize Pyannote pipeline for diarization
diari_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization@2.1",
    use_auth_token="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"
)

# Initialize Google's Gemma model for text correction
text_correction_pipe = pipeline("text-generation", model="google/gemma-2-2b-it")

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
    return result['segments']

def diarize_audio(audio_path):
    """Performs speaker diarization using pyannote.audio."""
    print("Performing diarization...")
    diarization_result = diari_pipeline(audio_path)
    
    segments = []
    for turn, _, speaker in diarization_result.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
    return segments

def match_transcription_with_diarization(transcription, diarization_segments):
    """Matches transcribed text with speaker diarization timestamps."""
    final_text = []
    for segment in transcription:
        start_time = segment['start']
        end_time = segment['end']
        text = segment['text']
        
        speaker = "Unknown"
        for diarized in diarization_segments:
            if diarized['start'] <= start_time <= diarized['end']:
                speaker = diarized['speaker']
                break
        
        final_text.append(f"Speaker {speaker}: {text}")
    
    return final_text

def correct_text(text_lines):
    """Uses Google's Gemma model to correct text errors."""
    corrected_text = []
    for line in text_lines:
        response = text_correction_pipe(line, max_length=100, do_sample=False)
        corrected_text.append(response[0]['generated_text'])  # Extract only the text
    return corrected_text


def save_to_txt(output_text, filename="output.txt"):
    """Saves the final formatted and corrected text to a .txt file."""
    corrected_text = correct_text(output_text)
    with open(filename, "w", encoding="utf-8") as f:
        for line in corrected_text:
            f.write(str(line) + "\n")  # Convert to string explicitly
    print(f"Transcription saved to {filename}")


def main():
    # Path to the input MP3 file
    mp3_path = "file.mp3"  # Replace with your MP3 file path
    
    # Convert MP3 to WAV
    wav_path = convert_to_wav(mp3_path)

    # Perform transcription
    transcription = transcribe_audio(wav_path)
    print(str(transcription))
    
    # Perform diarization
    diarization_segments = diarize_audio(wav_path)
    print(str(diarization_segments))
    
    # Match transcription with diarization
    formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
    
    # Save to text file
    save_to_txt(formatted_text)

if __name__ == "__main__":
    main()