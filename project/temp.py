import whisper

# Load the Whisper model
model = whisper.load_model("base")  # You can also choose 'small', 'medium', 'large', etc.

# Load the audio file
audio_path = "Adfile.mp3"  # Replace with your audio file path

# Transcribe the audio
result = model.transcribe(audio_path)

# Print the transcription
print("Transcription: ", result['text'])

