from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
import os
import uuid
from dotenv import load_dotenv

# Load variabel dari file .env
load_dotenv()

app = FastAPI()

# Konfigurasi CORS agar Next.js bisa memanggil API ini
app.add_middleware(
    CORSMiddleware,
    # allow_origins=[
    #     "http://localhost:3000", 
    #     "https://tahfidz-ai.vercel.app/" # Tambahkan domain Vercel Anda di sini
    # ],
    allow_origins=["*"], # Untuk pengembangan, ganti dengan domain spesifik di produksi
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inisialisasi Groq dengan API Key Anda
# Direkomendasikan simpan di .env dengan nama GROQ_API_KEY
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...), 
    x_api_key: str = Header(None) # Header keamanan custom
):
    # --- VALIDASI API KEY SEDERHANA ---
    # Jika Anda ingin menambah keamanan antar Next.js dan Python
    # if x_api_key != "RahasiaTahfidz2024":
    #     raise HTTPException(status_code=403, detail="Unauthorized")

    # 1. Simpan file sementara
    file_extension = os.path.splitext(file.filename)[1] or ".webm"
    temp_filename = f"temp_{uuid.uuid4()}{file_extension}"
    
    try:
        contents = await file.read()
        with open(temp_filename, "wb") as f:
            f.write(contents)

        # 2. Kirim ke Groq Cloud
        with open(temp_filename, "rb") as audio_file:
            # Menggunakan model whisper-large-v3-turbo (paling cepat & akurat)
            transcription = client.audio.transcriptions.create(
                file=(temp_filename, audio_file.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json",
                language="ar", # Paksa ke Bahasa Arab
            )

        # 3. Format data segments agar sesuai dengan frontend
        # Groq mengembalikan 'segments' yang berisi waktu start/end
        formatted_segments = []
        if hasattr(transcription, 'segments'):
            for seg in transcription.segments:
                formatted_segments.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip()
                })

        return {"segments": formatted_segments}

    except Exception as e:
        print(f"Error saat transkripsi: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # 4. Hapus file sementara agar storage VPS tidak penuh
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)