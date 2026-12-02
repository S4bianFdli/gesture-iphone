Gesture Reactions - versi Python dari fitur "Reactions" iPhone (FaceTime / video effects).

Gestur -> efek:
  jempol naik (1 tangan)        -> bubble jempol atas
  jempol turun (1 tangan)       -> bubble jempol bawah
  dua jempol naik (tahan)       -> kembang api
  dua jempol turun (tahan)      -> awan + hujan
  bentuk hati (dua tangan)      -> hati-hati melayang
  peace satu tangan             -> balon
  peace dua tangan              -> confetti
  jari metal / rock (index+kelingking) -> sinar laser

Cara pakai

Install:
  pip install opencv-python numpy mediapipe   (Python 3.9 - 3.13 OK)
  Model hand_landmarker.task (~8 MB) didownload otomatis saat pertama dijalankan.

Jalankan:
  python gesture_reactions.py            # webcam default
  python gesture_reactions.py --cam 1    # kalau webcam ada di index lain

Tombol: q = keluar, d = mode debug (skeleton + status tiap jari).
