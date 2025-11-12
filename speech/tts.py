import threading
import queue
import time
import sys
import importlib

# Delay pyttsx3 initialization to the worker thread (Windows SAPI can require
# COM objects to be created and used on the same thread).
try:
    importlib.import_module('pyttsx3')  # presence check only
    _use_pyttsx3 = True
except Exception:
    _use_pyttsx3 = False

_queue: "queue.Queue[str]" = queue.Queue()
_worker_started = False
_worker_lock = threading.Lock()


def _tts_worker() -> None:
    engine = None
    if _use_pyttsx3:
        try:
            import pyttsx3
            if sys.platform.startswith('win'):
                engine = pyttsx3.init('sapi5')
            else:
                engine = pyttsx3.init()
            engine.setProperty('rate', 180)
            engine.setProperty('volume', 1.0)
            print("[TTS] Using pyttsx3 backend")
        except Exception as e:
            print(f"[TTS] pyttsx3 init failed: {e}")
            engine = None
    while True:
        try:
            text = _queue.get()
        except Exception:
            # Should not happen normally; slight backoff
            time.sleep(0.05)
            continue
        if text is None:  # type: ignore
            break
        if not text:
            continue
        if engine is not None:
            try:
                engine.say(text)
                engine.runAndWait()
                print(f"[TTS] Spoke: {text}")
                continue
            except Exception as e:
                print(f"[TTS] pyttsx3 error: {e}")
        # Fallback to gTTS if offline engine fails or unavailable
        try:
            from gtts import gTTS
            from playsound import playsound
            import os

            filename = f"output_{int(time.time())}.mp3"
            tts = gTTS(text=text, lang='en')
            tts.save(filename)
            time.sleep(0.05)
            playsound(filename)
            time.sleep(0.05)
            try:
                os.remove(filename)
            except Exception:
                pass
            print(f"[TTS] gTTS spoke: {text}")
        except Exception as e:
            print(f"[TTS] gTTS/playsound error: {str(e)}")


def _ensure_worker() -> None:
    global _worker_started
    if _worker_started:
        return
    with _worker_lock:
        if _worker_started:
            return
        t = threading.Thread(target=_tts_worker, daemon=True)
        t.start()
        _worker_started = True


def speak(text: str) -> None:
    """Enqueue text for speech. A background worker plays them sequentially."""
    if not text:
        return
    _ensure_worker()
    _queue.put(text)


def clear_queue() -> None:
    """Remove any pending utterances to stop future speeches quickly."""
    try:
        while True:
            _queue.get_nowait()
    except Exception:
        # queue.Empty or other transient error; safe to ignore
        pass