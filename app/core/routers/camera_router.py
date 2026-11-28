"""
Маршрутизатор для трансляции видео с камеры и детекции лиц.
Поддерживает:
- Jetson + WebRTC (приоритет)
- OpenCV + MJPEG (fallback)
- Эндпоинт /detect — детекция лиц с возвратом JSON
"""
import gc
import glob
import logging
import os
import re
import threading
import time
from datetime import datetime
from typing import Optional, List, Any

import cv2
import faiss
import numpy as np
from fastapi import APIRouter, Request, Response, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config.config import settings
# === Импорты для face_analysis ===
from app.core.face_analysis.core import get_pipeline
from app.integration.integration_adapter import PeriodicFacesDataSender
from app.core.meeting_manager import MeetingManager

# === URL для LLM-модуля (должен быть определён ДО использования) ===
LLM_ENDPOINT_URL: str = f"http://{settings.LLM_MODULE_HOST}:{settings.LLM_MODULE_PORT}/image_detect"

# Настройка логгера
logger = logging.getLogger("MBB_logger")

# Глобальные переменные
USE_JETSON_CAMERA = False
output_stream: Optional['jetson_utils.videoOutput'] = None
camera_source: Optional['jetson_utils.videoSource'] = None
stream_thread: Optional[threading.Thread] = None

# Блокировка и VideoCapture для OpenCV
lock = threading.Lock()
face_lock = threading.RLock()  # Для защиты face_app, faiss_index, db_names_local
cam_lock = threading.Lock()  # Для защиты camera_source.Capture() из MJPEG и WebRTC
cap = None
cap_register = None  # Отдельная камера для регистрации
camera_initialized = False
face_app = None  # Модель face_analysis
faiss_index = None

# --- Попытка импорта jetson_utils ---
try:
    import jetson_utils
    USE_JETSON_CAMERA = True
except ImportError:
    logger.warning("Module jetson_utils not found. Using OpenCV fallback.")

# --- Ленивая инициализация шаблонов ---
_templates: Optional[Jinja2Templates] = None


# Загрузка базы эмбеддингов
db_names_local = []
db_embeddings_local = []

def update_embeddings():
    global db_names_local
    global db_embeddings_local
    global face_app, faiss_index

    logger.info("=====LOADING EMBEDDING DATABASE====")
    # Очищаем перед загрузкой, чтобы не дублировать
    db_names_local.clear()
    db_embeddings_local.clear()

    for file in sorted(glob.glob(f"{settings.EMBEDDINGS_DIR}/*.npy")):
        name = os.path.basename(file).replace(".npy", "")
        logger.info(f"=====>{name}")
        embedding = np.load(file)
        db_names_local.append(name)
        db_embeddings_local.append(embedding)
    logger.info(f"=====COMPLETE: {len(db_names_local)} embeddings loaded=====")

    # Инициализация модели распознавания лиц (ВНЕ face_lock — модель грузится долго)
    try:
        face_app = get_pipeline()
        logger.info("Face analysis pipeline initialized")
    except Exception as e:
        logger.error(f"Failed to initialize face analysis model: {e}")

    # Создание FAISS индекса (защищено face_lock — быстрая операция)
    with face_lock:
        if db_embeddings_local:
            dim = db_embeddings_local[0].shape[0]
            faiss_index = faiss.IndexFlatIP(dim)
            faiss_index.add(np.array(db_embeddings_local).astype('float32'))
            logger.info(f"FAISS index created with {len(db_embeddings_local)} vectors")
        else:
            logger.warning("No embeddings found in 'embeddings/' directory.")
            faiss_index = None

def get_templates() -> Jinja2Templates:
    """
    Ленивая инициализация Jinja2Templates.
    Очищает кэш, чтобы избежать ошибок вроде 'unhashable type: dict'.
    """
    global _templates
    if _templates is None:
        doc_root = settings.CAMERA_DOC_ROOT
        if not doc_root:
            raise RuntimeError("CAMERA_DOC_ROOT is not set in settings")
        if not os.path.exists(doc_root):
            raise RuntimeError(f"Template directory does not exist: {doc_root}")

        _templates = Jinja2Templates(directory=doc_root)

        if hasattr(_templates.env, "cache") and _templates.env.cache is not None:
            _templates.env.cache.clear()
            logger.debug("Jinja2 template cache cleared to prevent 'unhashable type' error")

        logger.info(f"Templates initialized: {doc_root}")
    return _templates


# === Pydantic модели для ответа ===
class FaceDetection(BaseModel):
    bbox: List[int]  # [x1, y1, x2, y2]
    name: str
    age: Optional[int] = None
    sex: Optional[str] = None
    confidence: float

    def to_dict(self):
        return self.model_dump()


class DetectionResponse(BaseModel):
    timestamp: str
    faces: List[FaceDetection]
    success: bool


class RegisterFaceRequest(BaseModel):
    username: str


# --- Инициализация роутера ---
router = APIRouter(tags=["camera"])


def init_camera(register: bool = False) -> None:
    """Ленивая инициализация OpenCV камеры.
    
    :param register: если True, инициализирует отдельную камеру для регистрации
    """
    if USE_JETSON_CAMERA:
        return
    
    # Определяем, какую камеру инициализировать
    if register:
        global cap_register
        if cap_register is not None and cap_register.isOpened():
            return
    else:
        global cap
        if cap is not None and cap.isOpened():
            return
    
    # Пробуем несколько бэкендов для максимальной совместимости
    backends = [
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_MSMF, "MSMF"),
        (cv2.CAP_ANY, "ANY"),
    ]
    
    for backend, name in backends:
        try:
            new_cap = cv2.VideoCapture(0, backend)
            new_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            new_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            new_cap.set(cv2.CAP_PROP_FPS, 15)
            
            # Пробуем захватить кадр
            ret, test_frame = new_cap.read()
            
            if ret and test_frame is not None:
                logger.info(f"OpenCV camera initialized ({name})")
                
                # Сохраняем в нужную глобальную переменную
                if register:
                    cap_register = new_cap
                else:
                    cap = new_cap
                return
            else:
                new_cap.release()
                logger.debug(f"Backend {name} failed, trying next...")
        except Exception as e:
            logger.debug(f"Backend {name} error: {e}")
            continue
    
    logger.error("Failed to open camera via any OpenCV backend")


def get_frame() -> Optional[bytes]:
    """Захватывает кадр из буфера (безопасно для многопоточности)."""
    global cap, camera_source

    # === Jetson ===
    if USE_JETSON_CAMERA:
        if camera_source is None:
            logger.warning("Jetson camera_source not initialized, skipping frame")
            return None

        try:
            with cam_lock:
                img = camera_source.Capture(timeout=500)
            if img is None:
                return None
            # Быстрое преобразование без flip и putText
            frame = jetson_utils.cudaToNumpy(img)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            # Уменьшаем разрешение для MJPEG (быстрее кодирование)
            frame = cv2.resize(frame, (480, 360))
        except Exception as e:
            logger.error(f"Jetson frame capture failed: {e}")
            return None
    # === OpenCV ===
    else:
        # Используем буфер, обновлённый потоком capture_thread
        with face_buffer["lock"]:
            frame = face_buffer["frame"].copy() if face_buffer["frame"] is not None else None
            if frame is None:
                logger.warning("Frame not available in face_buffer")
                return None

    # Кодируем в JPEG (быстро, без дополнительных операций)
    success, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return jpg.tobytes() if success else None


def get_faces_json() -> tuple[list[Any], bool]:
    global cap, camera_source, face_app, faiss_index

    # Проверяем face_app (чтение атомарно в Python через GIL)
    if face_app is None:
        logger.error("Face analysis model not initialized")
        return [], False

    # === Захват кадра: jetson_utils или OpenCV ===
    frame = None
    capture_start = time.time()

    if USE_JETSON_CAMERA:
        # Используем общий camera_source из run_jetson_stream()
        if camera_source is None:
            logger.warning("camera_source not ready, skipping")
            return [], False

        try:
            with cam_lock:
                img = camera_source.Capture(timeout=500)
            capture_ms = (time.time() - capture_start) * 1000
            if img is not None:
                frame = jetson_utils.cudaToNumpy(img)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                logger.debug(f"Captured Jetson frame in {capture_ms:.0f}ms")
        except Exception as e:
            logger.warning(f"Failed to capture via jetson_utils: {e}")
    else:
        # Fallback: OpenCV — используем буфер от capture_thread_func
        with face_buffer["lock"]:
            frame = face_buffer["frame"].copy() if face_buffer["frame"] is not None else None
            capture_ms = (time.time() - capture_start) * 1000
            if frame is None:
                logger.warning("Frame not available in face_buffer")
            else:
                logger.debug(f"Captured OpenCV frame from buffer in {capture_ms:.0f}ms")

    if frame is None:
        logger.warning("Failed to capture frame from any source")
        return [], False

    # === Обработка кадра (одинаково для обоих источников) ===
    small_frame = cv2.resize(frame, (640, 480))
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Детекция лиц — face_app не thread-safe, берём блокировку
    detect_start = time.time()
    with face_lock:
        faces = face_app.get(rgb_frame)
    detect_ms = (time.time() - detect_start) * 1000

    if not faces:
        logger.debug(f"No faces detected in {detect_ms:.0f}ms")
        return [], True

    # Подготовка данных для MeetingManager
    detected_faces = []
    h_ratio = frame.shape[0] / 480
    w_ratio = frame.shape[1] / 640

    for face in faces:
        bbox = face.bbox.astype(int)
        query_emb = face.normed_embedding.reshape(1, -1).astype('float32')

        detected_faces.append({
            "embedding": query_emb,
            "bbox": bbox.tolist(),
            "confidence": float(face.get("confidence", 0.0)),
            "age": face.get("age"),
            "sex": face.sex
        })

    # Логирование обнаруженных лиц
    logger.info(
        f"Faces detected: {len(faces)} in {detect_ms:.0f}ms | "
        f"frame: {frame.shape[1]}x{frame.shape[0]}"
    )

    # Обработка через MeetingManager
    processed_faces = meeting_manager.process_faces(detected_faces)

    # Распознавание и формирование результатов
    detections = []

    for processed_face in processed_faces:
        bbox_orig = [
            int(processed_face["bbox"][0] * w_ratio),
            int(processed_face["bbox"][1] * h_ratio),
            int(processed_face["bbox"][2] * w_ratio),
            int(processed_face["bbox"][3] * h_ratio)
        ]

        face_name = processed_face.get("face_name") or "Unknown"
        face_uuid = processed_face.get("face_uuid")
        face_type = processed_face.get("face_type")
        is_first = processed_face.get("is_first_meeting", False)
        meeting_msg = processed_face.get("meeting_message", "")

        logger.info(
            f"  Face: name={face_name}, type={face_type}, uuid={face_uuid[:8] if face_uuid else 'N/A'}, "
            f"first_meeting={is_first}, confidence={processed_face.get('confidence', 0):.2f}"
        )
        if meeting_msg:
            logger.debug(f"  Meeting: {meeting_msg}")

        detections.append(FaceDetection(
            bbox=bbox_orig,
            name=face_name,
            age=processed_face.get("age"),
            sex=processed_face.get("sex"),
            confidence=processed_face.get("confidence", 0.0)
        ))

    return detections, True


# === Глобальный буфер кадра для MJPEG ===
mjpeg_buffer = {
    "frame": None,
    "timestamp": 0,
    "lock": threading.Lock()
}

# === Буфер для get_faces_json (отдельный поток захвата) ===
face_buffer = {
    "frame": None,
    "timestamp": 0,
    "lock": threading.Lock()
}


def generate_mjpeg_stream():
    """Генератор MJPEG-потока. Использует общий буфер кадра."""
    last_frame_id = None
    while True:
        with mjpeg_buffer["lock"]:
            if mjpeg_buffer["frame"] is None:
                time.sleep(0.1)
                continue
            frame = mjpeg_buffer["frame"]
            frame_id = mjpeg_buffer["timestamp"]
            # Очищаем старый кадр сразу после получения
            if last_frame_id is not None:
                mjpeg_buffer["frame"] = None
            last_frame_id = frame_id

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame + b'\r\n'
        )
        time.sleep(0.2)  # ~5 FPS вместо 20


def update_mjpeg_buffer():
    """Фоновый поток: обновляет буфер кадра для всех MJPEG клиентов."""
    frame_count = 0
    while True:
        frame_bytes = get_frame()
        if frame_bytes is not None:
            with mjpeg_buffer["lock"]:
                mjpeg_buffer["frame"] = frame_bytes
                mjpeg_buffer["timestamp"] = time.time()
        frame_count += 1
        # Принудительная сборка мусора каждые 100 кадров
        if frame_count % 100 == 0:
            gc.collect()
        time.sleep(0.2)  # ~5 FPS


def capture_thread_func():
    """Фоновый поток: захватывает кадры и обновляет face_buffer.
    
    Единственный поток, который вызывает cap.read() — безопасно для многопоточности.
    """
    global cap
    
    while True:
        try:
            init_camera()
            with cam_lock:
                if cap is None or not cap.isOpened():
                    time.sleep(0.2)
                    continue
                ret, img = cap.read()
            
            if not ret or img is None:
                time.sleep(0.1)
                continue
            
            # Уменьшаем разрешение для MJPEG
            frame = cv2.resize(img, (480, 360))
            
            # Обновляем буфер
            with face_buffer["lock"]:
                face_buffer["frame"] = frame
                face_buffer["timestamp"] = time.time()
        except Exception as e:
            logger.error(f"capture_thread_func error: {e}")
            time.sleep(0.5)


@router.on_event("startup")
async def startup_event() -> None:
    """Инициализация модели face_analysis и запуск потока (Jetson или OpenCV)."""
    global stream_thread

    update_embeddings()
    
    # Запускаем поток захвата кадров (только для OpenCV)
    if not USE_JETSON_CAMERA:
        capture_thread = threading.Thread(target=capture_thread_func, daemon=True)
        capture_thread.start()
        logger.info("Capture thread started")

    # Запускаем фоновый поток для обновления MJPEG буфера
    mjpeg_thread = threading.Thread(target=update_mjpeg_buffer, daemon=True)
    mjpeg_thread.start()
    logger.info("MJPEG buffer thread started")

    # Инициализируем camera_source ДО запуска MJPEG-потока
    if USE_JETSON_CAMERA:
        try:
            camera_source = jetson_utils.videoSource(
                "csi://0?width=1280&height=720&framerate=30"
            )
            logger.info("Jetson camera_source initialized for MJPEG and face detection")
        except Exception as e:
            logger.error(f"Failed to initialize Jetson camera_source: {e}")
            camera_source = None

        # Запуск потока для WebRTC
        stream_thread = threading.Thread(target=run_jetson_stream, daemon=True)
        stream_thread.start()
        logger.info("Jetson WebRTC stream started")
    else:
        logger.info("Fallback: using MJPEG via OpenCV")


def run_jetson_stream() -> None:
    """Фоновая трансляция через Jetson (WebRTC)."""
    global output_stream, camera_source
    port = settings.CAMERA_PORT
    if not port:
        logger.error("CAMERA_PORT is not set")
        return

    stream_url = f"webrtc://@:{port}/my_stream"
    logger.info(f"WebRTC streaming started: {stream_url}")

    while True:
        try:
            # Создаём камеру только если не инициализирована или была ошибка
            if camera_source is None:
                camera_source = jetson_utils.videoSource(
                    "csi://0?width=1280&height=720&framerate=30"
                )
                output_stream = jetson_utils.videoOutput(stream_url)
                logger.info("Jetson camera and output stream initialized")

            with cam_lock:
                img = camera_source.Capture()
            if img is None:
                logger.warning("Frame not captured from Jetson camera")
                camera_source = None  # Пересоздадим при следующей итерации
                continue
            output_stream.Render(img)
            fps = output_stream.GetFrameRate()
            logger.debug(f"Streaming @ {fps:.1f} FPS via WebRTC")

        except Exception as e:
            logger.error(f"Jetson stream error: {e}")
            if output_stream:
                try:
                    output_stream.Close()
                except Exception:
                    pass
            if camera_source:
                try:
                    camera_source.Close()
                except Exception:
                    pass
            camera_source = None  # Пересоздадим при следующей итерации
            output_stream = None
            time.sleep(2)


# === ЭНДПОИНТЫ ===

@router.get("/", response_class=HTMLResponse)
async def camera_page(request: Request) -> HTMLResponse:
    """
    Основная страница с видеотрансляцией.
    Показывает ссылку на WebRTC или MJPEG-поток.
    """
    server_host = request.url.hostname or "127.0.0.1"
    server_port = request.url.port or 8000

    if USE_JETSON_CAMERA:
        port = settings.CAMERA_PORT
        if not port:
            logger.error("CAMERA_PORT is not set")
            return HTMLResponse(content="Server configuration error", status_code=500)
        stream_url = f"http://{server_host}:{port}/my_stream"
        content = f"""
            <!DOCTYPE html>
            <html>
            <head><title>Camera</title></head>
            <body>
                <h1>Live Stream</h1>
                <p>WebRTC: <a href="{stream_url}">{stream_url}</a></p>
            </body>
            </html>
        """
    else:
        content = f"""
            <!DOCTYPE html>
            <html>
            <head><title>Camera</title></head>
            <body>
                <h1>Live Stream</h1>
                <img src="/video" alt="MJPEG Stream" style="max-width:100%" />
            </body>
            </html>
        """
    return HTMLResponse(content=content, status_code=200)


@router.get("/video", response_class=Response)
@router.get("/my_stream", response_class=Response)
async def video_feed() -> StreamingResponse:
    """
    MJPEG поток для браузера (работает без Jetson).
    Используется как src у <img>.
    """
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/detect", response_model=DetectionResponse)
async def detect_faces(response: Response):
    """
    Эндпоинт для детекции лиц.
    Использует jetson_utils при наличии, иначе OpenCV.
    Возвращает JSON с bbox, именем и уверенностью.
    """
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    faces, status = get_faces_json()

    return DetectionResponse(
        timestamp=str(datetime.now().isoformat()),
        faces=faces,
        success=status
    )


@router.post("/register-face")
async def register_face(request: RegisterFaceRequest):
    """
    Регистрация нового лица.
    Ожидает, что на кадре ровно одно лицо.
    Делает 5 снимков, сохраняет эмбеддинги как {username}-{idx}.npy
    """

    username = request.username
    logger.info("register_face step 1 username="+username+"")

    # Валидация username
    # if not re.match(r'^[a-z][a-z0-9_]{1,29}$', username):
    #     raise HTTPException(
    #         status_code=status.HTTP_400_BAD_REQUEST,
    #         detail="Username must be 1-30 chars: lowercase letters, digits, underscores"
    #     )

    # Инициализация отдельной камеры для регистрации
    # init_camera(register=True)
    # if cap_register is None or not cap_register.isOpened():
    #     logger.info("register_face step 2 abort")
    #     raise HTTPException(
    #         status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    #         detail="Camera not available"
    #     )

    logger.info("register_face step 3")

    # Проверяем face_app (быстро, без блокировки)
    if face_app is None:
        logger.info("register_face step 3 abort")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face analysis model not initialized"
        )

    logger.info("register_face step 4")

    # face_app не thread-safe — блокируем на время детекции
    with face_lock:
        embeddings = []
        attempts = 0
        max_attempts = 30
        required_faces = 5

        while len(embeddings) < required_faces and attempts < max_attempts:
            frame_bytes = get_frame()
            if frame_bytes is None:
                attempts += 1
                time.sleep(0.2)
                continue

            # Декодируем JPEG-байты обратно в numpy array
            arr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                logger.warning("register_face: failed to decode frame from JPEG bytes")
                attempts += 1
                continue

            rgb_frame = cv2.cvtColor(cv2.resize(frame, (640, 480)), cv2.COLOR_BGR2RGB)
            try:
                faces = face_app.get(rgb_frame)
            except Exception as e:
                logger.error(f"register_face: face_app.get() failed: {e}")
                attempts += 1
                continue

            logger.info("register_face step 5+")

            if faces is None or len(faces) == 0:
                logger.debug("register_face: no faces detected in frame")
                attempts += 1
                continue

            if len(faces) == 1:
                embedding = faces[0].normed_embedding
                embeddings.append(embedding)
                logger.info(f"Captured embedding {len(embeddings)}/{required_faces} for '{username}'")
                time.sleep(0.5)
            else:
                logger.debug(f"Skipped frame: {len(faces)} faces detected (expected exactly 1)")

            attempts += 1

    logger.info("register_face step 6")

    if len(embeddings) < required_faces:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not capture enough single-face frames. Got {len(embeddings)}, needed {required_faces}"
        )

    logger.info("register_face step 7")
    # Сохранение эмбеддингов
    saved_files = []
    embeddings_dir = settings.EMBEDDINGS_DIR
    os.makedirs(embeddings_dir, exist_ok=True)

    logger.info("register_face step 8")

    for idx, emb in enumerate(embeddings, start=1):
        filename = f"{username}-{idx}.npy"
        filepath = os.path.join(embeddings_dir, filename)
        np.save(filepath, emb)
        saved_files.append(filename)

    logger.info("register_face step 9")

    # Перезагрузка базы эмбеддингов
    update_embeddings()

    logger.info("register_face step 10")

    # Синхронизация с FaceStorage — добавляем known-лицо в storage.json
    try:
        added = meeting_manager.storage.sync_known_faces_from_npy(str(settings.EMBEDDINGS_DIR))
        logger.info(f"Synced {len(added)} known faces to FaceStorage: {added}")
    except Exception as e:
        logger.error(f"Failed to sync to FaceStorage: {e}")

    # Удаляем похожие unknown-лица из storage.json
    try:
        # Берём средний эмбеддинг для сравнения
        avg_embedding = np.mean(embeddings, axis=0)
        removed = meeting_manager.storage.remove_similar_unknown_faces(
            avg_embedding, similarity_threshold=0.85, max_count=3
        )
        if removed:
            logger.info(f"Removed {len(removed)} duplicate unknown faces")
    except Exception as e:
        logger.error(f"Failed to remove similar unknown faces: {e}")

    logger.info(f"Successfully registered user '{username}' with {len(saved_files)} embeddings")

    # Обновляем known-индекс FaceStorage
    meeting_manager.storage._known_faiss_dirty = True
    meeting_manager.storage._faiss_dirty = True

    return {
        "success": True,
        "message": f"User '{username}' registered successfully",
        "embeddings_saved": saved_files,
        "count": len(saved_files)
    }


@router.get("/debug-known-similarity")
async def debug_known_similarity():
    """
    Отладка: показывает cosine similarity между known-лицами и последним кадром.
    """
    if face_app is None:
        return {"error": "Face analysis model not initialized"}
    
    # Захватываем кадр
    frame_bytes = get_frame()
    if frame_bytes is None:
        return {"error": "No frame available"}
    
    arr = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Failed to decode frame"}
    
    rgb_frame = cv2.cvtColor(cv2.resize(frame, (640, 480)), cv2.COLOR_BGR2RGB)
    faces = face_app.get(rgb_frame)
    
    if not faces:
        return {"error": "No face detected in frame"}
    
    query_emb = faces[0].normed_embedding
    
    # Вычисляем similarity с каждым known-лицом
    similarities = []
    for uuid_, data in meeting_manager.storage.known_faces.items():
        known_emb = meeting_manager.storage._base64_to_embedding(data["embedding"])
        score = np.dot(query_emb, known_emb)
        similarities.append({
            "name": data["name"],
            "uuid": uuid_[:8],
            "score": float(score)
        })
    
    similarities.sort(key=lambda x: x["score"], reverse=True)
    
    return {
        "query_face": {
            "bbox": faces[0].bbox.tolist(),
            "confidence": float(faces[0].get("confidence", 0))
        },
        "known_similarities": similarities
    }


@router.post("/cleanup-unknown-faces")
async def cleanup_unknown_faces():
    """
    Очистка unknown-лиц, похожих на known-лица.
    Проверяет каждое known-лицо и удаляет похожие unknown-лица.
    """
    removed_count = 0
    
    for uuid_, known_data in meeting_manager.storage.known_faces.items():
        known_emb = meeting_manager.storage._base64_to_embedding(known_data["embedding"])
        removed = meeting_manager.storage.remove_similar_unknown_faces(
            known_emb, similarity_threshold=0.85, max_count=3
        )
        removed_count += len(removed)
    
    logger.info(f"Cleanup complete: removed {removed_count} duplicate unknown faces")
    
    return {
        "success": True,
        "message": f"Removed {removed_count} duplicate unknown faces",
        "removed_count": removed_count
    }


@router.post("/clear-all-unknown-faces")
async def clear_all_unknown_faces():
    """
    Полная очистка всех unknown-лиц из хранилища.
    """
    count = len(meeting_manager.storage.unknown_faces)
    meeting_manager.storage.unknown_faces.clear()
    meeting_manager.storage._save()
    meeting_manager.storage._mark_dirty()
    
    logger.info(f"Cleared all {count} unknown faces from storage")
    
    return {
        "success": True,
        "message": f"Cleared all {count} unknown faces",
        "count": count
    }


# === Глобальная инициализация (после определения всех функций) ===
data_sender = PeriodicFacesDataSender(get_faces_json, LLM_ENDPOINT_URL, 2)
data_sender.start()

# === Инициализация менеджера встреч ===
MEETING_STORAGE_PATH = settings.EMBEDDINGS_DIR.parent / "meeting_storage.json"
meeting_manager = MeetingManager(
    storage_path=MEETING_STORAGE_PATH,
    llm_endpoint_url=LLM_ENDPOINT_URL,
    detection_threshold=settings.CAMERA_DETECTION_THRESHOLD,
    embeddings_dir=settings.EMBEDDINGS_DIR
)
meeting_manager.start()
logger.info("MeetingManager initialized")