import cv2
import numpy as np
import os
import time

USE_CAMERA = True
VIDEO_PATH = "video.mp4"
MASKS_FOLDER = "masks"
MAX_PEOPLE = 5
FACE_SIZE = (100, 100)
TRACKING_THRESHOLD = 80
FACE_MEMORY_TIMEOUT = 30


def load_masks(folder):
    masks = []
    for file in sorted(os.listdir(folder)):
        if file.endswith(".png"):
            img = cv2.imread(os.path.join(folder, file), cv2.IMREAD_UNCHANGED)

            if img is None:
                print(f"Nie można wczytać {file}")
                continue

            if len(img.shape) == 3 and img.shape[2] == 3:
                print(f"Dodaję kanał alpha do {file}")
                alpha = np.ones((img.shape[0], img.shape[1], 1), dtype=img.dtype) * 255
                img = np.concatenate([img, alpha], axis=2)

            file_lower = file.lower()
            if "okulary" in file_lower:
                masks.append({
                    "img": img,
                    "scale": 0.8,
                    "offset_percent": (0, 0.1),
                    "name": "okulary"
                })
            elif "nos" in file_lower:
                masks.append({
                    "img": img,
                    "scale": 0.4,
                    "offset_percent": (0, 0.3),
                    "name": "nos"
                })
            elif "kapelusz" in file_lower:
                masks.append({
                    "img": img,
                    "scale": 1.2,
                    "offset_percent": (0, -0.7),
                    "name": "kapelusz"
                })
            elif "czapka" in file_lower:
                masks.append({
                    "img": img,
                    "scale": 1.1,
                    "offset_percent": (0, -0.7),
                    "name": "czapka"
                })
            elif "wasy" in file_lower:
                masks.append({
                    "img": img,
                    "scale": 0.6,
                    "offset_percent": (0, 0.4),
                    "name": "wąsy"
                })
            else:
                masks.append({
                    "img": img,
                    "scale": 0.7,
                    "offset_percent": (0, 0),
                    "name": f"maska_{file}"
                })

            print(f"Załadowano maskę: {file} -> {masks[-1]['name']}")

    return masks


def overlay_mask(frame, mask_data, x, y, w, h):
    mask = mask_data["img"]
    scale = mask_data["scale"]
    offset_percent_x, offset_percent_y = mask_data["offset_percent"]
    mask_name = mask_data.get("name", "nieznana")

    offset_x = int(w * offset_percent_x)
    offset_y = int(h * offset_percent_y)

    print(f"Nakładam maskę: {mask_name}")
    print(f"  Twarz: x={x}, y={y}, w={w}, h={h}")
    print(f"  Offset: ({offset_x}, {offset_y}) [procent: ({offset_percent_x}, {offset_percent_y})]")

    # Oblicz wymiary maski
    new_w = int(w * scale)
    new_h = int(mask.shape[0] * (new_w / mask.shape[1]))

    # Oblicz pozycję maski
    x_pos = x + (w - new_w) // 2 + offset_x
    y_pos = y + offset_y

    print(f"  Pozycja maski: ({x_pos}, {y_pos}), wymiary: {new_w}x{new_h}")

    # Sprawdź granice ekranu
    frame_h, frame_w = frame.shape[:2]
    if (x_pos + new_w < 0 or x_pos > frame_w or
            y_pos + new_h < 0 or y_pos > frame_h):
        print(f"  UWAGA: Maska {mask_name} częściowo poza ekranem")

    x1 = max(0, x_pos)
    y1 = max(0, y_pos)
    x2 = min(frame_w, x_pos + new_w)
    y2 = min(frame_h, y_pos + new_h)

    if x2 <= x1 or y2 <= y1:
        print(f"  PROBLEM: Maska {mask_name} całkowicie poza ekranem!")
        return

    # Oblicz współrzędne w masce
    mask_x1 = max(0, -x_pos)
    mask_y1 = max(0, -y_pos)
    mask_x2 = mask_x1 + (x2 - x1)
    mask_y2 = mask_y1 + (y2 - y1)

    print(f"  Fragment ekranu: ({x1},{y1}) do ({x2},{y2})")
    print(f"  Fragment maski: ({mask_x1},{mask_y1}) do ({mask_x2},{mask_y2})")

    try:
        # Zmień rozmiar maski
        resized_mask = cv2.resize(mask, (new_w, new_h))

        # Sprawdź czy maska ma kanał alpha
        if resized_mask.shape[2] != 4:
            print(f"  PROBLEM: Maska {mask_name} nie ma kanału alpha!")
            return

        mask_fragment = resized_mask[mask_y1:mask_y2, mask_x1:mask_x2]

        if mask_fragment.size == 0:
            print(f"  PROBLEM: Pusty fragment maski {mask_name}")
            return

        alpha = mask_fragment[:, :, 3] / 255.0
        visible_pixels = np.count_nonzero(alpha > 0.1)
        total_pixels = alpha.shape[0] * alpha.shape[1]

        print(f"  Widoczne piksele: {visible_pixels}/{total_pixels} ({100 * visible_pixels / total_pixels:.1f}%)")

        if visible_pixels == 0:
            print(f"  PROBLEM: Maska {mask_name} całkowicie przezroczysta!")
            return

        for c in range(3):
            frame[y1:y2, x1:x2, c] = (
                    alpha * mask_fragment[:, :, c] +
                    (1 - alpha) * frame[y1:y2, x1:x2, c]
            ).astype(np.uint8)

        print(f"   Maska {mask_name} nałożona pomyślnie!")

    except Exception as e:
        print(f"  BŁĄD przy masce {mask_name}: {e}")

def get_closest_face_id(x, y, memory, threshold=TRACKING_THRESHOLD):
    min_distance = float('inf')
    closest_id = None

    for fid, data in memory.items():
        px, py = data['center']
        distance = np.sqrt((px - x) ** 2 + (py - y) ** 2)
        if distance < threshold and distance < min_distance:
            min_distance = distance
            closest_id = fid

    return closest_id


def main():
    try:
        masks = load_masks(MASKS_FOLDER)
        if len(masks) < MAX_PEOPLE:
            print(f"Uwaga: Znaleziono tylko {len(masks)} masek, a program obsługuje {MAX_PEOPLE} osób")
    except Exception as e:
        print(f"Błąd przy ładowaniu masek: {e}")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        print("Błąd: Nie można załadować detektora twarzy")
        return

    cap = cv2.VideoCapture(0 if USE_CAMERA else VIDEO_PATH)
    if not cap.isOpened():
        print("Błąd: Nie można otworzyć kamery/wideo")
        return

    next_id = 0
    face_memory = {}
    frame_count = 0

    print("Program uruchomiony. Naciśnij ESC aby zakończyć.")
    print("Naciśnij SPACJĘ aby zrobić zrzut ekranu.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if USE_CAMERA:
                    print("Błąd odczytu z kamery")
                    break
                else:
                    # Restart wideo
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

            frame_count += 1

            if USE_CAMERA:
                frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            new_memory = {}
            used_ids = set()

            for (x, y, w, h) in faces:
                center_x = x + w // 2
                center_y = y + h // 2

                fid = get_closest_face_id(center_x, center_y, face_memory)
                if fid is None or fid in used_ids:
                    fid = next_id
                    next_id += 1

                used_ids.add(fid)

                mask_idx = fid % len(masks)
                mask = masks[mask_idx]

                overlay_mask(frame, mask, x, y, w, h)

                new_memory[fid] = {
                    'center': (center_x, center_y),
                    'bbox': (x, y, w, h),
                    'last_seen': frame_count,
                    'mask_name': mask['name']
                }

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label = f"Osoba {fid} ({mask['name']})"
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            face_memory = {
                fid: data for fid, data in new_memory.items()
                if frame_count - data['last_seen'] < FACE_MEMORY_TIMEOUT
            }

            info_text = f"Wykryte twarze: {len(faces)} | Śledzone: {len(face_memory)}"
            cv2.putText(frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Mask Face Tracker - Naciśnij ESC aby wyjść", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord(' '):  # SPACJA - zrzut ekranu
                screenshot_name = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(screenshot_name, frame)
                print(f"Zapisano zrzut ekranu: {screenshot_name}")

    except KeyboardInterrupt:
        print("\nProgram przerwany przez użytkownika")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Program zakończony")


if __name__ == "__main__":
    main()