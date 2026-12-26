import csv
import os
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils.draw_landmarks

def extract_landmarks(hand_landmarks):
    row = []
    for lm in hand_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z])
    return row

def main():
    label = input("Label (e.g. HELLO, YES, A): ").strip().upper()
    if not label:
        return
    n_raw = input("Samples [default 100]: ").strip()
    n = int(n_raw) if n_raw else 100

    out_dir = os.path.join("data", label)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "landmarks.csv")

    cap = cv2.VideoCapture(0)
    count = 0
    rec = False

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [f"{i}_{a}" for i in range(21) for a in ("x", "y", "z")] + ["label"]
        writer.writerow(header)

        with mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                if res.multi_hand_landmarks:
                    hl = res.multi_hand_landmarks[0]
                    mp_draw(frame, hl, mp_hands.HAND_CONNECTIONS)
                    if rec and count < n:
                        writer.writerow(extract_landmarks(hl) + [label])
                        count += 1
                        if count >= n:
                            rec = False

                status = f"REC {count}/{n}" if rec else f"READY [S] {count}/{n}"
                cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Collect [S=start, Q=quit]", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    rec = True
                elif key == ord("q"):
                    break

    cap.release()
    cv2.destroyAllWindows()
    print(f"SAVED {count} samples to {out_path}")

if __name__ == "__main__":
    main()
