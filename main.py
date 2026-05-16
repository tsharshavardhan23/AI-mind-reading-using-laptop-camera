from deepface import DeepFace
import cv2

cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()

    if not ret:
        break

    try:
        # Analyze emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        emotion = result[0]['dominant_emotion']

        # Display emotion text
        cv2.putText(
            frame,
            f'Emotion: {emotion}',
            (30,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    except Exception as e:
        print(e)

    # Title
    cv2.putText(
        frame,
        "AI Mind Reader Running...",
        (30,100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow("AI Project", frame)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()