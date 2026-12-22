
import cv2

# Load Age Model
age_net = cv2.dnn.readNet(
    "age_net.caffemodel",
    "age_deploy.prototxt"
)

# Load Gender Model
gender_net = cv2.dnn.readNet(
    "gender_net.caffemodel",
    "gender_deploy.prototxt"
)

# Age and Gender Labels
age_list = [
    '(0-2)', '(4-6)', '(8-12)',
    '(15-20)', '(25-32)', '(38-43)',
    '(48-53)', '(60-100)'
]

gender_list = ['Male', 'Female']

# Load Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

# Open Laptop Camera
camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray, 1.1, 5
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        blob = cv2.dnn.blobFromImage(
            face, 1.0, (227, 227),
            (78.426, 87.769, 114.896),
            swapRB=False
        )

        age_net.setInput(blob)
        age = age_net.forward()
        age_prediction = age_list[age[0].argmax()]

        gender_net.setInput(blob)
        gender = gender_net.forward()
        gender_prediction = gender_list[gender[0].argmax()]

        label = gender_prediction + " " + age_prediction

        cv2.rectangle(
            frame, (x, y),
            (x+w, y+h), (0, 255, 0), 2
        )

        cv2.putText(
            frame, label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    cv2.imshow("Age and Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
