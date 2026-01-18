from torch import nn
import torch
from torchvision import transforms
class Emotion(nn.Module):
    def __init__(self):
        super(Emotion, self).__init__()
        self.model = nn.Sequential(
        nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),nn.BatchNorm2d(32), nn.ReLU(),nn.MaxPool2d(kernel_size=2, stride=2),nn.Dropout(p=0.25),nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),        nn.BatchNorm2d(64),nn.ReLU(),        nn.MaxPool2d(kernel_size=2, stride=2),nn.Dropout(p=0.25),nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),            nn.BatchNorm2d(128), nn.ReLU(),nn.MaxPool2d(kernel_size=2, stride=2),nn.Dropout(p=0.25),            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1), nn.BatchNorm2d(256),   nn.ReLU(),nn.MaxPool2d(kernel_size=2, stride=2),nn.Dropout(p=0.25),            nn.Flatten(),nn.Linear(256 * 3 * 3, 512),nn.ReLU(),nn.BatchNorm1d(512), nn.Dropout(p=0.5),nn.Linear(512, 7) ) # 输出7类
    def forward(self, x):
        x = self.model(x)
        return x
emotion = Emotion()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
emotion.to(DEVICE)
emotion.load_state_dict(torch.load('model.pth', map_location=DEVICE))
emotion.eval()
#-------------------------------------------------------------------------------------------------
import cv2
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
#加载 OpenCV 的人脸检测器 OpenCV 封装好le
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#初始化摄像头
cap = cv2.VideoCapture(0)#0调用电脑的内置摄像头
# 设置摄像头分辨率，更流畅
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()#返成功读到画面?,帧的图像数据
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)#转为灰度图
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48,48))#检测灰度图中的所有人脸

    for (x,y,w,h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_resize = cv2.resize(face_roi, (48,48)) #缩放到48x48
        face_tensor = transforms.ToTensor()(face_resize) #转Tensor
        face_tensor = transforms.Normalize(mean=[0.5], std=[0.5])(face_tensor) #预处理
        face_tensor = face_tensor.unsqueeze(0).to(DEVICE)# 补一个维度变成 (1,1,48,48)

        with torch.no_grad():
            out = emotion(face_tensor)
            emotion_idx = torch.argmax(out, 1).item()
            emotion_name = EMOTION_LABELS[emotion_idx]

        # 绘制人脸框和标签
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)#OpenCV 的颜色是 BGR 格式
        cv2.putText(frame, emotion_name, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    cv2.imshow("q go out 666", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()