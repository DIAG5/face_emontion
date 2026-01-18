import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
IMAGE_SIZE = 48
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FER_IMAGE_ROOT = "fer2013_images/"

# transforms
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 强制转为单通道（防止部分图片是RGB格式）
    transforms.RandomHorizontalFlip(p=0.5),       # 随机水平翻转
    transforms.RandomRotation(degrees=10),         # 轻微旋转
    transforms.ToTensor(),                         # 转Tensor，像素归一化到[0,1]
    transforms.Normalize(mean=[0.5], std=[0.5])    # 归一化到[-1,1]
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 加载数据集 da标签
# ImageFolder会自动将子文件夹名作为标签，按字母顺序映射为0,1,2...6
train_dataset = datasets.ImageFolder(
    root=FER_IMAGE_ROOT + "train/",
    transform=train_transform
)

test_dataset = datasets.ImageFolder(
    root=FER_IMAGE_ROOT + "test/",
    transform=test_transform
)
#'angry':0, 'disgust':1, 'fear':2, 'happy':3, 'sad':4, 'surprise':5, 'neutral':6

#DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0  # Windows系统建议设为0避免多线程报错
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)
#--------------------------------------数据预处理ok----------------------------------------------------------------------------------------------
class Emotion(nn.Module):
    def __init__(self):
        super(Emotion, self).__init__()
        # 卷积层1 1,48,48 → 32,24,24
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), #叫批量归一化 对每个批次的输入数据做归一化，让数据分布更稳定，加速模型收敛，同时减少过拟合
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),

        # 卷积层2 输入32,24,24 → 64,12,12
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),

        # 卷积层3 64,12,12 → 128,6,6
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),

        # 卷积层4 128,6,6 → 256,3,3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),

        # 扁平 [batch, 256, 3, 3] → [batch, 256×3×3] 给全连接层
            nn.Flatten(),
        # 全连接层
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.5),
        # 全连接
            nn.Linear(512, 7) ) # 输出7类

    def forward(self, x):
        x = self.model(x)
        return x
emotion = Emotion()
emotion = emotion.to(DEVICE)
#损失函数
loss_fn = nn.CrossEntropyLoss()
#优化器
learning_rate = 0.001
optimizer = torch.optim.Adam(emotion.parameters(), lr=learning_rate)

total_train_step = 0
total_test_step = 0
epoch = 20


for i in range(epoch):
    print(f"第{i}次--------------------------------------------")
    # Train
    emotion.train()
    for data in train_loader:
        imgs,targets = data
        imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
        output = emotion(imgs)

        loss = loss_fn(output, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step += 1
        if total_train_step % 100 == 0:
            print(f"{total_train_step}loss:{loss.item()}-----------------------------------------------")

    #  Test
    emotion.eval()
    total_test_loss = 0
    total_accuracy=0
    with torch.no_grad():
        for data in test_loader:
            imgs,targets = data
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
            outputs = emotion(imgs)

            loss = loss_fn(outputs, targets)
            total_test_loss += loss.item()

            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy

    print(f"整体的loss:{total_test_loss}")
    print(f"整体的正确:{total_accuracy/len(test_dataset)}")

    total_test_step += 1
#bao chun

#保存(when use must write model)
torch.save(emotion.state_dict(), 'model.pth')
print("Saveed")