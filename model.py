import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomCNN(nn.Module):
    def __init__(self, num_classes=4):
        """
        Khởi tạo mô hình CNN tùy chỉnh.
        num_classes: 4 (glioma, meningioma, notumor, pituitary)
        """
        super(CustomCNN, self).__init__()

        # --- 3 LỚP CONVOLUTION ---
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)

        # --- 3 LỚP POOLING (dùng 1 layer 3 lần) ---
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Tính toán kích thước
        self.flatten_size = 128 * 37 * 37

        # --- 3 LỚP FULLY CONNECTED ---
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.fc2 = nn.Linear(256, 128)  # Lớp fc2 mới
        self.fc3 = nn.Linear(128, num_classes)  # Lớp fc3 (lớp output)

        self.dropout1 = nn.Dropout(0.3)  # Thêm 2 lớp dropout
        self.dropout2 = nn.Dropout(0.2)

    def forward(self, x):
        # --- Convolution + ReLU + Pooling ---
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        # --- Flatten ---
        x = torch.flatten(x, start_dim=1)

        # --- Fully Connected (THAY ĐỔI Ở ĐÂY) ---
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)

        x = F.relu(self.fc2(x))  # Thêm bước cho fc2
        x = self.dropout2(x)

        x = self.fc3(x)  # Lớp output (không cần ReLU)

        return x