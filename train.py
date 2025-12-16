# Tên file: train.py
import os
import pandas as pd
import numpy as np
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import seaborn as sns
import matplotlib.pyplot as plt

# Import model từ file model.py
from model import CustomCNN

#############################################################################
# --- CÁC HÀM TẢI DỮ LIỆU ---
def train_df(tr_path):
    classes, class_paths = zip(*[(label, os.path.join(tr_path, label, image))
                                 for label in os.listdir(tr_path) if os.path.isdir(os.path.join(tr_path, label))
                                 for image in os.listdir(os.path.join(tr_path, label))])
    tr_df = pd.DataFrame({'Class Path': class_paths, 'Class': classes})
    return tr_df

def test_df(ts_path):
    classes, class_paths = zip(*[(label, os.path.join(ts_path, label, image))
                                 for label in os.listdir(ts_path) if os.path.isdir(os.path.join(ts_path, label))
                                 for image in os.listdir(os.path.join(ts_path, label))])
    ts_df = pd.DataFrame({'Class Path': class_paths, 'Class': classes})
    return ts_df

#############################################################################
# --- LỚP DATASET TÙY CHỈNH ---
class BrainTumorDataset(Dataset):
    def __init__(self, df, transform=None, class_to_idx=None):
        self.df = df
        self.transform = transform
        # Nếu không truyền class_to_idx, tự tạo mới (dùng cho tập train đầu tiên)
        if class_to_idx is None:
            self.class_to_idx = {label: i for i, label in enumerate(sorted(df['Class'].unique()))}
        else:
            self.class_to_idx = class_to_idx
        self.idx_to_class = {i: label for label, i in self.class_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['Class Path']
        label_str = self.df.iloc[idx]['Class']
        label_idx = self.class_to_idx[label_str]
        # Chuyển ảnh sang Grayscale ('L')
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, label_idx

#############################################################################
# --- CÁC THAM SỐ HUẤN LUYỆN ---
TRAIN_PATH = '/kaggle/input/brain-tumor-mri-dataset/Training'
TEST_PATH = '/kaggle/input/brain-tumor-mri-dataset/Testing'

IMG_SIZE = (299, 299)
BATCH_SIZE = 32
LR = 0.001
# Giảm số epoch xuống 20-30 cho mỗi lần chạy để tiết kiệm thời gian (vì chạy 10 lần)
# Nếu bạn dùng GPU mạnh, có thể để 50.
NUM_EPOCH_PER_RUN = 50
NUM_RUNS = 10  # Số lần thực nghiệm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#############################################################################
# --- B1: CHUẨN BỊ DATA ---
print("Đang tải dữ liệu...")
tr_df = train_df(TRAIN_PATH)
ts_df = test_df(TEST_PATH)
valid_df, ts_df = train_test_split(ts_df, train_size=0.5, random_state=20, stratify=ts_df['Class'])
print(f"Training images: {len(tr_df)}")
print(f"Validation images: {len(valid_df)}")
print(f"Testing images: {len(ts_df)}")

#############################################################################
# --- B2: ĐỊNH NGHĨA TRANSFORMS ---
# Transforms cho train và validation
train_val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ColorJitter(brightness=0.2),  # Vẫn có thể dùng cho ảnh grayscale
    transforms.ToTensor(),
])

# Transforms cho test
test_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
])

#############################################################################
# --- TRỰC QUAN HÓA PHÂN BỐ DỮ LIỆU ---
print("-" * 30)

# 1. Gộp tất cả dataframe lại để tính tổng quát
all_df = pd.concat([tr_df, valid_df, ts_df], axis=0, ignore_index=True)

# 2. Tính toán số lượng và tỷ lệ
class_counts = all_df['Class'].value_counts()
total_images = len(all_df)

print(f"Tổng số lượng ảnh thực tế: {total_images}")
print("Chi tiết phân bố:")
for label, count in class_counts.items():
    percent = (count / total_images) * 100
    print(f"  - {label}: {count} ảnh ({percent:.2f}%)")

# 3. Vẽ biểu đồ
plt.figure(figsize=(12, 6))
# Sử dụng bảng màu 'viridis' hoặc 'Blues_d' cho đẹp mắt
ax = sns.barplot(x=class_counts.index, y=class_counts.values, palette='viridis')

plt.title('Phân bố số lượng ảnh giữa các lớp (Tổng hợp)', fontsize=15, fontweight='bold')
plt.xlabel('Loại nhãn', fontsize=12)
plt.ylabel('Số lượng ảnh', fontsize=12)
plt.ylim(0, max(class_counts.values) + 300) # Tăng giới hạn trục Y để có chỗ cho text

# 4. Thêm text (Số lượng và %) lên đầu mỗi cột
for i, count in enumerate(class_counts.values):
    pct = (count / total_images) * 100
    # Hiển thị text: Số lượng (dòng trên) và % (dòng dưới)
    ax.text(i, count + 30, f"{count}\n({pct:.1f}%)", ha='center', fontsize=11, color='black')

plt.tight_layout()
plt.show()

#############################################################################
# --- BIỂU ĐỒ PHÂN BỐ TẬP TRAIN ---
# 1. Lấy dữ liệu đếm từ tập Train
train_counts = tr_df['Class'].value_counts()
total_train = len(tr_df)

# 2. Thiết lập kích thước biểu đồ
plt.figure(figsize=(10, 6))

# 3. Vẽ biểu đồ (dùng màu khác, ví dụ 'magma' hoặc 'Reds' để phân biệt)
ax = sns.barplot(x=train_counts.index, y=train_counts.values, palette='magma')

plt.title(f'Phân bố dữ liệu trong tập TRAIN (Tổng: {total_train})', fontsize=14, fontweight='bold')
plt.xlabel('Loại nhãn', fontsize=12)
plt.ylabel('Số lượng ảnh', fontsize=12)
plt.ylim(0, max(train_counts.values) + 200) # Tăng chiều cao trục Y

# 4. Thêm số lượng và % lên cột
for i, count in enumerate(train_counts.values):
    pct = (count / total_train) * 100
    ax.text(i, count + 10, f"{count}\n({pct:.1f}%)", ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

#############################################################################
# --- BIỂU ĐỒ PHÂN BỐ TẬP TEST ---
# 1. Lấy dữ liệu đếm từ tập Test (Sau khi đã tách Validation)
test_counts = ts_df['Class'].value_counts()
total_test = len(ts_df)

# 2. Thiết lập kích thước
plt.figure(figsize=(10, 6))

# 3. Vẽ biểu đồ (Dùng palette 'mako' hoặc 'Blues' để thể hiện tính chất kiểm thử/lạnh)
ax = sns.barplot(x=test_counts.index, y=test_counts.values, palette='mako')

plt.title(f'Phân bố dữ liệu trong tập TEST (Tổng: {total_test})', fontsize=14, fontweight='bold')
plt.xlabel('Loại nhãn', fontsize=12)
plt.ylabel('Số lượng ảnh', fontsize=12)
plt.ylim(0, max(test_counts.values) + 50) # Tăng giới hạn trục Y một chút

# 4. Thêm số lượng và %
for i, count in enumerate(test_counts.values):
    pct = (count / total_test) * 100
    ax.text(i, count + 2, f"{count}\n({pct:.1f}%)", ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

# # --- B3: TẠO DATASET VÀ DATALOADER ---
# train_dataset = BrainTumorDataset(tr_df, transform=train_val_transform)
# valid_dataset = BrainTumorDataset(valid_df, transform=train_val_transform)
# test_dataset = BrainTumorDataset(ts_df, transform=test_transform)
#
# train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
# valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
# test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
# class_names = list(train_dataset.class_to_idx.keys())
# num_classes = len(class_names)
# print(f"Các lớp: {class_names}")
#
# # --- B4: KHỞI TẠO MODEL, LOSS, OPTIMIZER ---
# model = CustomCNN(num_classes=num_classes).to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=LR)
#
# # --- B5: VÒNG LẶP HUẤN LUYỆN ---
# print("Bắt đầu huấn luyện...")
# best_val_acc = 0.0
#
# for epoch in range(NUM_EPOCH):
#     model.train()
#     running_loss = 0.0
#     for images, labels in train_loader:
#         images, labels = images.to(device), labels.to(device)
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         running_loss += loss.item() * images.size(0)
#     epoch_train_loss = running_loss / len(train_dataset)
#
#     model.eval()
#     val_loss = 0.0
#     val_corrects = 0
#     with torch.no_grad():
#         for images, labels in valid_loader:
#             images, labels = images.to(device), labels.to(device)
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#             _, preds = torch.max(outputs, 1)
#             val_loss += loss.item() * images.size(0)
#             val_corrects += torch.sum(preds == labels.data)
#     epoch_val_loss = val_loss / len(valid_dataset)
#     epoch_val_acc = val_corrects.double() / len(valid_dataset)
#
#     print(f"Epoch [{epoch + 1}/{NUM_EPOCH}]")
#     print(f"  Train Loss: {epoch_train_loss:.4f}")
#     print(f"  Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")
#
#     if epoch_val_acc > best_val_acc:
#         best_val_acc = epoch_val_acc
#         torch.save(model.state_dict(), "custom_cnn_best.pth")
#         print("  -> Đã lưu model tốt nhất.")
#
# print("Huấn luyện hoàn tất.")


#######################################################################
# --- VÒNG LẶP THỰC NGHIỆM (10 LẦN) ---
results_acc = []
results_f1 = []

# Biến toàn cục để lưu lịch sử của lần chạy cuối cùng (phục vụ vẽ biểu đồ)
final_run_history = {}

print(f"\nBẮT ĐẦU THỰC NGHIỆM {NUM_RUNS} LẦN CHẠY (INDEPENDENT RUNS)...")
print("-" * 60)

for run_i in range(NUM_RUNS):
    print(f"\n>>> RUN {run_i + 1}/{NUM_RUNS}")

    # --- Chia dữ liệu ---
    valid_df, test_df_iter = train_test_split(
        ts_df,
        train_size=0.5,
        random_state=run_i,
        stratify=ts_df['Class']
    )

    train_ds = BrainTumorDataset(tr_df, transform=train_val_transform)
    valid_ds = BrainTumorDataset(valid_df, transform=train_val_transform, class_to_idx=train_ds.class_to_idx)
    test_ds = BrainTumorDataset(test_df_iter, transform=test_transform, class_to_idx=train_ds.class_to_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    num_classes = len(train_ds.class_to_idx)

    # --- Reset Model ---
    model = CustomCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # --- HUẤN LUYỆN & LƯU LỊCH SỬ ---
    best_val_acc = 0.0
    best_model_name = f"best_model_run_{run_i}.pth"

    # Khởi tạo list để lưu chỉ số cho biểu đồ
    train_loss_history = []
    val_loss_history = []
    val_acc_history = []

    for epoch in range(NUM_EPOCH_PER_RUN):
        # 1. Training Phase
        model.train()
        running_train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Tích lũy loss (nhân với batch size để tính trung bình sau này)
            running_train_loss += loss.item() * images.size(0)

        # Tính loss trung bình của epoch
        epoch_train_loss = running_train_loss / len(train_ds)
        train_loss_history.append(epoch_train_loss)

        # 2. Validation Phase
        model.eval()
        running_val_loss = 0.0
        val_corrects = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                # Tích lũy validation loss
                running_val_loss += loss.item() * images.size(0)

                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)

        # Tính metrics cho validation
        epoch_val_loss = running_val_loss / len(valid_ds)
        epoch_val_acc = (val_corrects.double() / len(valid_ds)).item()

        val_loss_history.append(epoch_val_loss)
        val_acc_history.append(epoch_val_acc)

        # Lưu model tốt nhất
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_name)

    # Lưu lại lịch sử của lần chạy này vào biến toàn cục
    final_run_history = {
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
        'val_acc': val_acc_history
    }

    # --- Đánh giá trên tập Test ---
    model.load_state_dict(torch.load(best_model_name))
    model.eval()
    test_corrects = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            test_corrects += torch.sum(preds == labels.data)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    final_acc = (test_corrects.double() / len(test_ds)).item() * 100
    final_f1 = f1_score(all_labels, all_preds, average='weighted') * 100
    results_acc.append(final_acc)
    results_f1.append(final_f1)

    print(f"   -> Kết quả Run {run_i + 1}: Accuracy = {final_acc:.2f}%, F1-Score = {final_f1:.2f}%")

#####################################################
# --- BIỂU ĐỒ HUẤN LUYỆN ---
# Lấy dữ liệu từ lần chạy cuối cùng
train_losses = final_run_history['train_loss']
val_losses = final_run_history['val_loss']
val_accs = final_run_history['val_acc']

print("\nĐang vẽ biểu đồ huấn luyện (Đại diện lần chạy cuối)...")

plt.figure(figsize=(14, 6))

# --- Biểu đồ Loss (Mất mát) ---
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss', color='navy', linewidth=2)
plt.plot(val_losses, label='Validation Loss', color='firebrick', linestyle='--', linewidth=2)
plt.title(f'Training vs Validation Loss (Run {NUM_RUNS})', fontsize=12, fontweight='bold')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# --- Biểu đồ Accuracy (Độ chính xác) ---
plt.subplot(1, 2, 2)
# Lưu ý: val_accs đang ở dạng thập phân [0.0 - 1.0], nhân 100 để ra %
val_accs_percent = [x * 100 for x in val_accs]
plt.plot(val_accs_percent, label='Validation Accuracy', color='darkgreen', linewidth=2)
plt.title(f'Validation Accuracy over Epochs (Run {NUM_RUNS})', fontsize=12, fontweight='bold')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()