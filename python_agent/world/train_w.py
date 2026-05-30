import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import BossWorldDataset
from model import BossWorldModel

JSON_PATH = "python_agent/world_model/dataset/boss_data_yolo.json"
SEQ_LEN = 10
BATCH_SIZE = 16
EPOCHS = 100
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = BossWorldDataset(JSON_PATH, seq_len=SEQ_LEN)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"[Info] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

model = BossWorldModel()
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

for epoch in range(1, EPOCHS+1):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y[:, -1].to(DEVICE)  # 取每个序列最后一步作为目标
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        _, pred = out.max(1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    train_loss = total_loss / total
    train_acc = correct / total

    # 验证
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y[:, -1].to(DEVICE)
            out = model(x)
            _, pred = out.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    val_acc = correct / total

    print(f"Epoch {epoch}/{EPOCHS} | Train Loss {train_loss:.4f} | Train Acc {train_acc:.3f} | Val Acc {val_acc:.3f}")

torch.save(model.state_dict(), "python_agent/world_model/best_boss_world_model_yolo.pt")
print("[Info] Model saved: best_boss_world_model_yolo.pt")
