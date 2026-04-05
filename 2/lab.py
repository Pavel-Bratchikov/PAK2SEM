import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision.models as models
import os
import random
from itertools import combinations
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE


root_dir = "dataset"
persons = sorted(os.listdir("dataset"))
random.seed(42)
random.shuffle(persons)
train_persons = persons[:30]
test_persons = persons[30:]


def build_dict(persons, root_dir):
    data_dict = {}
    for person in persons:
        person_dir = os.path.join(root_dir, person)
        images = []
        for img_name in sorted(os.listdir(person_dir)):
            img_path = os.path.join(person_dir, img_name)
            images.append(img_path)
        data_dict[person] = images
    return data_dict

train_data = build_dict(train_persons, root_dir)
test_data = build_dict(test_persons, root_dir)

def generate_positive_pairs(data_dict):
    positive_pairs = []
    for person, images in data_dict.items():
        for img1, img2 in combinations(images, 2):
            positive_pairs.append((img1, img2, 1))
    return positive_pairs

def generate_negative_pairs(data_dict, num_pairs):
    negative_pairs = []
    persons = list(data_dict.keys())
    while len(negative_pairs) < num_pairs:
        p1, p2 = random.sample(persons, 2)
        img1 = random.choice(data_dict[p1])
        img2 = random.choice(data_dict[p2])
        negative_pairs.append((img1, img2, 0))
    return negative_pairs

train_positive = generate_positive_pairs(train_data)
train_negative = generate_negative_pairs(train_data, len(train_positive))
train_pairs = train_positive + train_negative
random.shuffle(train_pairs)

test_positive = generate_positive_pairs(test_data)
test_negative = generate_negative_pairs(test_data, len(test_positive))
test_pairs = test_positive + test_negative
random.shuffle(test_pairs)

print(f"Пар для обучения: {len(train_pairs)}")
print(f"Пар для теста: {len(test_pairs)}")



class FaceDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img1_path, img2_path, label = self.pairs[idx]

        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)

        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_dataset = FaceDataset(train_pairs, transform=transform)
test_dataset  = FaceDataset(test_pairs, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)


class SiameseNetwork(torch.nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Identity()  
        self.embedding = nn.Linear(512, embedding_dim)
        
    def _forward_once(self, x):
        x = self.backbone(x)
        x = self.embedding(x)
        x = F.normalize(x, p=2, dim=1)  
        return x
    
    def forward(self, img1, img2):
        embedding1 = self._forward_once(img1)
        embedding2 = self._forward_once(img2)
        return embedding1, embedding2

def contrastive_loss_cosine(embedding1, embedding2, label, margin=0.5):
    cos_sim = F.cosine_similarity(embedding1, embedding2)
    
    cos_dist = 1 - cos_sim  
    
    loss = 0.5 * (label * cos_dist.pow(2) + (1 - label) * F.relu(margin - cos_dist).pow(2))
    return loss.mean()



device = "cuda" if torch.cuda.is_available() else "cpu"
model = SiameseNetwork().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 1

best_loss = float("inf")

print("Начало обучения...")
for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    for img1, img2, label in train_loader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)

        optimizer.zero_grad()
        emb1, emb2 = model(img1, img2)
        loss = contrastive_loss_cosine(emb1, emb2, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    epoch_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

    if epoch_loss < best_loss:
        best_loss = epoch_loss
        torch.save(model.state_dict(), "best_model.pth")
        print("Model saved")


model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

def evaluate_model(model, loader):
    model.eval()
    all_labels = []
    all_distances = []

    with torch.no_grad():
        for img1, img2, label in loader:
            img1, img2 = img1.to(device), img2.to(device)
            emb1, emb2 = model(img1, img2)

            cos_dist = 1 - F.cosine_similarity(emb1, emb2)
            
            all_distances.extend(cos_dist.cpu().numpy())
            all_labels.extend(label.numpy())

    all_distances = np.array(all_distances)
    all_labels = np.array(all_labels)

  
    thresholds = np.linspace(0, 2, 200)
    best_acc = 0
    best_threshold = 0

    for t in thresholds:
        preds = (all_distances < t).astype(int)
        acc = (preds == all_labels).mean()

        if acc > best_acc:
            best_acc = acc
            best_threshold = t

    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Best accuracy: {best_acc:.4f}")

    return best_threshold, best_acc

best_threshold, best_acc = evaluate_model(model, test_loader)


def predict_pair(model, img1, img2, transform, threshold, device):
    model.eval()
    with torch.no_grad():
        img1 = transform(img1).unsqueeze(0).to(device)
        img2 = transform(img2).unsqueeze(0).to(device)

        emb1, emb2 = model(img1, img2)
        cos_dist = 1 - F.cosine_similarity(emb1, emb2)

        return "Same person" if cos_dist.item() < threshold else "Different persons"


def show_random_pairs(model, dataset, threshold, num_examples=5):
    model.eval()
    indices = random.sample(range(len(dataset)), num_examples)

    for idx in indices:
        img1, img2, label = dataset[idx]

        img1_batch = img1.unsqueeze(0).to(device)
        img2_batch = img2.unsqueeze(0).to(device)

        with torch.no_grad():
            emb1, emb2 = model(img1_batch, img2_batch)
            cos_dist = 1 - F.cosine_similarity(emb1, emb2)

        similarity = 1 - cos_dist.item()
        prediction = "Same" if cos_dist.item() < threshold else "Different"

        plt.figure(figsize=(4,2))

        plt.subplot(1,2,1)
        plt.imshow(img1.permute(1,2,0))
        plt.axis("off")

        plt.subplot(1,2,2)
        plt.imshow(img2.permute(1,2,0))
        plt.title(f"{prediction}\nSim: {similarity:.2f}")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

def visualize_tsne_by_person(model, loader, dataset, max_samples=1000):
    model.eval()
    embeddings = []
    person_ids = []
    count = 0
    
    persons = sorted(os.listdir("dataset"))
    person_to_id = {person: idx for idx, person in enumerate(persons)}
    
    with torch.no_grad():
        for batch_idx, (img1, img2, label) in enumerate(loader):
            img1 = img1.to(device)
            emb = model._forward_once(img1)
            embeddings.append(emb.cpu())
            
            for i in range(len(img1)):
                pair_idx = batch_idx * loader.batch_size + i
                
                if pair_idx < len(dataset):
                    img1_path, img2_path, pair_label = dataset.pairs[pair_idx]
                    
                    person_name = os.path.basename(os.path.dirname(img1_path))
                    
                    
                    person_id = person_to_id.get(person_name, -1)
                    person_ids.append(person_id)
            
            count += len(img1)
            if count >= max_samples:
                break
    
    embeddings = torch.cat(embeddings).numpy()
    person_ids = np.array(person_ids)
    

    tsne = TSNE(n_components=2, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1], 
                          s=15, 
                          c=person_ids,      
                          cmap='tab20',      
                          alpha=0.7,
                          edgecolors='w',
                          linewidth=0.5)
    
    plt.title("t-SNE embeddings (Color=Person ID)", fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(scatter)
    cbar.set_label('Person ID', fontsize=12)
    
    plt.xlabel("t-SNE Dimension 1", fontsize=11)
    plt.ylabel("t-SNE Dimension 2", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("tsne_by_person.png", dpi=150, bbox_inches='tight') 
    plt.show()
    
    unique_persons = len(np.unique(person_ids))
    print(f"Всего людей на графике: {unique_persons}")
    print(f"Всего эмбеддингов: {len(person_ids)}")


show_random_pairs(model, test_dataset, best_threshold)
visualize_tsne_by_person(model, test_loader, test_dataset)