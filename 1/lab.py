import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import matplotlib.pyplot as plt


template = cv2.imread(r'/home/pavel/Desktop/PAK/1/dino.png')
template = cv2.cvtColor(template, cv2.COLOR_BGR2RGB)

large_img = cv2.imread(r'/home/pavel/Desktop/PAK/1/dinos.jpg')
large_img = cv2.cvtColor(large_img, cv2.COLOR_BGR2RGB)
orig_h, orig_w = large_img.shape[:2]


to_tensor = lambda x: torch.from_numpy(x.transpose(2,0,1)).float() / 255.0
template_t = to_tensor(template).unsqueeze(0)
large_t = to_tensor(large_img).unsqueeze(0)


mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
std  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

template_t = (template_t - mean) / std
large_t    = (large_t - mean) / std


model = models.resnet18(weights=True)
model.eval()

layer4_out = None
avgpool_out = None

def hook_layer4(module, inp, out):
    global layer4_out
    layer4_out = out

def hook_avgpool(module, inp, out):
    global avgpool_out
    avgpool_out = out


h = model.avgpool.register_forward_hook(hook_avgpool)
with torch.no_grad():
    model(template_t)
h.remove()
template_emb = avgpool_out.squeeze()  


h = model.layer4.register_forward_hook(hook_layer4)
with torch.no_grad():
    model(large_t)
h.remove()

feat_map = layer4_out.squeeze(0)  
h, w = feat_map.shape[1:]



feat_flat = feat_map.view(512, -1)  
template_vec = F.normalize(template_emb.unsqueeze(0), p=2, dim=1)  
feat_flat_norm = F.normalize(feat_flat.unsqueeze(0), p=2, dim=1).squeeze(0) 
heat_map = template_vec @ feat_flat_norm  
heat_map = heat_map.view((h, w))  


heat_map = heat_map - heat_map.min()
heat_map = ((heat_map / heat_map.max()) * 255).byte()
heat_map = heat_map.squeeze().detach().cpu().numpy()
heat_map = 255 - heat_map


image_height, image_width = large_img.shape[:2]
heat_map_resize = cv2.resize(heat_map.copy(), (image_width, image_height))

heat_map_rgb = cv2.applyColorMap(heat_map_resize, cv2.COLORMAP_JET)
heat_map_rgb = heat_map_rgb.astype(np.uint8)

res = cv2.addWeighted(large_img, 0.6, heat_map_rgb, 0.4, 0)



plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)  
plt.imshow(template)
plt.title("Шаблон (динозавр)")
plt.axis('off')

plt.subplot(1, 2, 2)  
plt.imshow(res)
plt.title("Результат с тепловой картой")
plt.axis('off')

plt.tight_layout()
plt.show()