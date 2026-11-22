# 转换为Numpy
转换之前，请解压模型文件，将`model.pth`放在根目录，并在根目录下创建`model`文件夹  
## tiny模型转换
在根目录终端运行  
```python
from pathlib import Path

import numpy as np
import torch

checkpoint = Path("model.pth")
output_dir = Path("model")
output_dir.mkdir(parents=True, exist_ok=True)

state = torch.load(checkpoint, map_location="cpu", weights_only=True)

layers = [
    ("fc1", "w1", "b1"),
    ("fc2", "w2", "b2"),
    ("fc3", "w3", "b3"),
    ("fc4", "w4", "b4"),
]

for layer, weight_name, bias_name in layers:
    np.save(output_dir / f"{weight_name}.npy", state[f"{layer}.weight"].numpy())
    np.save(output_dir / f"{bias_name}.npy", state[f"{layer}.bias"].numpy())
```
## normal模型转换
在根目录终端运行  
```python
from pathlib import Path

import numpy as np
import torch

checkpoint = Path("model.pth")
output_dir = Path("model")
output_dir.mkdir(parents=True, exist_ok=True)

state = torch.load(checkpoint, map_location="cpu", weights_only=True)

layers = [
    ("conv1", "conv1-w", "conv1-b"),
    ("conv2", "conv2-w", "conv2-b"),
    ("fc1", "w1", "b1"),
    ("fc2", "w2", "b2"),
    ("fc3", "w3", "b3"),
    ("fc4", "w4", "b4"),
]

for layer, weight_name, bias_name in layers:
    np.save(output_dir / f"{weight_name}.npy", state[f"{layer}.weight"].numpy())
    np.save(output_dir / f"{bias_name}.npy", state[f"{layer}.bias"].numpy())
```

# 转换为BCM4
如果你想转换为BCM4(K4)可以导入的列表，请先完成Numpy转换，并在根目录下创建`text`文件夹  
然后在终端运行  
```python
import numpy as np
import os

DECIMAL_PLACES = 16
LOSSLESS_EXPORT =True


def _format_values(values):
    if isinstance(values, list):
        return "[" + ",".join(_format_values(value) for value in values) + "]"
    if values == 0:
        return "0"
    if LOSSLESS_EXPORT:
        return repr(float(values))
    return f"{values:.{DECIMAL_PLACES}f}".rstrip("0").rstrip(".")

model = {}
for file in os.listdir("model"):
    model[file] = np.load("model/" + file)
    if not LOSSLESS_EXPORT:
        model[file] = np.round(model[file], DECIMAL_PLACES)

for key ,value in model.items():
    print(key, value.shape)
    with open(f"text/{key.split('.')[0]}.txt", "w") as f:
        if len(value.shape) == 4:
            arr = value.reshape(value.shape[0], value.shape[1], -1)
            lst = arr.tolist()
            for i, row in enumerate(lst):
                lst[i] = ";".join(_format_values(x) for x in row)
            
            f.write("\n".join(map(str, lst)).replace("[", "").replace("]", ""))
        else:
            lst = value.tolist()
            f.write("\n".join(_format_values(row) for row in lst).replace("[", "").replace("]", ""))
```
你可以修改`DECIMAL_PLACES` `LOSSLESS_EXPORT`决定你是否完整转换/保留转换  
